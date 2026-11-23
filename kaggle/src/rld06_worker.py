"""RLD 06 worker. Per P1 fold:
 (1) box-supervised global ConvNeXtV2-T: classification + auxiliary lesion heatmap on stage-3 features (14x14 @224);
 (2) heatmap-guided crops: top-8 heatmap peaks -> crop classifier;
 (3) YOLO low-conf rescue: saved kernel-05 detector at conf 0.01, always the top-8 boxes -> crop classifier.
Folds 0-3 reuse the kernel-05 crop classifier + detector weights; fold 4 trains both (kernel 05 skipped it)."""
import os, glob, json, time, random, sys
import numpy as np, pandas as pd

sys.path.insert(0, "/kaggle/working")
os.environ.setdefault("RLD_GPU", "nb")
import rld05_worker as K5                       # data index (df, B, SIDES), run_detector, run_crops
from rld05_worker import df, B, SIDES, CLASSES, OUT, log, to_centers

T0 = K5.T0
BUDGET_MIN = float(os.environ.get("RLD_BUDGET_MIN", 600))
EPOCHS, BS, LR, WD, SIZE, NCROP, LAMBDA = 12, 32, 1e-4, 0.05, 224, 8, 0.5   # LAMBDA = heatmap-loss weight; control run uses 0
MODEL = "convnextv2_tiny.fcmae_ft_in22k_in1k"
K5DIR = os.path.dirname(glob.glob("/kaggle/input/**/res_f0.json", recursive=True)[0])

import torch, torch.nn as nn, torch.nn.functional as F, timm
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score, accuracy_score
dev = torch.device("cuda:0"); torch.backends.cudnn.benchmark = True
G = SIZE // 16                                   # 14x14 heatmap grid


def open_img(p, draft=None):
    im = Image.open(p)
    if draft and im.format == "JPEG": im.draft("RGB", (draft, draft))
    return ImageOps.exif_transpose(im).convert("RGB")


def box_mask(bx):
    """(xc,yc,w,h) normalised boxes -> GxG mask: cell = 1 if its centre lies in a box enlarged 1.5x (min 1 cell)."""
    m = np.zeros((G, G), np.float32)
    c = (np.arange(G) + 0.5) / G
    for x, y, w, h in bx:
        hw, hh = max(0.75 * w, 0.5 / G), max(0.75 * h, 0.5 / G)
        m[np.ix_((np.abs(c - y) <= hh), (np.abs(c - x) <= hw))] = 1
    return m


class GlobalBox(Dataset):
    """Box-aware augmentation: random resized crop + flips applied to image and boxes alike."""
    def __init__(s, d, train, mean, std):
        s.p, s.y, s.k, s.train = d.img.values, d.label.values, list(zip(d.cls, d.stem)), train
        s.cj = T.ColorJitter(0.2, 0.2, 0.2, 0.03); s.norm = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    def __len__(s): return len(s.p)
    def __getitem__(s, i):
        im = open_img(s.p[i], 2 * SIZE).resize((2 * SIZE, 2 * SIZE), Image.BICUBIC)
        bx = np.array(B.get(s.k[i], []), np.float32).reshape(-1, 4)
        if s.train:
            t, l, h, w = T.RandomResizedCrop.get_params(im, scale=(0.6, 1.0), ratio=(3 / 4, 4 / 3))
            S = 2 * SIZE
            im = TF.resized_crop(im, t, l, h, w, (SIZE, SIZE))
            if len(bx):
                bx[:, 0] = (bx[:, 0] * S - l) / w; bx[:, 1] = (bx[:, 1] * S - t) / h
                bx[:, 2] *= S / w; bx[:, 3] *= S / h
                bx = bx[(bx[:, 0] > 0) & (bx[:, 0] < 1) & (bx[:, 1] > 0) & (bx[:, 1] < 1)]
            if random.random() < 0.5: im = TF.hflip(im); bx[:, 0] = 1 - bx[:, 0]
            if random.random() < 0.5: im = TF.vflip(im); bx[:, 1] = 1 - bx[:, 1]
            im = s.cj(im)
        else:
            im = im.resize((SIZE, SIZE), Image.BICUBIC)
        return s.norm(im), int(s.y[i]), torch.from_numpy(box_mask(bx))


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.m = timm.create_model(MODEL, pretrained=True, num_classes=6, drop_path_rate=0.1)
        s.hm = nn.Sequential(nn.Conv2d(384, 128, 3, padding=1),
                             nn.GELU(), nn.Conv2d(128, 1, 1))
    def forward(s, x):
        x = s.m.stem(x)
        for i, st in enumerate(s.m.stages):
            x = st(x)
            if i == 2: f3 = x
        return s.m.forward_head(s.m.norm_pre(x)), s.hm(f3)[:, 0]


def peaks(hm, k=NCROP):
    """top-k local maxima (3x3 NMS) of a GxG heatmap -> normalised crop centres."""
    h = torch.as_tensor(hm)[None, None]
    keep = (h == F.max_pool2d(h, 3, 1, 1)).float() * h
    v, idx = keep.flatten().topk(k)
    side = float(np.median(SIDES))
    return [(((j % G) + 0.5) / G, ((j // G) + 0.5) / G, side) for j in idx.tolist()]


def train_global(fold, tr, va, te, ncpu, lam):
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    net = Net()
    cfg = timm.data.resolve_data_config({}, model=net.m); mean, std = cfg["mean"], cfg["std"]
    net = net.to(dev, memory_format=torch.channels_last)
    mk = lambda d, t: DataLoader(GlobalBox(d, t, mean, std), BS, shuffle=t, num_workers=ncpu, pin_memory=True,
                                 drop_last=t, persistent_workers=True)
    dl_tr, dl_va, dl_te = mk(tr, True), mk(va, False), mk(te, False)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * len(dl_tr), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda"); ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    pw = torch.tensor(5.0, device=dev)

    @torch.no_grad()
    def predict(loader):
        net.eval(); P, H = [], []
        for x, _, _ in loader:
            with torch.autocast("cuda", dtype=torch.float16):
                lo, hm = net(x.to(dev, non_blocking=True, memory_format=torch.channels_last))
            P.append(lo.float().softmax(1).cpu()); H.append(hm.float().sigmoid().cpu())
        return torch.cat(P).numpy(), torch.cat(H).numpy()

    best, t1 = -1, time.time()
    for ep in range(EPOCHS):
        net.train(); tl = th = 0
        for step, (x, y, m) in enumerate(dl_tr):
            if ep == 0 and step % 50 == 0: log(f"glob f{fold} ep 1 step {step}/{len(dl_tr)} ({(time.time()-t1)/60:.1f} min)")
            x, y, m = x.to(dev, non_blocking=True, memory_format=torch.channels_last), y.to(dev), m.to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                lo, hm = net(x)
                lc = ce(lo, y); lh = F.binary_cross_entropy_with_logits(hm.float(), m, pos_weight=pw)
                loss = lc + lam * lh
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += lc.item(); th += lh.item()
        pv, hv = predict(dl_va); vf1 = f1_score(va.label, pv.argmax(1), average="macro")
        log(f"glob f{fold} lam {lam} ep {ep+1:2d} ce {tl/len(dl_tr):.4f} hm {th/len(dl_tr):.4f} val_f1 {vf1:.4f}")
        if vf1 > best: best = vf1; torch.save(net.state_dict(), f"/tmp/glob_f{fold}_{lam}.pt")
    net.load_state_dict(torch.load(f"/tmp/glob_f{fold}_{lam}.pt", map_location=dev))
    pt, ht = predict(dl_te)
    tag = "globalbox" if lam > 0 else "globalctl"
    np.save(f"{OUT}/probs_{tag}_f{fold}.npy", pt); np.save(f"{OUT}/heat_{tag}_f{fold}.npy", ht.astype(np.float16))
    # heatmap localisation quality on test: pointing game (top peak inside an enlarged GT box cell)
    hits = [box_mask(B[k])[int(np.argmax(h)) // G, int(np.argmax(h)) % G] for k, h in zip(zip(te.cls, te.stem), ht) if k in B]
    r = dict(macro_f1=f1_score(te.label, pt.argmax(1), average="macro"), acc=accuracy_score(te.label, pt.argmax(1)),
             best_val_f1=best, pointing_game=float(np.mean(hits)), minutes=(time.time() - t1) / 60)
    log(f"glob f{fold} lam {lam} TEST macroF1 {r['macro_f1']:.4f} pointing {r['pointing_game']:.3f}")
    HM = {k: peaks(h) for k, h in zip(zip(te.cls, te.stem), ht)}
    return r, HM


def score_crops(fold, te, centres, ckpt, tag, ncpu):
    """centres: {(cls, stem): [(cx, cy, side), ...]} (already crop centres)."""
    model = timm.create_model(MODEL, pretrained=False, num_classes=6)
    cfg = timm.data.resolve_data_config({}, model=model); mean, std = cfg["mean"], cfg["std"]
    model.load_state_dict(torch.load(ckpt, map_location="cpu")); model = model.to(dev).eval()
    norm = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    class DS(Dataset):
        def __init__(s): s.p, s.k = te.img.values, list(zip(te.cls, te.stem))
        def __len__(s): return len(s.p)
        def __getitem__(s, i):
            im = open_img(s.p[i]); W, H = im.size; out = []
            c = centres.get(s.k[i]) or []
            rng = np.random.default_rng(i)
            while len(c) < NCROP: c = c + [(rng.uniform(.1, .9), rng.uniform(.1, .9), float(rng.choice(SIDES)))]
            for cx, cy, sd in c[:NCROP]:
                S = sd * W; x0, y0 = np.clip(cx * W - S / 2, 0, W - S), np.clip(cy * H - S / 2, 0, H - S)
                out.append(norm(im.crop((int(x0), int(y0), int(x0 + S), int(y0 + S))).resize((SIZE, SIZE), Image.BICUBIC)))
            return torch.stack(out)
    P = []
    with torch.no_grad():
        for x in DataLoader(DS(), BS // NCROP, num_workers=ncpu):
            b = x.shape[0]
            with torch.autocast("cuda", dtype=torch.float16):
                p = model(x.to(dev).flatten(0, 1)).float().softmax(1)
            P.append(p.view(b, NCROP, -1).mean(1).cpu())
    P = torch.cat(P).numpy(); np.save(f"{OUT}/probs_crop{tag}_f{fold}.npy", P)
    f1 = f1_score(te.label, P.argmax(1), average="macro"); log(f"crop f{fold} [{tag}] macroF1 {f1:.4f}")
    return f1


def yolo_top8(fold, te, weights):
    from ultralytics import YOLO
    det, out = YOLO(weights), {}
    paths, keys = te.img.tolist(), list(zip(te.cls, te.stem))
    for i in range(0, len(paths), 64):
        for k, r in zip(keys[i:i + 64], det.predict(paths[i:i + 64], imgsz=K5.DET_IMGSZ, conf=0.01, max_det=NCROP, device=0, verbose=False)):
            out[k] = [tuple(b) for b in r.boxes.xywhn.cpu().numpy()] if len(r.boxes) else []
    return {k: to_centers(v) for k, v in out.items()}


def smoke():
    """fail fast (~1 min) before spending GPU hours"""
    d = df[df.fold_P1 == 0].groupby("cls").head(4)
    net = Net().to(dev); cfg = timm.data.resolve_data_config({}, model=net.m)
    ds = GlobalBox(d, True, cfg["mean"], cfg["std"]); x, y, m = zip(*[ds[i] for i in range(len(ds))])
    lo, hm = net(torch.stack(x).to(dev)); assert lo.shape == (len(ds), 6) and hm.shape == (len(ds), G, G), (lo.shape, hm.shape)
    (lo.sum() + hm.sum()).backward()
    log("smoke: mask positives per image", [int(t.sum()) for t in m], "peaks", peaks(hm[0].detach().cpu().sigmoid().numpy())[:2])
    assert os.path.exists(f"{K5DIR}/crop_convnextv2_t_f0.pt") and os.path.exists(f"{K5DIR}/yolo11n_lesion_f0.pt"), os.listdir(K5DIR)
    c = yolo_top8(0, d.head(4), f"{K5DIR}/yolo11n_lesion_f0.pt"); log("smoke: yolo top8 counts", [len(v) for v in c.values()])
    score_crops(0, d, c, f"{K5DIR}/crop_convnextv2_t_f0.pt", "smoke", 2)
    log("SMOKE OK")


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        smoke(); sys.exit(0)
    folds, ncpu = json.loads(sys.argv[1]), int(sys.argv[2])
    for fold in folds:
        if (time.time() - T0) / 60 > BUDGET_MIN: log(f"SKIP fold {fold}: time budget"); continue
        try:
            tr_all, te = df[df.fold_P1 != fold], df[df.fold_P1 == fold]
            tri, vai = next(GroupShuffleSplit(1, test_size=0.1, random_state=42).split(tr_all, tr_all.label, tr_all.group_id))
            tr, va = tr_all.iloc[tri], tr_all.iloc[vai]
            t1 = time.time(); log(f"== fold {fold}")
            res = dict(fold=fold)
            res["global_box"], HM = train_global(fold, tr, va, te, ncpu, LAMBDA)
            res["global_ctl"], _ = train_global(fold, tr, va, te, ncpu, 0.0)     # same pipeline, no box loss
            crop_ckpt, yolo_w = f"{K5DIR}/crop_convnextv2_t_f{fold}.pt", f"{K5DIR}/yolo11n_lesion_f{fold}.pt"
            if not os.path.exists(crop_ckpt):          # fold 4: kernel 05 never ran it -> train detector + crop model now
                K5.DET_CONF = 0.01; K5.DET_MAXDET = NCROP
                DET, res["detector"] = K5.run_detector(fold, tr, va, te, ncpu)
                res["k05_crop"], _ = K5.run_crops(fold, tr, va, te, DET, ncpu)
                crop_ckpt, yolo_w = f"{OUT}/crop_convnextv2_t_f{fold}.pt", f"{OUT}/yolo11n_lesion_f{fold}.pt"
            res["crop_heat"] = score_crops(fold, te, HM, crop_ckpt, "heat", ncpu)
            res["crop_det8"] = score_crops(fold, te, yolo_top8(fold, te, yolo_w), crop_ckpt, "det8", ncpu)
            res["minutes"] = (time.time() - t1) / 60
            json.dump(res, open(f"{OUT}/res_f{fold}.json", "w"), indent=1)
            log(f"== fold {fold} done in {res['minutes']:.0f} min")
        except Exception as e:
            import traceback; log(f"FAILED fold {fold}: {e}" + chr(10) + traceback.format_exc())

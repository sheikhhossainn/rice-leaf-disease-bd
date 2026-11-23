"""RLD 05 worker: per P1 fold -> (1) YOLO11n single-class lesion detector on train boxes,
(2) detect lesions on the fold's test images, (3) ConvNeXtV2-T crop classifier trained on GT-box crops,
(4) classify the DETECTED crops of test images (no ground-truth boxes used at test time)."""
import os, glob, json, time, random, shutil, sys
import numpy as np, pandas as pd

T0 = float(os.environ.get("RLD_T0", time.time()))
BUDGET_MIN = float(os.environ.get("RLD_BUDGET_MIN", 600))   # do not start a new fold after this
GPU_TAG = os.environ.get("RLD_GPU", "nb")
OUT = "/kaggle/working"
CLASSES = ["Healthy", "Blast", "Brown Spot", "Leaf Smut", "Rice Tungro", "Sheath Blight"]
EPOCHS, BS, LR, WD, SIZE, NCROP = 12, 32, 1e-4, 0.05, 224, 8
DET_EPOCHS, DET_IMGSZ, DET_CONF, DET_MAXDET = 25, 640, 0.15, 16
CLS_MODEL = "convnextv2_tiny.fcmae_ft_in22k_in1k"

def log(*a):
    msg = " ".join(map(str, (f"[{(time.time()-T0)/60:6.1f}m] [{GPU_TAG}]",) + a))
    print(msg, flush=True)
    with open(f"{OUT}/train_log_{GPU_TAG}.txt", "a") as fh: fh.write(msg + chr(10))

def norm_class(s):
    s = s.lower().replace("_", " ").strip()
    return next((c for c in CLASSES if s == c.lower()), None)
def stem_of(p): return os.path.splitext(os.path.basename(p))[0].lower().replace(" ", "_")

# ------------------------------------------------------------------ data index (same as kernel 04)
df = pd.read_csv(glob.glob("/kaggle/input/**/folds.csv", recursive=True)[0])
boxes = pd.read_csv(glob.glob("/kaggle/input/**/boxes_v2_remapped.csv", recursive=True)[0])
orig = {}
for p in glob.glob("/kaggle/input/**/*", recursive=True):
    if "rld-0" in p or not p.lower().endswith((".jpg", ".jpeg", ".png")): continue
    if any("visual" in q.lower() or q.lower().startswith("annotated images") for q in p.split(os.sep)): continue
    c = norm_class(os.path.basename(os.path.dirname(p)))
    if c: orig[(c, stem_of(p))] = p
df["img"] = [orig.get((c, s)) for c, s in zip(df.cls, df.stem)]
df["key"] = [f"{c.replace(' ', '_')}__{s}" for c, s in zip(df.cls, df.stem)]
assert df.img.notna().all()
B = {}
for r in boxes.itertuples():
    B.setdefault((r.cls, r.stem), []).append((r.xc, r.yc, r.w, r.h))
SIDES = np.clip(np.array([3 * max(w, h) for v in B.values() for _, _, w, h in v]), 96 / 1024, 0.5)

def to_centers(bx):   # (xc, yc, w, h) normalised -> crop (cx, cy, side)
    return [(x, y, float(np.clip(3 * max(w, h), 96 / 1024, 0.5))) for x, y, w, h in bx]

# ------------------------------------------------------------------ 1-2. detector
def build_yolo_dir(fold, tr, va):
    root = f"/tmp/yolo_f{fold}"
    for split, d in (("train", tr), ("val", va)):
        os.makedirs(f"{root}/images/{split}", exist_ok=True); os.makedirs(f"{root}/labels/{split}", exist_ok=True)
        for r in d.itertuples():
            dst = f"{root}/images/{split}/{r.key}.jpg"
            if not os.path.exists(dst): os.symlink(r.img, dst)
            bx = B.get((r.cls, r.stem), [])
            if bx:   # single class "lesion"; images without boxes (Healthy) are background
                with open(f"{root}/labels/{split}/{r.key}.txt", "w") as fh:
                    fh.write("".join(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in bx))
    yaml = f"{root}/data.yaml"
    open(yaml, "w").write(f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n  0: lesion\n")
    return yaml

def run_detector(fold, tr, va, te, ncpu):
    from ultralytics import YOLO
    yaml = build_yolo_dir(fold, tr, va)
    model = YOLO("yolo11n.pt")
    model.train(data=yaml, epochs=DET_EPOCHS, imgsz=DET_IMGSZ, batch=32, device=0, workers=ncpu, patience=8,
                project=f"/tmp/det", name=f"f{fold}", exist_ok=True, verbose=False, plots=False, seed=42, amp=True)
    m = model.val(data=yaml, imgsz=DET_IMGSZ, batch=32, device=0, workers=ncpu, verbose=False, plots=False)
    det_metrics = dict(map50=float(m.box.map50), map50_95=float(m.box.map), precision=float(m.box.mp), recall=float(m.box.mr))
    log(f"det f{fold}: {det_metrics}")
    best = f"/tmp/det/f{fold}/weights/best.pt"; shutil.copy(best, f"{OUT}/yolo11n_lesion_f{fold}.pt")
    DET, rows = {}, []
    paths = te.img.tolist(); keys = list(zip(te.cls, te.stem))
    for i in range(0, len(paths), 64):
        for k, r in zip(keys[i:i + 64], YOLO(best).predict(paths[i:i + 64], imgsz=DET_IMGSZ, conf=DET_CONF, max_det=DET_MAXDET,
                                                         device=0, verbose=False)):
            xywhn = r.boxes.xywhn.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
            conf = r.boxes.conf.cpu().numpy() if len(r.boxes) else np.zeros(0)
            DET[k] = [tuple(b) for b in xywhn]
            rows += [(k[0], k[1], *b, c) for b, c in zip(xywhn, conf)]
    pd.DataFrame(rows, columns=["cls", "stem", "xc", "yc", "w", "h", "conf"]).to_csv(f"{OUT}/det_boxes_f{fold}.csv", index=False)
    n_with = sum(len(v) > 0 for v in DET.values())
    det_metrics["test_images_with_detections"] = n_with / len(DET)
    det_metrics["test_det_rate_by_class"] = {c: float(np.mean([len(DET[k]) > 0 for k in keys if k[0] == c])) for c in CLASSES}
    log(f"det f{fold}: test images with >=1 detection {n_with}/{len(DET)}; by class {det_metrics['test_det_rate_by_class']}")
    return DET, det_metrics

# ------------------------------------------------------------------ 3-4. crop classifier
def run_crops(fold, tr, va, te, DET, ncpu):
    import torch, torch.nn as nn, timm
    from PIL import Image, ImageOps
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms as T
    from sklearn.metrics import f1_score, accuracy_score
    dev = torch.device("cuda:0"); torch.backends.cudnn.benchmark = True

    def crop(im, cx, cy, side):
        W, H = im.size; s = side * W
        x0, y0 = np.clip(cx * W - s / 2, 0, W - s), np.clip(cy * H - s / 2, 0, H - s)
        return im.crop((int(x0), int(y0), int(x0 + s), int(y0 + s))).resize((SIZE, SIZE), Image.BICUBIC)

    class Crops(Dataset):
        """train: 1 random GT-box crop per image per epoch. eval: NCROP crops from `src` boxes (GT or detected)."""
        def __init__(s, d, train, mean, std, src):
            s.p, s.y, s.k, s.train, s.src = d.img.values, d.label.values, list(zip(d.cls, d.stem)), train, src
            s.aug = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(20), T.ColorJitter(0.2, 0.2, 0.2, 0.03)])
            s.norm = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        def __len__(s): return len(s.p)
        def centers(s, i, n, rng):
            bx = s.src.get(s.k[i])
            if bx:
                c = to_centers(bx); idx = rng.choice(len(c), n, replace=len(c) < n); return [c[j] for j in idx]
            return [(rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9), float(rng.choice(SIDES))) for _ in range(n)]
        def __getitem__(s, i):
            im = ImageOps.exif_transpose(Image.open(s.p[i])).convert("RGB")
            if s.train:
                rng = np.random.default_rng()
                cx, cy, sd = s.centers(i, 1, rng)[0]
                j = sd * rng.uniform(-0.25, 0.25, 2); sd *= rng.uniform(0.8, 1.25)
                return s.norm(s.aug(crop(im, cx + j[0], cy + j[1], min(sd, 0.6)))), int(s.y[i])
            rng = np.random.default_rng(i)
            return torch.stack([s.norm(crop(im, *c)) for c in s.centers(i, NCROP, rng)]), int(s.y[i])

    @torch.no_grad()
    def predict(model, loader):
        model.eval(); P = []
        for x, _ in loader:
            b, n = x.shape[:2]
            with torch.autocast("cuda", dtype=torch.float16):
                p = model(x.to(dev).flatten(0, 1).contiguous(memory_format=torch.channels_last)).float().softmax(1)
            P.append(p.view(b, n, -1).mean(1).cpu())
        return torch.cat(P).numpy()

    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    model = timm.create_model(CLS_MODEL, pretrained=True, num_classes=6, drop_path_rate=0.1)
    cfg = timm.data.resolve_data_config({}, model=model); mean, std = cfg["mean"], cfg["std"]
    model = model.to(dev, memory_format=torch.channels_last)
    mk = lambda d, t, src: DataLoader(Crops(d, t, mean, std, src), BS if t else BS // NCROP, shuffle=t, num_workers=ncpu,
                                      pin_memory=True, drop_last=t, persistent_workers=True)
    dl_tr, dl_va = mk(tr, True, B), mk(va, False, B)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * len(dl_tr), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda"); crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    best, t1 = -1, time.time()
    for ep in range(EPOCHS):
        model.train(); tl = 0
        for step, (x, y) in enumerate(dl_tr):
            if ep == 0 and step % 50 == 0: log(f"crop f{fold} ep 1 step {step}/{len(dl_tr)} ({(time.time()-t1)/60:.1f} min)")
            x, y = x.to(dev, non_blocking=True, memory_format=torch.channels_last), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item()
        vf1 = f1_score(va.label, predict(model, dl_va).argmax(1), average="macro")
        log(f"crop f{fold} ep {ep+1:2d} loss {tl/len(dl_tr):.4f} val_f1 {vf1:.4f}")
        if vf1 > best: best = vf1; torch.save(model.state_dict(), f"{OUT}/crop_convnextv2_t_f{fold}.pt")
    model.load_state_dict(torch.load(f"{OUT}/crop_convnextv2_t_f{fold}.pt", map_location=dev))
    res = {}
    for tag, src in (("det", DET), ("gt", B)):          # detected boxes = realistic; GT boxes = oracle reference
        prob = predict(model, mk(te, False, src)); np.save(f"{OUT}/probs_crop{tag}_f{fold}.npy", prob)
        res[tag] = dict(macro_f1=f1_score(te.label, prob.argmax(1), average="macro"), acc=accuracy_score(te.label, prob.argmax(1)))
        log(f"crop f{fold} TEST [{tag} boxes] macroF1 {res[tag]['macro_f1']:.4f}")
    return res, best

# ------------------------------------------------------------------ main
if __name__ == "__main__":
    from sklearn.model_selection import GroupShuffleSplit
    folds, ncpu = json.loads(sys.argv[1]), int(sys.argv[2])
    for fold in folds:
        if (time.time() - T0) / 60 > BUDGET_MIN:
            log(f"SKIP fold {fold}: time budget reached"); continue
        try:
            tr_all, te = df[df.fold_P1 != fold], df[df.fold_P1 == fold]
            tri, vai = next(GroupShuffleSplit(1, test_size=0.1, random_state=42).split(tr_all, tr_all.label, tr_all.group_id))
            tr, va = tr_all.iloc[tri], tr_all.iloc[vai]
            t1 = time.time(); log(f"== fold {fold}: train {len(tr)} val {len(va)} test {len(te)}")
            DET, det_m = run_detector(fold, tr, va, te, ncpu)
            crop_res, best = run_crops(fold, tr, va, te, DET, ncpu)
            r = dict(fold=fold, detector=det_m, crop=crop_res, crop_best_val_f1=best, minutes=(time.time() - t1) / 60)
            json.dump(r, open(f"{OUT}/res_f{fold}.json", "w"), indent=1)
            log(f"== fold {fold} done in {r['minutes']:.0f} min")
        except Exception as e:
            import traceback; log(f"FAILED fold {fold}: {e}" + chr(10) + traceback.format_exc())

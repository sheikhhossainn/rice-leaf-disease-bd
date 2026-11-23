# %% [markdown]
# # RiceLeafDiseaseBD v2 - 03. Grouped 5-fold CV and resolution study
#
# * ConvNeXtV2-T on P1 folds 0-4 at 224 and 384 px, plus fold 0 at 512 px.
# * Reads the original 1024 px images with fast JPEG draft decoding (not the 448 cache).
# * Recipe identical to notebook 02 (12 epochs, AdamW 1e-4, OneCycle, label smoothing 0.1, AMP).
# * Also writes `boxes_v2_remapped.csv` (box class IDs fixed from the class folder); notebook 10 now produces the version used later.
#
# Result used in the paper: higher resolution gives no gain.
#
# *Notebook version:* jobs run one after another on GPU 0 inside the notebook process (the script version forked one
# process per GPU, which is unsafe in Jupyter). Seeds are fixed per job, so results are unchanged.

# %%
import os, glob, json, time, random, re
import numpy as np, pandas as pd

T0 = time.time()
OUT = "/kaggle/working"
CLASSES = ["Healthy", "Blast", "Brown Spot", "Leaf Smut", "Rice Tungro", "Sheath Blight"]
README_ID = {"Brown Spot": 0, "Blast": 1, "Healthy": 2, "Leaf Smut": 3, "Rice Tungro": 4, "Sheath Blight": 5}
EPOCHS, BS, LR, WD = 12, 32, 1e-4, 0.05
MODEL = "convnextv2_tiny.fcmae_ft_in22k_in1k"
JOBS = [(f, 384) for f in range(5)] + [(f, 224) for f in range(5)] + [(0, 512)]

def log(*a): print(f"[{(time.time()-T0)/60:6.1f}m]", *a, flush=True)

# %% [markdown]
# ## 1. Data index

# %%
# ------------------------------------------------------------------ data index
folds_csv = glob.glob("/kaggle/input/**/folds.csv", recursive=True)[0]
df = pd.read_csv(folds_csv)

def norm_class(s):
    s = s.lower().replace("_", " ").strip()
    return next((c for c in CLASSES if s == c.lower()), None)

def stem_of(p): return os.path.splitext(os.path.basename(p))[0].lower().replace(" ", "_")

orig, label_files = {}, []
for p in glob.glob("/kaggle/input/**/*", recursive=True):
    if "rld-01-audit-folds" in p or not os.path.isfile(p):
        continue
    low = p.lower()
    if low.endswith((".jpg", ".jpeg", ".png")):
        parts = [q.lower() for q in p.split(os.sep)]
        if any("visual" in q or q.startswith("annotated images") for q in parts):
            continue
        c = norm_class(os.path.basename(os.path.dirname(p)))
        if c: orig[(c, stem_of(p))] = p
    elif low.endswith(".txt") and "/labels/" in low:
        label_files.append(p)
df["img"] = [orig.get((c, s)) for c, s in zip(df.cls, df.stem)]
miss = df.img.isna().sum()
log("images:", len(df), "originals found:", len(orig), "missing:", miss, "label files:", len(label_files))
assert miss == 0, df[df.img.isna()].head()

# %% [markdown]
# ## 2. Box class remap (v2 class-ID bug)

# %%
# ------------------------------------------------------------------ box remap (v2 class-ID bug)
stem2cls = {}
for c, s in zip(df.cls, df.stem): stem2cls.setdefault(s, set()).add(c)
rows, unmatched, ambiguous = [], 0, 0
for lf in label_files:
    s = stem_of(lf)
    cs = stem2cls.get(s)
    if not cs: unmatched += 1; continue
    folder_c = norm_class(os.path.basename(os.path.dirname(os.path.dirname(lf)))) or norm_class(os.path.basename(os.path.dirname(lf)))
    c = folder_c if folder_c in cs else (next(iter(cs)) if len(cs) == 1 else None)
    if c is None: ambiguous += 1; continue
    for line in open(lf):
        v = line.split()
        if len(v) == 5:
            rows.append((s, c, README_ID[c], int(float(v[0])), *map(float, v[1:])))
boxes = pd.DataFrame(rows, columns=["stem", "cls", "class_id", "orig_class_id", "xc", "yc", "w", "h"])
boxes.to_csv(f"{OUT}/boxes_v2_remapped.csv", index=False)
log(f"boxes: {len(boxes)} remapped, unmatched label files {unmatched}, ambiguous {ambiguous}")
log("orig_id -> folder class:\n", pd.crosstab(boxes.orig_class_id, boxes.cls).to_string())

# %% [markdown]
# ## 3. Training function

# %%
# ------------------------------------------------------------------ training worker
def worker(gpu, jobs, ncpu):
    import torch, torch.nn as nn, timm
    from PIL import Image, ImageOps
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms as T
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, matthews_corrcoef, confusion_matrix
    torch.cuda.set_device(gpu); dev = torch.device(f"cuda:{gpu}")
    torch.backends.cudnn.benchmark = True
    MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    def load(p, size):
        im = Image.open(p)
        if im.format == "JPEG": im.draft("RGB", (size, size))   # DCT-domain downscale: fast decode
        im = ImageOps.exif_transpose(im).convert("RGB")
        return im.resize((size, size), Image.BICUBIC)

    class DS(Dataset):
        def __init__(s, d, size, train):
            s.p, s.y, s.size = d.img.values, d.label.values, size
            s.tf = (T.Compose([T.RandomResizedCrop(size, scale=(0.6, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                               T.RandomRotation(20), T.ColorJitter(0.2, 0.2, 0.2, 0.03), T.ToTensor(), T.Normalize(MEAN, STD)])
                    if train else T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)]))
        def __len__(s): return len(s.p)
        def __getitem__(s, i): return s.tf(load(s.p[i], s.size)), int(s.y[i])

    @torch.no_grad()
    def predict(model, loader):
        model.eval(); P = []
        for x, _ in loader:
            with torch.autocast("cuda", dtype=torch.float16):
                P.append(model(x.to(dev, non_blocking=True, memory_format=torch.channels_last)).float().softmax(1).cpu())
        return torch.cat(P).numpy()

    res = {}
    for fold, size in jobs:
        name = f"P1f{fold}_{size}"
        random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
        tr_all, te = df[df.fold_P1 != fold], df[df.fold_P1 == fold]
        tri, vai = next(GroupShuffleSplit(1, test_size=0.1, random_state=42).split(tr_all, tr_all.label, tr_all.group_id))
        tr, va = tr_all.iloc[tri], tr_all.iloc[vai]
        bs = BS if size <= 384 else 16
        mk = lambda d, t: DataLoader(DS(d, size, t), bs, shuffle=t, num_workers=ncpu, pin_memory=True, drop_last=t, persistent_workers=True)
        dl_tr, dl_va, dl_te = mk(tr, True), mk(va, False), mk(te, False)
        model = timm.create_model(MODEL, pretrained=True, num_classes=6, drop_path_rate=0.1).to(dev, memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=LR * bs / BS, weight_decay=WD)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR * bs / BS, total_steps=EPOCHS * len(dl_tr), pct_start=0.1)
        scaler = torch.cuda.amp.GradScaler(); crit = nn.CrossEntropyLoss(label_smoothing=0.1)
        best, hist, t1 = -1, [], time.time()
        log(f"[gpu{gpu}] == {name}: train {len(tr)} val {len(va)} test {len(te)} bs {bs}")
        for ep in range(EPOCHS):
            model.train(); tl = 0
            for x, y in dl_tr:
                x, y = x.to(dev, non_blocking=True, memory_format=torch.channels_last), y.to(dev, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = crit(model(x), y)
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
                tl += loss.item()
            pv = predict(model, dl_va).argmax(1); vf1 = f1_score(va.label, pv, average="macro")
            hist.append(dict(epoch=ep + 1, train_loss=tl / len(dl_tr), val_macro_f1=vf1))
            log(f"[gpu{gpu}]   {name} ep {ep+1:2d} loss {tl/len(dl_tr):.4f} val_f1 {vf1:.4f}")
            if vf1 > best: best = vf1; torch.save(model.state_dict(), f"/tmp/{name}.pt")
        model.load_state_dict(torch.load(f"/tmp/{name}.pt", map_location=dev))
        prob = predict(model, dl_te); pred = prob.argmax(1); y = te.label.values
        res[name] = dict(fold=fold, size=size, acc=accuracy_score(y, pred), macro_f1=f1_score(y, pred, average="macro"),
                         bal_acc=balanced_accuracy_score(y, pred), mcc=matthews_corrcoef(y, pred),
                         per_class_f1=dict(zip(CLASSES, f1_score(y, pred, average=None, labels=range(6)).round(4).tolist())),
                         cm=confusion_matrix(y, pred, labels=range(6)).tolist(), n_train=len(tr), n_test=len(te),
                         best_val_f1=best, minutes=(time.time() - t1) / 60, history=hist)
        np.save(f"{OUT}/probs_{name}.npy", prob)
        log(f"[gpu{gpu}]   TEST {name}: acc {res[name]['acc']:.4f} macroF1 {res[name]['macro_f1']:.4f} ({res[name]['minutes']:.0f} min)")
        json.dump(res, open(f"{OUT}/results_gpu{gpu}.json", "w"), indent=1)
        del model, opt, dl_tr, dl_va, dl_te; torch.cuda.empty_cache()

# %% [markdown]
# ## 4. Run all jobs

# %%
# ------------------------------------------------------------------ launch
# in-process on GPU 0: never fork training processes from a Jupyter kernel
ncpu = max(2, os.cpu_count() or 4)
log(f"CPUs {os.cpu_count()}, loader workers {ncpu}, jobs {JOBS}")
worker(0, JOBS, ncpu)

# %% [markdown]
# ## 5. Merge and summary

# %%
# ------------------------------------------------------------------ merge + summary
R = {}
for f in glob.glob(f"{OUT}/results_gpu*.json"): R.update(json.load(open(f)))
json.dump(R, open(f"{OUT}/results.json", "w"), indent=1)
t = pd.DataFrame(R).T
for c in ["acc", "macro_f1", "bal_acc", "mcc", "minutes"]: t[c] = t[c].astype(float)
print("\nPER RUN\n", t[["fold", "size", "acc", "macro_f1", "bal_acc", "mcc", "minutes"]].sort_values(["size", "fold"]).round(4).to_string())
print("\nMEAN +- SD BY SIZE (5 folds)\n", t.groupby("size")[["acc", "macro_f1", "bal_acc", "mcc"]].agg(["mean", "std", "count"]).round(4).to_string())
pc = pd.DataFrame({k: v["per_class_f1"] for k, v in R.items()}).T.astype(float); pc["size"] = t["size"]
print("\nPER-CLASS F1 MEAN BY SIZE\n", pc.groupby("size").mean().round(4).to_string())

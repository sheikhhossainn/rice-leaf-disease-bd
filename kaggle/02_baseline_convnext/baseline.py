# %% [markdown]
# # RiceLeafDiseaseBD v2 - 02. First baseline (ConvNeXtV2-Tiny, fold 0)
#
# Early pilot, superseded by notebooks 11-14 (all folds, several models, paired statistics).
#
# 1. How much does a random split (P0) inflate scores compared with a grouped split (P1)?
# 2. Does input resolution (224 vs 384 px) matter for small lesions?
# 3. How large is the drop under temporal (P2) and device (P3) shift?
#
# Evaluates fold 0 of P0/P1 and the fixed P2/P3 test sets.

# %%
import os, glob, json, time, random
import numpy as np, pandas as pd, torch, torch.nn as nn, timm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, matthews_corrcoef, confusion_matrix

T0 = time.time()
OUT = "/kaggle/working"
CLASSES = ["Healthy", "Blast", "Brown Spot", "Leaf Smut", "Rice Tungro", "Sheath Blight"]
EPOCHS, BS, LR, WD = 12, 32, 1e-4, 0.05
MODEL = "convnextv2_tiny.fcmae_ft_in22k_in1k"
RUNS = [("P0", 224), ("P1", 224), ("P0", 384), ("P1", 384), ("P2", 384), ("P3", 384)]
dev = torch.device("cuda")

def log(*a): print(f"[{(time.time()-T0)/60:6.1f}m]", *a, flush=True)
def seed_all(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

folds_csv = glob.glob("/kaggle/input/**/folds.csv", recursive=True)[0]
ROOT = os.path.dirname(folds_csv)
df = pd.read_csv(folds_csv)
df["img"] = df.cache_path.map(lambda p: os.path.join(ROOT, p))
assert os.path.exists(df.img.iat[0]), df.img.iat[0]
log("images:", len(df), "root:", ROOT, "GPU:", torch.cuda.get_device_name(0))

# %% [markdown]
# ## Data pipeline and metrics

# %%
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
def tfms(size, train):
    if train:
        return T.Compose([T.RandomResizedCrop(size, scale=(0.6, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                          T.RandomRotation(20), T.ColorJitter(0.2, 0.2, 0.2, 0.03), T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])

class DS(Dataset):
    def __init__(self, d, tf): self.p, self.y, self.tf = d.img.values, d.label.values, tf
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return self.tf(Image.open(self.p[i]).convert("RGB")), int(self.y[i])

def splits(proto):
    if proto in ("P0", "P1"):
        col = f"fold_{proto}"
        return df[df[col] != 0], df[df[col] == 0]
    col = f"{proto}_split"
    return df[df[col] == "train"], df[df[col] == "test"]

def metrics(y, p):
    return dict(acc=accuracy_score(y, p), macro_f1=f1_score(y, p, average="macro"),
                bal_acc=balanced_accuracy_score(y, p), mcc=matthews_corrcoef(y, p),
                per_class_f1=dict(zip(CLASSES, f1_score(y, p, average=None, labels=range(6)).round(4).tolist())),
                cm=confusion_matrix(y, p, labels=range(6)).tolist())

@torch.no_grad()
def predict(model, loader):
    model.eval(); P = []
    for x, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            P.append(model(x.to(dev, non_blocking=True)).float().softmax(1).cpu())
    return torch.cat(P).numpy()

# %% [markdown]
# ## Train and evaluate every run

# %%
results = {}
for proto, size in RUNS:
    seed_all(); name = f"{proto}_{size}"
    tr_all, te = splits(proto)
    # inner grouped validation (10% of training groups) for checkpoint selection
    gss = GroupShuffleSplit(1, test_size=0.1, random_state=42)
    tri, vai = next(gss.split(tr_all, tr_all.label, tr_all.group_id))
    tr, va = tr_all.iloc[tri], tr_all.iloc[vai]
    log(f"== {name}: train {len(tr)} val {len(va)} test {len(te)}")
    mk = lambda d, t, sh: DataLoader(DS(d, tfms(size, t)), BS, shuffle=sh, num_workers=4, pin_memory=True, drop_last=sh)
    dl_tr, dl_va, dl_te = mk(tr, True, True), mk(va, False, False), mk(te, False, False)
    model = timm.create_model(MODEL, pretrained=True, num_classes=6, drop_path_rate=0.1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    steps = EPOCHS * len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1, anneal_strategy="cos")
    scaler = torch.cuda.amp.GradScaler(); crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    best, hist = -1, []
    for ep in range(EPOCHS):
        model.train(); tl = 0
        for x, y in dl_tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item()
        pv = predict(model, dl_va).argmax(1); vf1 = f1_score(va.label, pv, average="macro")
        hist.append(dict(epoch=ep + 1, train_loss=tl / len(dl_tr), val_macro_f1=vf1, val_acc=accuracy_score(va.label, pv)))
        log(f"  ep {ep+1:2d} loss {tl/len(dl_tr):.4f} val_f1 {vf1:.4f}")
        if vf1 > best:
            best = vf1; torch.save(model.state_dict(), f"/tmp/{name}.pt")
    model.load_state_dict(torch.load(f"/tmp/{name}.pt"))
    prob = predict(model, dl_te); pred = prob.argmax(1)
    m = metrics(te.label.values, pred); m.update(n_train=len(tr), n_test=len(te), best_val_f1=best, history=hist)
    results[name] = m
    np.save(f"{OUT}/probs_{name}.npy", prob); te[["stem", "label"]].assign(pred=pred).to_csv(f"{OUT}/preds_{name}.csv", index=False)
    log(f"  TEST {name}: acc {m['acc']:.4f} macroF1 {m['macro_f1']:.4f} MCC {m['mcc']:.4f}")
    json.dump(results, open(f"{OUT}/results.json", "w"), indent=1)
    del model, opt; torch.cuda.empty_cache()

# %% [markdown]
# ## Summary

# %%
print("\nSUMMARY")
print(pd.DataFrame({k: {m: v[m] for m in ["acc", "macro_f1", "bal_acc", "mcc", "n_train", "n_test"]} for k, v in results.items()}).T.round(4).to_string())

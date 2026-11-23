# %% [markdown]
# # RLD 14: Does the model work outside the conditions it was trained in?
#
# A grouped split (P1) removes near-duplicates, but test images still come from the **same dates and the same phone**
# as the training images. Class is linked to capture date and device (Cramér's V up to 0.36, kernel 07), so a model can
# partly learn "when / with which phone" instead of "which disease". Three tests:
#
# | Test | Train on | Test on | Question |
# |---|---|---|---|
# | **Temporal shift (P2)** | earlier capture dates | later dates | does it work on a later season / day? |
# | **Device shift (P3)** | phone A (`conv_IMG`) | phone B (`conv_DATE`) | does it work with another camera? |
# | **External datasets** | all of RiceLeafDiseaseBD | 3 public rice datasets (Dhan-Shomadhan split into field / white background) | does it work on someone else's photos? |
#
# **Paired design for P2 / P3.** Every P2/P3 test image also has a P1 out-of-fold prediction from kernel 11, made by a
# model that *did* see its date / phone during training. Comparing the two predictions **on the same images** isolates the
# cost of the shift (paired group bootstrap, B = 2000, Holm). P3 trains on fewer images than P1, so a **size-matched
# control** (P1 folds with training subsampled to the P3 training size) separates "less data" from "new phone".
#
# **External datasets.** Only classes shared with RiceLeafDiseaseBD are used; the model's prediction is restricted to
# those classes (argmax over the shared classes). The reference is the same model's P1 out-of-fold score on the same
# class subset of RiceLeafDiseaseBD.

# %%
import os, glob, json, time, random, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from scipy import stats
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score, confusion_matrix

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
T0 = time.time()
OUT = "/kaggle/working"; FIG = f"{OUT}/figs"; RUNS = f"{OUT}/runs"
for d in (FIG, RUNS): os.makedirs(d, exist_ok=True)
CLASSES = ["Healthy", "Blast", "Brown Spot", "Leaf Smut", "Rice Tungro", "Sheath Blight"]
SHORT = ["Healthy", "Blast", "BrownSpot", "LeafSmut", "Tungro", "ShBlight"]
EPOCHS, BS, LR, WD, SIZE = 12, 32, 1e-4, 0.05, 224
LOAD = SIZE * 8 // 7
TIME_BUDGET_H = 10.3
MODELS = {
    "ConvNeXtV2-T": ("convnextv2_tiny.fcmae_ft_in22k_in1k", {}),
    "Swin-T": ("swin_tiny_patch4_window7_224.ms_in22k_ft_in1k", {}),
    "ResNet-50": ("resnet50.a1_in1k", {}),
    "DINOv2 ViT-S": ("vit_small_patch14_dinov2.lvd142m", {"img_size": SIZE}),
}
COLORS = dict(zip(MODELS, sns.color_palette("tab10", len(MODELS))))
# External datasets (Kaggle mirrors). Folder names are matched by keyword (they contain typos such as "Browon", "Shath").
# Dhan-Shomadhan (Bangladesh) is split by background: field photos vs leaves on a white sheet (a background-shortcut test).
# Rice Diseases (VN): only the LabelledRice/Labelled copy is used (the dataset contains several copies of the same images).
EXT_KEYS = [("blast", 1), ("brow", 2), ("tung", 4), ("turg", 4), ("sheath", 5), ("shath", 5), ("smut", 3), ("healthy", 0)]

def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{FIG}/{name}.png", dpi=150); fig.savefig(f"{FIG}/{name}.pdf"); plt.show()

def find(pattern):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    assert hits, f"input file not found: {pattern}"
    return hits[0]

def tag(name): return name.replace(" ", "_").replace("/", "")

# %% [markdown]
# ## Part A1. RiceLeafDiseaseBD (kernel 10 cache) and the three external datasets

# %%
def find_folds():
    for f in glob.glob("/kaggle/input/**/folds.csv", recursive=True):
        d = pd.read_csv(f)
        if d.cache_path.str.startswith("cache384").all(): return d
    raise FileNotFoundError("kernel 10 folds.csv not found")
df = find_folds()
CACHE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(find("cache384/*/*.jpg"))))
y_all, groups = df.label.values, df.group_id.values
print(pd.crosstab(df.cls, df.P2_split)); print(pd.crosstab(df.cls, df.P3_split))

def find_dirs(pattern):
    return sorted({h for depth in range(0, 6) for h in glob.glob("/kaggle/input/" + "*/" * depth + pattern) if os.path.isdir(h)})
def label_of(folder):
    f = folder.lower()
    return next((lab for k, lab in EXT_KEYS if k in f), None)       # None = class not in RiceLeafDiseaseBD (skipped)
EXT_SOURCES = {"Dhan-Shomadhan field": "Dhan-Shomadhan/Field*/*", "Dhan-Shomadhan white bg": "Dhan-Shomadhan/White*/*",
               "UCI rice leaf": "rice_leaf_diseases/*", "Rice Diseases (VN)": "LabelledRice/Labelled/*"}
EXT_ROWS = []
for ds, pat in EXT_SOURCES.items():
    dirs = find_dirs(pat); assert dirs, f"external dataset not mounted: {ds}"
    for d in dirs:
        name = os.path.basename(d.rstrip("/")); lab = label_of(name)
        if lab is None: print(f"skip {ds}/{name} (class not in RiceLeafDiseaseBD)"); continue
        files = sorted(f for f in glob.glob(f"{d}/*") if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
        EXT_ROWS += [dict(dataset=ds, folder=name.strip(), label=lab, path=f) for f in files]
EXT = pd.DataFrame(EXT_ROWS); EXT_DS = list(EXT_SOURCES)
print(EXT.groupby(["dataset", "folder", "label"]).size())

# kernel-11 P1 out-of-fold predictions are needed in Part B: fail now (not after hours of training) if they are missing
def assemble(files):
    if len(files) != 5: return None
    P = np.zeros((len(df), 6))
    for f in files:
        z = np.load(f); P[z["te"]] = z["prob"]
    return P
K11 = os.path.dirname(find("runs/ConvNeXtV2-T_f0.npz"))
P1 = {m: assemble(sorted(glob.glob(f"{K11}/{tag(m)}_f[0-4].npz"))) for m in MODELS}
assert all(p is not None and p.sum(1).min() > 0.99 for p in P1.values()), "kernel-11 out-of-fold predictions incomplete"

def load(path):
    im = Image.open(path); im.draft("RGB", (2 * LOAD, 2 * LOAD))      # fast JPEG decoding of large external photos
    return np.asarray(im.convert("RGB").resize((LOAD, LOAD), Image.BICUBIC))
with ThreadPoolExecutor(8) as ex:
    IMGS = np.stack(list(ex.map(lambda r: load(f"{CACHE_ROOT}/{r}"), df.cache_path)))
    EXT_IMGS = np.stack(list(ex.map(load, EXT.path)))
print("cache", IMGS.shape, "external", EXT_IMGS.shape)

fig, axes = plt.subplots(len(EXT_DS), 6, figsize=(16, 2.9 * len(EXT_DS)))
for r, ds in enumerate(EXT_DS):
    sub = EXT[EXT.dataset == ds].groupby("label").head(6 // EXT[EXT.dataset == ds].label.nunique() + 1).head(6)
    for c, ax in enumerate(axes[r]):
        ax.axis("off")
        if c < len(sub): ax.imshow(EXT_IMGS[sub.index[c]]); ax.set_title(f"{ds}\n{CLASSES[sub.label.iat[c]]}", fontsize=8)
fig.suptitle("External datasets: example images (label mapped to RiceLeafDiseaseBD classes)")
save(fig, "shift_external_examples")

# %% [markdown]
# ## Part A2. Training code (kernel 11 recipe; a run is defined by its training and test image indices)

# %%
import torch, torch.nn as nn, torch.nn.functional as F, timm
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU", "| timm", timm.__version__)

def augment(x, out_size, scale=(0.6, 1.0), ratio=(3 / 4, 4 / 3), max_rot=20, jitter=0.2):
    B, d = x.shape[0], x.device
    U = lambda lo, hi: torch.empty(B, device=d).uniform_(lo, hi)
    area, logr = U(*scale), U(np.log(ratio[0]), np.log(ratio[1]))
    w = torch.sqrt(area * torch.exp(logr)).clamp(max=1); h = torch.sqrt(area / torch.exp(logr)).clamp(max=1)
    cx, cy = U(-1, 1) * (1 - w), U(-1, 1) * (1 - h)
    a = U(-max_rot, max_rot) * np.pi / 180
    fx = torch.where(torch.rand(B, device=d) < 0.5, -1.0, 1.0); fy = torch.where(torch.rand(B, device=d) < 0.5, -1.0, 1.0)
    theta = torch.stack([torch.stack([w * fx * torch.cos(a), -h * fy * torch.sin(a), cx], 1),
                         torch.stack([w * fx * torch.sin(a), h * fy * torch.cos(a), cy], 1)], 1)
    y = F.grid_sample(x, F.affine_grid(theta, (B, 3, out_size, out_size), align_corners=False),
                      mode="bilinear", padding_mode="reflection", align_corners=False)
    y = y * U(1 - jitter, 1 + jitter)[:, None, None, None]
    m = y.mean((1, 2, 3), keepdim=True); y = (y - m) * U(1 - jitter, 1 + jitter)[:, None, None, None] + m
    g = y.mean(1, keepdim=True); y = (y - g) * U(1 - jitter, 1 + jitter)[:, None, None, None] + g
    return y.clamp(0, 1)

def batches(src, idx, train, model):
    cfg = model.pretrained_cfg
    mean = torch.tensor(cfg["mean"], device=dev)[None, :, None, None]; std = torch.tensor(cfg["std"], device=dev)[None, :, None, None]
    idx = np.random.permutation(idx) if train else idx
    stop = len(idx) - BS + 1 if train else len(idx)
    for s in range(0, max(stop, 1), BS):
        b = idx[s:s + BS]
        x = torch.from_numpy(src[b]).to(dev).permute(0, 3, 1, 2).float().div(255)
        x = augment(x, SIZE) if train else F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", antialias=True, align_corners=False)
        yield (x - mean) / std, b

@torch.no_grad()
def predict(model, src, idx):
    model.eval(); out = []
    for x, _ in batches(src, idx, False, model):
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out.append(model(x).float().softmax(1).cpu())
    return torch.cat(out).numpy()

def train_run(name, tr_all, te, seed, external=False, epochs=EPOCHS, max_imgs=None):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    a, b = next(GroupShuffleSplit(1, test_size=0.1, random_state=seed).split(tr_all, groups=groups[tr_all]))
    tr, va = tr_all[a], tr_all[b]
    if max_imgs: tr, va, te = tr[:max_imgs], va[:max_imgs // 4], te[:max_imgs // 4]
    arch, kw = MODELS[name]
    model = timm.create_model(arch, pretrained=True, num_classes=6, drop_path_rate=0.1, **kw).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=epochs * (len(tr) // BS), pct_start=0.1)
    scaler, crit = torch.amp.GradScaler(enabled=dev.type == "cuda"), nn.CrossEntropyLoss(label_smoothing=0.1)
    best, ckpt, t0 = -1, f"{OUT}/best.pt", time.time()
    for ep in range(epochs):
        model.train(); tl, nb = 0.0, 0
        for x, b_ in batches(IMGS, tr, True, model):
            yb = torch.from_numpy(y_all[b_]).to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                loss = crit(model(x), yb)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item(); nb += 1
        vf1 = f1_score(y_all[va], predict(model, IMGS, va).argmax(1), average="macro")
        print(f"{name} ep{ep + 1:2d} loss {tl / max(nb, 1):.3f} val-F1 {vf1:.3f} [{(time.time() - T0) / 60:.0f} min]", flush=True)
        if vf1 > best: best = vf1; torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    prob = predict(model, IMGS, te) if len(te) else np.zeros((0, 6))
    ext = predict(model, EXT_IMGS, np.arange(len(EXT_IMGS) if not max_imgs else min(len(EXT_IMGS), 64))) if external else None
    del model, opt; torch.cuda.empty_cache()
    return dict(te=te, prob=prob, ext=ext, best_val_f1=best, minutes=(time.time() - t0) / 60)

# %% [markdown]
# ## Part A3. Smoke test

# %%
ALL = np.arange(len(df))
for name in MODELS:
    r = train_run(name, ALL, np.where(df.P2_split == "test")[0], 0, external=True, epochs=1, max_imgs=128)
    assert r["prob"].shape[1] == 6 and r["ext"].shape[1] == 6
print("SMOKE OK")

# %% [markdown]
# ## Part A4. Training runs (ordered by importance)
# For each model: P2 (temporal), P3 (device), then all data (for the external test). Last: the size-matched P1 control
# for ConvNeXtV2-T (5 folds, training subsampled to the P3 training size).

# %%
P2_TR, P2_TE = np.where(df.P2_split == "train")[0], np.where(df.P2_split == "test")[0]
P3_TR, P3_TE = np.where(df.P3_split == "train")[0], np.where(df.P3_split == "test")[0]
JOBS = []
for name in MODELS:
    JOBS += [(name, "P2", P2_TR, P2_TE, False), (name, "P3", P3_TR, P3_TE, False), (name, "ALL", ALL, np.array([], int), True)]
P3_COUNTS = np.bincount(y_all[P3_TR], minlength=6)
def matched_subsample(tr_k, seed):
    """Whole groups, sampled per class until each class has P3-train's count (same size AND same class mix as P3)."""
    r = np.random.default_rng(seed); keep = []
    for c in range(6):
        ic = tr_k[y_all[tr_k] == c]; n = 0
        for g in r.permutation(np.unique(groups[ic])):
            if n >= P3_COUNTS[c]: break
            sel = ic[groups[ic] == g]; keep.append(sel); n += len(sel)
    return np.sort(np.concatenate(keep))
for k in range(5):
    tr_k = matched_subsample(np.where(df.fold_P1 != k)[0], k)
    JOBS.append(("ConvNeXtV2-T", f"P1small_f{k}", tr_k, np.where(df.fold_P1 == k)[0], False))
print("P3 train class counts:", P3_COUNTS.tolist(), "| matched P1 fold-0 counts:", np.bincount(y_all[JOBS[-5][2]], minlength=6).tolist())
for name, setting, tr, te, ext in JOBS:
    f = f"{RUNS}/{tag(name)}_{setting}.npz"
    if os.path.exists(f): continue
    if (time.time() - T0) / 3600 > TIME_BUDGET_H:
        print("time budget reached, skipping", name, setting); continue
    r = train_run(name, tr, te, 0, external=ext)
    np.savez(f, te=r["te"], prob=r["prob"], ext=r["ext"] if ext else np.zeros((0, 6)))
    json.dump(dict(model=name, setting=setting, n_train=len(tr), n_test=len(te), best_val_f1=r["best_val_f1"], minutes=r["minutes"]),
              open(f.replace(".npz", "_info.json"), "w"), indent=1, default=float)
    print(f"==> {name} {setting}: n_train {len(tr)} ({r['minutes']:.1f} min)", flush=True)
if os.path.exists(f"{OUT}/best.pt"): os.remove(f"{OUT}/best.pt")
print(f"Part A done in {(time.time() - T0) / 60:.0f} min")

# %% [markdown]
# ## Part B1. Load runs, kernel-11 P1 out-of-fold predictions, bootstrap helpers

# %%
RUN = {}
for f in glob.glob(f"{RUNS}/*.npz"):
    z = np.load(f); info = json.load(open(f.replace(".npz", "_info.json")))
    RUN[(info["model"], info["setting"])] = dict(te=z["te"], prob=z["prob"], ext=z["ext"], **info)
P1S = assemble([f"{RUNS}/ConvNeXtV2-T_P1small_f{k}.npz" for k in range(5) if os.path.exists(f"{RUNS}/ConvNeXtV2-T_P1small_f{k}.npz")])
INFO = pd.DataFrame([{k: v for k, v in r.items() if k not in ("te", "prob", "ext")} for r in RUN.values()])
print(INFO.sort_values(["model", "setting"]).round(3).to_string(index=False))

rng = np.random.default_rng(0); B = 2000
ug, ginv = np.unique(groups, return_inverse=True)
W = np.stack([np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[ginv] for _ in range(B)])
def conf(y, p, w=None, k=6): return np.bincount(y * k + p, weights=w, minlength=k * k).reshape(k, k)
def f1c(C):
    tp = np.diag(C); present = C.sum(1) > 0      # macro over classes present in the test set
    return np.mean((2 * tp / np.maximum(C.sum(0) + C.sum(1), 1e-9))[present])
def class_f1(C): tp = np.diag(C); return 2 * tp / np.maximum(C.sum(0) + C.sum(1), 1e-9)
def ci(v): return np.percentile(v, [2.5, 97.5])
def p_two(d): return min(1.0, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / B))
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); r = 0
    for k, i in enumerate(o): r = max(r, min(1, (len(p) - k) * p[i])); adj[i] = r
    return adj
def boot_on(idx, pred):
    y, p = y_all[idx], pred
    return np.array([f1c(conf(y, p, w[idx])) for w in W])

# %% [markdown]
# ## Part B2. Temporal and device shift: same test images, with and without the shift (paired)
# "in-distribution" = kernel-11 P1 out-of-fold prediction (the model saw that date / phone in training).
# "shifted" = the P2 / P3 model (it never saw that date / phone).

# %%
rows = []
for shift, TE in [("P2", P2_TE), ("P3", P3_TE)]:
    for m in MODELS:
        if (m, shift) not in RUN or P1[m] is None: continue
        r = RUN[(m, shift)]; assert np.array_equal(np.sort(r["te"]), np.sort(TE))
        o = np.argsort(r["te"]); idx, ps = r["te"][o], r["prob"][o].argmax(1)
        pi = P1[m][idx].argmax(1)
        b_in, b_sh = boot_on(idx, pi), boot_on(idx, ps)
        d = b_sh - b_in
        rows.append(dict(shift=shift, model=m, n_test=len(idx), f1_in=f1c(conf(y_all[idx], pi)), f1_shift=f1c(conf(y_all[idx], ps)),
                         drop=f1c(conf(y_all[idx], ps)) - f1c(conf(y_all[idx], pi)), d_lo=ci(d)[0], d_hi=ci(d)[1], p=p_two(d),
                         acc_in=(pi == y_all[idx]).mean(), acc_shift=(ps == y_all[idx]).mean()))
SH = pd.DataFrame(rows); SH["p_holm"] = holm(SH.p) if len(SH) else []
SH.to_csv(f"{OUT}/shift_paired.csv", index=False); print(SH.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
for ax, shift, title in [(axes[0], "P2", "Temporal shift (later dates)"), (axes[1], "P3", "Device shift (other phone)")]:
    s = SH[SH['shift'] == shift].reset_index(drop=True)
    x = np.arange(len(s))
    ax.bar(x - 0.2, s.f1_in, 0.4, color="lightgray", label="in-distribution (P1 out-of-fold)")
    ax.bar(x + 0.2, s.f1_shift, 0.4, color=[COLORS[m] for m in s.model], label="shifted")
    for i, r in s.iterrows():
        ax.text(i + 0.2, r.f1_shift + 0.01, f"{r['drop']:+.3f}\np={r.p_holm:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(s.model); ax.set(ylabel="macro-F1 on the same test images", ylim=(0, 1), title=title)
    ax.legend(fontsize=8, loc="lower left")
save(fig, "shift_paired")

# %% [markdown]
# ## Part B3. Device shift: is the drop caused by the new phone or by less training data?
# P3 trains on ~4.5k images with a different class mix (only 237 Sheath Blight images, but 1,485 in its test set), P1 on ~7k.
# The control trains P1 folds on a subsample with **exactly P3-train's per-class counts**, so it matches both size and
# class mix: drop(P3 vs P1) = [P1-matched vs P1] (less / differently mixed data) + [P3 vs P1-matched] (new phone).
# Caveat for P2 (no matched control): later dates also have a different class mix (half of the P2 test set is Sheath Blight).

# %%
DEC = {}
if P1S is not None and ("ConvNeXtV2-T", "P3") in RUN:
    r = RUN[("ConvNeXtV2-T", "P3")]; o = np.argsort(r["te"]); idx = r["te"][o]
    pf, ps_, pp = P1["ConvNeXtV2-T"][idx].argmax(1), P1S[idx].argmax(1), r["prob"][o].argmax(1)
    bf, bs, bp = boot_on(idx, pf), boot_on(idx, ps_), boot_on(idx, pp)
    for k, (a, b, ba, bb) in {"less data (P1-small - P1)": (ps_, pf, bs, bf), "new phone (P3 - P1-small)": (pp, ps_, bp, bs),
                              "total (P3 - P1)": (pp, pf, bp, bf)}.items():
        d = ba - bb; v = f1c(conf(y_all[idx], a)) - f1c(conf(y_all[idx], b))
        DEC[k] = dict(value=v, ci_lo=ci(d)[0], ci_hi=ci(d)[1], p=p_two(d))
    print(pd.DataFrame(DEC).T.round(4))
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (k, v) in enumerate(DEC.items()):
        ax.bar(i, v["value"], yerr=[[v["value"] - v["ci_lo"]], [v["ci_hi"] - v["value"]]], capsize=6, color=["darkorange", "firebrick", "gray"][i])
        ax.text(i, min(v["ci_lo"], 0) - 0.02, f"{v['value']:+.3f}\np={v['p']:.3f}", ha="center", va="top", fontsize=9)
    ax.axhline(0, c="k"); ax.set_xticks(range(3)); ax.set_xticklabels([k.replace(" (", "\n(") for k in DEC], fontsize=9)
    ax.set(ylabel="macro-F1 change (95% CI)", title="ConvNeXtV2-T on phone-B images: data size vs device",
           ylim=(min(v["ci_lo"] for v in DEC.values()) - 0.08, max(0.03, max(v["ci_hi"] for v in DEC.values()) + 0.02)))
    save(fig, "shift_device_decomposition")

# %% [markdown]
# ## Part B4. Per-class: which diseases break under shift?

# %%
pc = []
for _, s in SH.iterrows():
    r = RUN[(s.model, s['shift'])]; o = np.argsort(r["te"]); idx = r["te"][o]
    fin = class_f1(conf(y_all[idx], P1[s.model][idx].argmax(1))); fsh = class_f1(conf(y_all[idx], r["prob"][o].argmax(1)))
    pc.append(pd.Series(fsh - fin, index=SHORT, name=f"{s['shift']} {s.model}"))
if pc:
    PC = pd.DataFrame(pc); PC.to_csv(f"{OUT}/shift_per_class.csv")
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(PC) + 1.5))
    sns.heatmap(PC, annot=True, fmt="+.2f", cmap="RdBu", center=0, ax=ax); ax.set_title("Per-class F1 change under shift (shifted - in-distribution)")
    save(fig, "shift_per_class")

# %% [markdown]
# ## Part B5. External datasets
# Prediction restricted to the classes the dataset shares with RiceLeafDiseaseBD. Reference ("in-domain") = the same
# model's P1 out-of-fold predictions on RiceLeafDiseaseBD images of the same classes, with the same restriction.
# External CIs resample images (their duplicate structure is unknown); in-domain CIs resample near-duplicate groups.

# %%
rng2 = np.random.default_rng(1)
erows, ECM = [], {}
for ds in EXT_DS:
    e = EXT.index[EXT.dataset == ds].values; ye = EXT.label.values[e]; cls = sorted(set(ye))
    remap = {c: i for i, c in enumerate(cls)}; ye_r = np.array([remap[v] for v in ye])
    dom = np.where(np.isin(y_all, cls))[0]; yd_r = np.array([remap[v] for v in y_all[dom]])
    Wd = W[:, dom]; We = np.stack([np.bincount(rng2.integers(0, len(e), len(e)), minlength=len(e)) for _ in range(B)])
    for m in MODELS:
        if (m, "ALL") not in RUN or P1[m] is None: continue
        pe = RUN[(m, "ALL")]["ext"][e][:, cls].argmax(1)
        pd_ = P1[m][dom][:, cls].argmax(1)
        k = len(cls)
        be = np.array([f1c(conf(ye_r, pe, w, k)) for w in We]); bd = np.array([f1c(conf(yd_r, pd_, w, k)) for w in Wd])
        fe, fd = f1c(conf(ye_r, pe, k=k)), f1c(conf(yd_r, pd_, k=k)); d = be - bd
        conf_e = RUN[(m, "ALL")]["ext"][e][:, cls].max(1).mean()
        erows.append(dict(dataset=ds, classes=", ".join(SHORT[c] for c in cls), n=len(e), model=m, f1_in_domain=fd, f1_external=fe,
                          drop=fe - fd, d_lo=ci(d)[0], d_hi=ci(d)[1], p=p_two(d), ext_lo=ci(be)[0], ext_hi=ci(be)[1],
                          acc_external=(pe == ye_r).mean(), chance=1 / k, mean_conf_external=conf_e))
        ECM[(ds, m)] = (confusion_matrix(ye_r, pe, labels=range(k), normalize="true"), [SHORT[c] for c in cls])
EXR = pd.DataFrame(erows); EXR["p_holm"] = holm(EXR.p) if len(EXR) else []
EXR.to_csv(f"{OUT}/shift_external.csv", index=False); print(EXR.round(4).to_string(index=False))

if len(EXR):
    fig, axes = plt.subplots(1, len(EXT_DS), figsize=(5 * len(EXT_DS), 4.5), sharey=True)
    for ax, ds in zip(np.atleast_1d(axes), EXT_DS):
        s = EXR[EXR.dataset == ds].reset_index(drop=True); x = np.arange(len(s))
        ax.bar(x - 0.2, s.f1_in_domain, 0.4, color="lightgray", label="RiceLeafDiseaseBD (P1 out-of-fold)")
        ax.bar(x + 0.2, s.f1_external, 0.4, yerr=[s.f1_external - s.ext_lo, s.ext_hi - s.f1_external], capsize=4,
               color=[COLORS[m] for m in s.model], label="external")
        ax.axhline(s.chance.iat[0] if len(s) else 0, ls="--", c="k", lw=0.8, label="chance")
        for i, r in s.iterrows(): ax.text(i + 0.2, r.ext_hi + 0.01, f"{r['drop']:+.2f}", ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(s.model, rotation=20); ax.set(title=f"{ds}\n({s.classes.iat[0] if len(s) else ''}; n={s.n.iat[0] if len(s) else 0})", ylim=(0, 1.05))
    np.atleast_1d(axes)[0].set_ylabel("macro-F1 over shared classes"); np.atleast_1d(axes)[0].legend(fontsize=8, loc="lower left")
    save(fig, "shift_external")

    best = EXR.groupby("model").f1_external.mean().idxmax()
    fig, axes = plt.subplots(1, len(EXT_DS), figsize=(4.5 * len(EXT_DS), 4))
    for ax, ds in zip(np.atleast_1d(axes), EXT_DS):
        if (ds, best) in ECM:
            cm, lab = ECM[(ds, best)]
            sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, xticklabels=lab, yticklabels=lab, ax=ax, cbar=False)
            ax.set(title=f"{ds}: {best}", xlabel="predicted", ylabel="true")
    save(fig, "shift_external_confusion")

# %% [markdown]
# ## Part B6. Does the ranking of models transfer?
# If the in-domain ranking (kernel 11) also holds under shift, model selection on RiceLeafDiseaseBD is meaningful.

# %%
rk = {}
for m in MODELS:
    if P1[m] is None: continue
    rk.setdefault("in-domain (P1)", {})[m] = f1c(conf(y_all, P1[m].argmax(1)))
for _, s in SH.iterrows(): rk.setdefault(f"{s['shift']} shifted", {})[s.model] = s.f1_shift
for ds in EXT_DS:
    for _, s in EXR[EXR.dataset == ds].iterrows(): rk.setdefault(ds, {})[s.model] = s.f1_external
RK = pd.DataFrame(rk); RK.to_csv(f"{OUT}/shift_ranking.csv"); print(RK.round(3))
taus = {c: stats.kendalltau(RK["in-domain (P1)"], RK[c], nan_policy="omit").statistic for c in RK.columns[1:]}
print("Kendall tau vs in-domain ranking:", {k: round(v, 2) for k, v in taus.items()})
fig, ax = plt.subplots(figsize=(10, 4))
sns.heatmap(RK.rank(ascending=False).T, annot=RK.T.round(3), fmt="", cmap="viridis_r", ax=ax, cbar_kws={"label": "rank (1 = best)"})
ax.set_title("Macro-F1 per setting (colour = rank within setting)")
save(fig, "shift_ranking")

# %% [markdown]
# ## Part B7. Summary

# %%
lines = []
for _, r in SH.iterrows():
    lines.append(f"{r['shift']} {r.model}: {r.f1_in:.3f} -> {r.f1_shift:.3f} ({r['drop']:+.3f}, 95% CI {r.d_lo:+.3f} to {r.d_hi:+.3f}, Holm p = {r.p_holm:.3f})")
for k, v in DEC.items(): lines.append(f"Device decomposition, {k}: {v['value']:+.3f} (95% CI {v['ci_lo']:+.3f} to {v['ci_hi']:+.3f}, p = {v['p']:.3f})")
for _, r in EXR.iterrows():
    lines.append(f"External {r.dataset} ({r.classes}) {r.model}: {r.f1_external:.3f} vs in-domain {r.f1_in_domain:.3f} ({r['drop']:+.3f}, Holm p = {r.p_holm:.3f}); chance {r.chance:.2f}")
lines.append("Ranking transfer (Kendall tau vs in-domain): " + ", ".join(f"{k} {v:.2f}" for k, v in taus.items()))
print("\n".join(lines))
json.dump(dict(paired_shift=SH.to_dict("records"), device_decomposition=DEC, external=EXR.to_dict("records"), ranking=RK.to_dict(),
               kendall_tau=taus, summary=lines, minutes=(time.time() - T0) / 60), open(f"{OUT}/shift_summary.json", "w"), indent=1, default=float)

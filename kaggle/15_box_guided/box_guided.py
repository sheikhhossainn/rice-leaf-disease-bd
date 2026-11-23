# %% [markdown]
# # RLD 15: Box-guided training: right for the right reasons, and does it transfer better?
#
# RiceLeafDiseaseBD has ~70k lesion boxes that a plain classifier never uses. Kernel 09 showed Grad-CAM only modestly
# overlaps the lesions, and kernel 14 tests how much accuracy is lost when the date, phone or farm changes. If a model
# partly relies on background / capture cues, **forcing it to look at lesions** should (H1) move its attention onto the
# lesions and (H2) make it more robust under shift, even if in-distribution accuracy does not change.
#
# **Method.** ConvNeXtV2-T + a small heatmap head on stage-3 features (14 x 14 at 224 px), trained with
# `loss = cross-entropy + lambda * BCE(heatmap, box mask)`. The box mask goes through the **same** random crop / flip /
# rotation as the image. Healthy images have an all-zero mask (no lesion anywhere); diseased images without boxes are
# excluded from the heatmap loss. **Control**: the identical network and pipeline with lambda = 0, same seeds.
#
# | Setting | Train | Test | Hypothesis tested |
# |---|---|---|---|
# | P1 (5 grouped folds) | 4/5 groups | 1/5 groups | accuracy unchanged? attention on lesions (H1)? |
# | P3 (device) | phone A | phone B | smaller drop under device shift (H2)? |
# | ALL | all images | 3 external datasets | better on other farms / cameras (H2)? |
#
# **Prior evidence (kernel 06, 2 folds, different pipeline):** the same idea changed macro-F1 by -0.025 and +0.006 while
# raising the pointing game from ~0.07 to ~0.55; kernels 03 and 05 showed that higher resolution and detector crops do not
# raise accuracy either. So **no accuracy gain is expected**; the open questions are localisation (H1), robustness (H2) and
# whether the weakest class (Leaf Smut) benefits.
#
# **Statistics.** Paired group bootstrap (B = 2000) on the same images, Holm over the family of tests. Localisation:
# pointing game (is the attention peak inside an annotated lesion?) against its chance level (lesion area share).
# H2 uses a difference-in-differences: (drop of the box model) - (drop of the control), each drop measured on the same
# phone-B images against the model's own P1 out-of-fold prediction.

# %%
import os, glob, json, time, random, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
T0 = time.time()
OUT = "/kaggle/working"; FIG = f"{OUT}/figs"; RUNS = f"{OUT}/runs"
for d in (FIG, RUNS): os.makedirs(d, exist_ok=True)
CLASSES = ["Healthy", "Blast", "Brown Spot", "Leaf Smut", "Rice Tungro", "Sheath Blight"]
SHORT = ["Healthy", "Blast", "BrownSpot", "LeafSmut", "Tungro", "ShBlight"]
EPOCHS, BS, LR, WD, SIZE = 12, 32, 1e-4, 0.05, 224
LOAD, G, MASK = SIZE * 8 // 7, SIZE // 16, 64          # image kept at 256 px, heatmap 14 x 14, stored masks 64 x 64
ARCH = "convnextv2_tiny.fcmae_ft_in22k_in1k"
LAMBDA = 0.5
TIME_BUDGET_H = 10.3
VARIANTS = {"control": 0.0, "box-guided": LAMBDA}
COLORS = {"control": "gray", "box-guided": "seagreen"}
P3_SEEDS = [0, 1, 2]                                   # the device-shift test is repeated over 3 seeds (single runs are too noisy)
EXT_KEYS = [("blast", 1), ("brow", 2), ("tung", 4), ("turg", 4), ("sheath", 5), ("shath", 5), ("smut", 3), ("healthy", 0)]
EXT_SOURCES = {"Dhan-Shomadhan field": "Dhan-Shomadhan/Field*/*", "Dhan-Shomadhan white bg": "Dhan-Shomadhan/White*/*",
               "UCI rice leaf": "rice_leaf_diseases/*", "Rice Diseases (VN)": "LabelledRice/Labelled/*"}

def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{FIG}/{name}.png", dpi=150); fig.savefig(f"{FIG}/{name}.pdf"); plt.show()

def find(pattern):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    assert hits, f"input file not found: {pattern}"
    return hits[0]

def tag(name): return name.replace(" ", "_").replace("/", "").replace("-", "_")

# %% [markdown]
# ## Part A1. Images, lesion box masks and external datasets

# %%
def find_folds():
    for f in glob.glob("/kaggle/input/**/folds.csv", recursive=True):
        d = pd.read_csv(f)
        if d.cache_path.str.startswith("cache384").all(): return d
    raise FileNotFoundError("kernel 10 folds.csv not found")
df = find_folds()
CACHE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(find("cache384/*/*.jpg"))))
y_all, groups = df.label.values, df.group_id.values
boxes = pd.read_csv(find("boxes_v2_remapped.csv"))
key = dict(zip(zip(df.cls, df.stem), range(len(df))))
boxes["i"] = [key.get(k, -1) for k in zip(boxes.cls, boxes.stem)]
boxes = boxes[boxes.i >= 0]

def render(bx, n, grow=1.5, min_cells=1):
    """Boxes (xc, yc, w, h normalised) -> n x n mask; boxes enlarged by `grow`, at least `min_cells` heatmap cells wide."""
    m = np.zeros((n, n), np.uint8); c = (np.arange(n) + 0.5) / n; mn = min_cells * 0.5 / G
    for x, y, w, h in bx:
        hw, hh = max(grow * w / 2, mn), max(grow * h / 2, mn)
        m[np.ix_(np.abs(c - y) <= hh, np.abs(c - x) <= hw)] = 1
    return m
BX = boxes.groupby("i")[["xc", "yc", "w", "h"]].apply(lambda d: d.values).to_dict()
MASKS = np.stack([render(BX.get(i, []), MASK) for i in range(len(df))])
HAS_BOX = np.array([i in BX for i in range(len(df))])
MASK_OK = HAS_BOX | (y_all == 0)              # healthy = known "no lesion"; diseased without boxes = unknown, no heatmap loss
print(f"images with boxes {HAS_BOX.sum()}, used for the heatmap loss {MASK_OK.sum()} of {len(df)}")
print("mask coverage (share of 14x14 cells inside an enlarged box), diseased images with boxes:",
      round(np.mean([render(BX[i], G).mean() for i in np.where(HAS_BOX)[0]]), 3))

def find_dirs(pattern):
    return sorted({h for depth in range(0, 6) for h in glob.glob("/kaggle/input/" + "*/" * depth + pattern) if os.path.isdir(h)})
def label_of(folder):
    return next((lab for k, lab in EXT_KEYS if k in folder.lower()), None)
EXT_ROWS = []
for ds, pat in EXT_SOURCES.items():
    dirs = find_dirs(pat); assert dirs, f"external dataset not mounted: {ds}"
    for d in dirs:
        lab = label_of(os.path.basename(d.rstrip("/")))
        if lab is None: continue
        EXT_ROWS += [dict(dataset=ds, label=lab, path=f) for f in sorted(glob.glob(f"{d}/*")) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
EXT = pd.DataFrame(EXT_ROWS); EXT_DS = list(EXT_SOURCES)
print(EXT.groupby(["dataset", "label"]).size())
def load(path):
    im = Image.open(path); im.draft("RGB", (2 * LOAD, 2 * LOAD))
    return np.asarray(im.convert("RGB").resize((LOAD, LOAD), Image.BICUBIC))
with ThreadPoolExecutor(8) as ex:
    IMGS = np.stack(list(ex.map(lambda r: load(f"{CACHE_ROOT}/{r}"), df.cache_path)))
    EXT_IMGS = np.stack(list(ex.map(load, EXT.path)))
print("cache", IMGS.shape, "external", EXT_IMGS.shape)

ex_i = [np.where(HAS_BOX & (y_all == c))[0][0] for c in range(1, 6)]
fig, axes = plt.subplots(2, 5, figsize=(16, 6.5))
for k, i in enumerate(ex_i):
    axes[0, k].imshow(IMGS[i]); axes[0, k].set_title(CLASSES[y_all[i]], fontsize=9)
    axes[1, k].imshow(IMGS[i]); axes[1, k].imshow(np.kron(render(BX[i], G), np.ones((LOAD // G + 1, LOAD // G + 1)))[:LOAD, :LOAD], alpha=0.45, cmap="Greens")
    for a in axes[:, k]: a.axis("off")
axes[1, 0].set_title("target heatmap (14 x 14, boxes x1.5)", fontsize=9)
save(fig, "box_targets")

# %% [markdown]
# ## Part A2. Model and training (kernel 11 recipe + heatmap head; the mask follows the image's augmentation)

# %%
import torch, torch.nn as nn, torch.nn.functional as F, timm
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU", "| timm", timm.__version__)

class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.m = timm.create_model(ARCH, pretrained=True, num_classes=6, drop_path_rate=0.1)
        s.hm = nn.Sequential(nn.Conv2d(s.m.feature_info[2]["num_chs"], 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 1, 1))
    def forward(s, x, keep=False):
        x = s.m.stem(x)
        for i, st in enumerate(s.m.stages):
            x = st(x)
            if i == 2:
                f3 = x
                if keep: f3.retain_grad(); s.f3 = f3
        return s.m.forward_head(s.m.norm_pre(x)), s.hm(f3)[:, 0]

def augment(x, m, out_size, scale=(0.6, 1.0), ratio=(3 / 4, 4 / 3), max_rot=20, jitter=0.2):
    """Kernel 10's augmentation; the same affine transform is applied to the box mask m (B, 1, 64, 64) -> (B, G, G)."""
    B, d = x.shape[0], x.device
    U = lambda lo, hi: torch.empty(B, device=d).uniform_(lo, hi)
    area, logr = U(*scale), U(np.log(ratio[0]), np.log(ratio[1]))
    w = torch.sqrt(area * torch.exp(logr)).clamp(max=1); h = torch.sqrt(area / torch.exp(logr)).clamp(max=1)
    cx, cy = U(-1, 1) * (1 - w), U(-1, 1) * (1 - h)
    a = U(-max_rot, max_rot) * np.pi / 180
    fx = torch.where(torch.rand(B, device=d) < 0.5, -1.0, 1.0); fy = torch.where(torch.rand(B, device=d) < 0.5, -1.0, 1.0)
    theta = torch.stack([torch.stack([w * fx * torch.cos(a), -h * fy * torch.sin(a), cx], 1),
                         torch.stack([w * fx * torch.sin(a), h * fy * torch.cos(a), cy], 1)], 1)
    y = F.grid_sample(x, F.affine_grid(theta, (B, 3, out_size, out_size), align_corners=False), mode="bilinear", padding_mode="reflection", align_corners=False)
    mg = F.grid_sample(m, F.affine_grid(theta, (B, 1, G * 4, G * 4), align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)
    mg = (F.max_pool2d(mg, 4) > 0.25).float()[:, 0]              # cell = 1 if any part of it is lesion
    y = y * U(1 - jitter, 1 + jitter)[:, None, None, None]
    mu = y.mean((1, 2, 3), keepdim=True); y = (y - mu) * U(1 - jitter, 1 + jitter)[:, None, None, None] + mu
    g = y.mean(1, keepdim=True); y = (y - g) * U(1 - jitter, 1 + jitter)[:, None, None, None] + g
    return y.clamp(0, 1), mg

def eval_mask(m): return (F.max_pool2d(F.interpolate(m, size=(G * 4, G * 4), mode="bilinear", align_corners=False), 4) > 0.25).float()[:, 0]

def batches(src, idx, train, net):
    cfg = net.m.pretrained_cfg
    mean = torch.tensor(cfg["mean"], device=dev)[None, :, None, None]; std = torch.tensor(cfg["std"], device=dev)[None, :, None, None]
    idx = np.random.permutation(idx) if train else idx
    stop = len(idx) - BS + 1 if train else len(idx)
    for s in range(0, max(stop, 1), BS):
        b = idx[s:s + BS]
        x = torch.from_numpy(src[b]).to(dev).permute(0, 3, 1, 2).float().div(255)
        if src is IMGS:
            m = torch.from_numpy(MASKS[b]).to(dev)[:, None].float()
            x, m = augment(x, m, SIZE) if train else (F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", antialias=True, align_corners=False), eval_mask(m))
        else:
            x = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", antialias=True, align_corners=False); m = None
        yield (x - mean) / std, m, b

@torch.no_grad()
def predict(net, src, idx):
    net.eval(); P, H = [], []
    for x, _, _ in batches(src, idx, False, net):
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            lo, hm = net(x)
        P.append(lo.float().softmax(1).cpu()); H.append(hm.float().sigmoid().cpu())
    return torch.cat(P).numpy(), torch.cat(H).numpy()

def gradcam(net, idx):
    """Grad-CAM of the predicted class on stage-3 features (14 x 14), same resolution as the heatmap head."""
    net.eval(); out = []
    for x, _, _ in batches(IMGS, idx, False, net):
        x = x.requires_grad_(False)
        lo, _ = net(x, keep=True)
        net.zero_grad(set_to_none=True)
        lo.gather(1, lo.argmax(1, keepdim=True)).sum().backward()
        f, g = net.f3, net.f3.grad
        out.append(F.relu((g.mean((2, 3), keepdim=True) * f).sum(1)).detach().float().cpu())
    return torch.cat(out).numpy()

def train_run(variant, tr_all, te, seed, external=False, epochs=EPOCHS, max_imgs=None):
    lam = VARIANTS[variant]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    a, b = next(GroupShuffleSplit(1, test_size=0.1, random_state=seed).split(tr_all, groups=groups[tr_all]))
    tr, va = tr_all[a], tr_all[b]
    if max_imgs: tr, va, te = tr[:max_imgs], va[:max_imgs // 4], te[:max_imgs // 4]
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=epochs * (len(tr) // BS), pct_start=0.1)
    scaler, ce = torch.amp.GradScaler(enabled=dev.type == "cuda"), nn.CrossEntropyLoss(label_smoothing=0.1)
    pw = torch.tensor(5.0, device=dev)                      # lesion cells are rare: up-weight positives
    best, ckpt, t0 = -1, f"{OUT}/best.pt", time.time()
    for ep in range(epochs):
        net.train(); tl = th = 0.0; nb = 0
        for x, m, b_ in batches(IMGS, tr, True, net):
            yb = torch.from_numpy(y_all[b_]).to(dev); ok = torch.from_numpy(MASK_OK[b_]).to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                lo, hm = net(x)
                lc = ce(lo, yb)
                lh = F.binary_cross_entropy_with_logits(hm.float()[ok], m[ok], pos_weight=pw) if ok.any() else lo.sum() * 0
                loss = lc + lam * lh
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += lc.item(); th += lh.item(); nb += 1
        vf1 = f1_score(y_all[va], predict(net, IMGS, va)[0].argmax(1), average="macro")
        print(f"{variant} ep{ep + 1:2d} ce {tl / max(nb, 1):.3f} heat {th / max(nb, 1):.3f} val-F1 {vf1:.3f} [{(time.time() - T0) / 60:.0f} min]", flush=True)
        if vf1 > best: best = vf1; torch.save(net.state_dict(), ckpt)
    net.load_state_dict(torch.load(ckpt, map_location=dev))
    prob, heat = predict(net, IMGS, te) if len(te) else (np.zeros((0, 6)), np.zeros((0, G, G)))
    cam = gradcam(net, te) if len(te) else np.zeros((0, G, G))
    ext = predict(net, EXT_IMGS, np.arange(min(len(EXT_IMGS), 64) if max_imgs else len(EXT_IMGS)))[0] if external else np.zeros((0, 6))
    del net, opt; torch.cuda.empty_cache()
    return dict(te=te, prob=prob, heat=heat, cam=cam, ext=ext, best_val_f1=best, minutes=(time.time() - t0) / 60)

# %% [markdown]
# ## Part A3. Smoke test (both variants; checks that the augmented mask still lies on the augmented lesions)

# %%
torch.manual_seed(0)
i = ex_i[0]
x = torch.from_numpy(IMGS[[i]]).to(dev).permute(0, 3, 1, 2).float().div(255); m = torch.from_numpy(MASKS[[i]]).to(dev)[:, None].float()
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
for ax in axes:
    xa, ma = augment(x, m, SIZE)
    ax.imshow(xa[0].permute(1, 2, 0).cpu().numpy())
    ax.imshow(np.kron(ma[0].cpu().numpy(), np.ones((SIZE // G, SIZE // G))), alpha=0.4, cmap="Greens"); ax.axis("off")
fig.suptitle("Augmented image + augmented lesion mask (must move together)")
save(fig, "box_augment_check")
for v in VARIANTS:
    r = train_run(v, np.arange(len(df)), np.where(df.fold_P1 == 0)[0], 0, external=True, epochs=1, max_imgs=96)
    assert r["prob"].shape[1] == 6 and r["cam"].shape[1:] == (G, G) and r["heat"].shape[1:] == (G, G)
print("SMOKE OK")

# %% [markdown]
# ## Part A4. Full training (ordered by importance)
# P1 folds (control and box-guided alternate per fold), then ALL (external test), then P3 for 3 seeds.

# %%
P3_TR, P3_TE = np.where(df.P3_split == "train")[0], np.where(df.P3_split == "test")[0]
JOBS = []
for k in range(5):
    for v in VARIANTS: JOBS.append((v, f"P1_f{k}", np.where(df.fold_P1 != k)[0], np.where(df.fold_P1 == k)[0], k, False))
for v in VARIANTS: JOBS.append((v, "ALL", np.arange(len(df)), np.array([], int), 0, True))
for sd in P3_SEEDS:
    for v in VARIANTS: JOBS.append((v, f"P3_s{sd}", P3_TR, P3_TE, sd, False))
for v, setting, tr, te, seed, ext in JOBS:
    f = f"{RUNS}/{tag(v)}_{setting}.npz"
    if os.path.exists(f): continue
    if (time.time() - T0) / 3600 > TIME_BUDGET_H:
        print("time budget reached, skipping", v, setting); continue
    r = train_run(v, tr, te, seed, external=ext)
    np.savez_compressed(f, te=r["te"], prob=r["prob"], heat=r["heat"].astype(np.float16), cam=r["cam"].astype(np.float16), ext=r["ext"])
    json.dump(dict(variant=v, setting=setting, n_train=len(tr), best_val_f1=r["best_val_f1"], minutes=r["minutes"]),
              open(f.replace(".npz", "_info.json"), "w"), indent=1, default=float)
    print(f"==> {v} {setting} ({r['minutes']:.1f} min)", flush=True)
if os.path.exists(f"{OUT}/best.pt"): os.remove(f"{OUT}/best.pt")
print(f"Part A done in {(time.time() - T0) / 60:.0f} min")

# %% [markdown]
# ## Part B1. Collect predictions, attention maps and bootstrap helpers

# %%
R = {}
for f in glob.glob(f"{RUNS}/*.npz"):
    z = np.load(f); info = json.load(open(f.replace(".npz", "_info.json")))
    R[(info["variant"], info["setting"])] = dict(**{k: z[k] for k in z.files}, **info)
def oof(v, field="prob"):
    fs = [R.get((v, f"P1_f{k}")) for k in range(5)]
    if any(r is None for r in fs): return None
    shape = (len(df), 6) if field == "prob" else (len(df), G, G)
    P = np.zeros(shape, np.float32)
    for r in fs: P[r["te"]] = r[field]
    return P
PROB = {v: oof(v) for v in VARIANTS}; HEAT = {v: oof(v, "heat") for v in VARIANTS}; CAM = {v: oof(v, "cam") for v in VARIANTS}
print("complete P1 variants:", [v for v, p in PROB.items() if p is not None])

rng = np.random.default_rng(0); B = 2000
ug, ginv = np.unique(groups, return_inverse=True)
W = np.stack([np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[ginv] for _ in range(B)])
def conf(y, p, w=None, k=6): return np.bincount(y * k + p, weights=w, minlength=k * k).reshape(k, k)
def f1c(C):
    tp = np.diag(C); present = C.sum(1) > 0
    return np.mean((2 * tp / np.maximum(C.sum(0) + C.sum(1), 1e-9))[present])
def class_f1(C): tp = np.diag(C); return 2 * tp / np.maximum(C.sum(0) + C.sum(1), 1e-9)
def boot_on(idx, pred): return np.array([f1c(conf(y_all[idx], pred, w[idx])) for w in W])
def ci(v): return np.percentile(v, [2.5, 97.5])
def p_two(d): return min(1.0, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / B))
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); r = 0
    for k, i in enumerate(o): r = max(r, min(1, (len(p) - k) * p[i])); adj[i] = r
    return adj
TESTS = []                                       # (name, estimate, ci_lo, ci_hi, p) for the Holm family

# %% [markdown]
# ## Part B2. In-distribution accuracy (P1): does box guidance cost or gain accuracy?

# %%
ALLI = np.arange(len(df)); ACC = {}
if all(p is not None for p in PROB.values()):
    pc, pb = PROB["control"].argmax(1), PROB["box-guided"].argmax(1)
    bc, bb = boot_on(ALLI, pc), boot_on(ALLI, pb); d = bb - bc
    ACC = dict(f1_control=f1c(conf(y_all, pc)), f1_box=f1c(conf(y_all, pb)), ci_control=ci(bc).tolist(), ci_box=ci(bb).tolist())
    TESTS.append(("P1 macro-F1: box-guided - control", ACC["f1_box"] - ACC["f1_control"], *ci(d), p_two(d)))
    PCF = pd.DataFrame({v: class_f1(conf(y_all, PROB[v].argmax(1))) for v in VARIANTS}, index=SHORT)
    ls = lambda pred, w: class_f1(conf(y_all, pred, w))[3]
    dls = np.array([ls(pb, w) - ls(pc, w) for w in W])
    TESTS.append(("P1 Leaf Smut F1: box-guided - control", ls(pb, None) - ls(pc, None), *ci(dls), p_two(dls)))
    print(pd.Series(ACC)); print(PCF.round(3))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    for k, v in enumerate(VARIANTS):
        f, (lo, hi) = (ACC["f1_control"], ACC["ci_control"]) if v == "control" else (ACC["f1_box"], ACC["ci_box"])
        axes[0].bar(k, f, yerr=[[f - lo], [hi - f]], capsize=6, color=COLORS[v]); axes[0].text(k, hi + 0.005, f"{f:.3f}", ha="center")
    axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(list(VARIANTS))
    axes[0].set(ylabel="pooled out-of-fold macro-F1 (95% CI)", ylim=(min(ACC["ci_control"][0], ACC["ci_box"][0]) - 0.05, max(ACC["ci_control"][1], ACC["ci_box"][1]) + 0.03),
                title=f"P1 accuracy: difference {TESTS[-1][1]:+.3f} (p = {TESTS[-1][4]:.3f})")
    PCF.plot.bar(ax=axes[1], color=[COLORS[v] for v in VARIANTS], rot=0); axes[1].set(ylabel="F1", title="Per-class F1 (P1)")
    save(fig, "box_accuracy")

# %% [markdown]
# ## Part B3. Localisation (H1): is the model's attention on the lesions?
# **Pointing game**: for each diseased test image with boxes, is the maximum of the attention map inside an (enlarged)
# lesion box? Chance = share of the 14 x 14 cells inside boxes. Measured for Grad-CAM of both variants and for the
# heatmap head of the box-guided model. Paired group bootstrap for Grad-CAM box-guided vs control.

# %%
LOC = {}
if all(c is not None for c in CAM.values()):
    ev = np.where(HAS_BOX & (y_all > 0))[0]
    tgt = np.stack([render(BX[i], G) for i in ev]).reshape(len(ev), -1)
    chance = tgt.mean(1)
    def hits(maps):
        return tgt[np.arange(len(ev)), maps[ev].reshape(len(ev), -1).argmax(1)].astype(float)
    H = {"Grad-CAM, control": hits(CAM["control"]), "Grad-CAM, box-guided": hits(CAM["box-guided"]), "heatmap head, box-guided": hits(HEAT["box-guided"])}
    Wl = W[:, ev]
    def wmean(v): return (Wl * v).sum(1) / Wl.sum(1)
    for k, v in H.items():
        bv = wmean(v); LOC[k] = dict(value=v.mean(), ci_lo=ci(bv)[0], ci_hi=ci(bv)[1])
    LOC["chance"] = dict(value=chance.mean(), ci_lo=ci(wmean(chance))[0], ci_hi=ci(wmean(chance))[1])
    d = wmean(H["Grad-CAM, box-guided"]) - wmean(H["Grad-CAM, control"])
    TESTS.append(("pointing game (Grad-CAM): box-guided - control", H["Grad-CAM, box-guided"].mean() - H["Grad-CAM, control"].mean(), *ci(d), p_two(d)))
    d = wmean(H["Grad-CAM, control"]) - wmean(chance)
    TESTS.append(("pointing game (Grad-CAM) control - chance", H["Grad-CAM, control"].mean() - chance.mean(), *ci(d), p_two(d)))
    LOC_CLASS = pd.DataFrame({k: pd.Series(v).groupby(y_all[ev]).mean() for k, v in {**H, "chance": chance}.items()}).rename(index=dict(enumerate(SHORT)))
    print(pd.DataFrame(LOC).T.round(3)); print(LOC_CLASS.round(3))
    LOC_CLASS.to_csv(f"{OUT}/box_pointing_by_class.csv")

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.3))
    ks = list(LOC)
    axes[0].bar(range(len(ks)), [LOC[k]["value"] for k in ks], yerr=[[LOC[k]["value"] - LOC[k]["ci_lo"] for k in ks], [LOC[k]["ci_hi"] - LOC[k]["value"] for k in ks]],
                capsize=5, color=["gray", "seagreen", "darkgreen", "lightgray"])
    for j, k in enumerate(ks): axes[0].text(j, LOC[k]["ci_hi"] + 0.01, f"{LOC[k]['value']:.2f}", ha="center")
    axes[0].set_xticks(range(len(ks))); axes[0].set_xticklabels([k.replace(", ", "\n") for k in ks], fontsize=9)
    axes[0].set(ylabel="pointing-game hit rate (95% CI)", ylim=(0, 1), title="Is the attention peak on a lesion?")
    LOC_CLASS.drop(index="Healthy", errors="ignore").plot.bar(ax=axes[1], color=["gray", "seagreen", "darkgreen", "lightgray"], rot=0)
    axes[1].set(ylabel="hit rate", title="Pointing game by class", ylim=(0, 1)); axes[1].legend(fontsize=8)
    save(fig, "box_pointing_game")

    show = [np.where(HAS_BOX & (y_all == c))[0] for c in range(1, 6)]
    show = [s[len(s) // 2] for s in show]
    fig, axes = plt.subplots(4, 5, figsize=(16, 13))
    up = lambda a: np.kron(a / max(a.max(), 1e-9), np.ones((LOAD // G + 1, LOAD // G + 1)))[:LOAD, :LOAD]
    for c, i in enumerate(show):
        axes[0, c].imshow(IMGS[i]); axes[0, c].imshow(up(render(BX[i], G)), alpha=0.4, cmap="Greens"); axes[0, c].set_title(f"{CLASSES[y_all[i]]}: lesion boxes", fontsize=9)
        for r_, (nm, mp) in enumerate([("Grad-CAM control", CAM["control"]), ("Grad-CAM box-guided", CAM["box-guided"]), ("heatmap head", HEAT["box-guided"])], 1):
            axes[r_, c].imshow(IMGS[i]); axes[r_, c].imshow(up(mp[i]), alpha=0.5, cmap="jet"); axes[r_, c].set_title(nm, fontsize=9)
    for a in axes.flat: a.axis("off")
    save(fig, "box_attention_examples")

# %% [markdown]
# ## Part B4. Robustness under device shift (H2), difference-in-differences over 3 seeds
# For each variant and seed: drop = macro-F1 on phone-B images by the P3 model (never saw phone B) minus macro-F1 on the
# same images by the variant's own P1 out-of-fold prediction (did see phone B). H2 predicts a **smaller drop** for the
# box-guided model. The bootstrap is applied to the seed-averaged drop; single-seed drops are shown as dots.

# %%
DID = {}
seeds_ok = [sd for sd in P3_SEEDS if all((v, f"P3_s{sd}") in R for v in VARIANTS)]
if all(p is not None for p in PROB.values()) and seeds_ok:
    idx = np.sort(R[("control", f"P3_s{seeds_ok[0]}")]["te"])
    def shifted(v, sd):
        r = R[(v, f"P3_s{sd}")]; return r["prob"][np.argsort(r["te"])].argmax(1)
    BD, PSD = {}, {}
    for v in VARIANTS:
        pin = PROB[v][idx].argmax(1); b_in = boot_on(idx, pin); f_in = f1c(conf(y_all[idx], pin))
        per = [f1c(conf(y_all[idx], shifted(v, sd))) - f_in for sd in seeds_ok]
        BD[v] = np.mean([boot_on(idx, shifted(v, sd)) for sd in seeds_ok], 0) - b_in
        DID[v] = dict(f1_in=f_in, drop=float(np.mean(per)), per_seed=per, ci=ci(BD[v]).tolist())
    d = BD["box-guided"] - BD["control"]
    per = [a - b for a, b in zip(DID["box-guided"]["per_seed"], DID["control"]["per_seed"])]
    DID["difference (box - control)"] = dict(drop=float(np.mean(per)), per_seed=per, ci=ci(d).tolist(), p=p_two(d))
    TESTS.append((f"device-shift drop: box-guided - control (DiD, {len(seeds_ok)} seeds)", float(np.mean(per)), *ci(d), p_two(d)))
    sb = np.mean([boot_on(idx, shifted("box-guided", sd)) for sd in seeds_ok], 0); sc = np.mean([boot_on(idx, shifted("control", sd)) for sd in seeds_ok], 0)
    est = np.mean([f1c(conf(y_all[idx], shifted("box-guided", sd))) - f1c(conf(y_all[idx], shifted("control", sd))) for sd in seeds_ok])
    TESTS.append((f"P3 macro-F1: box-guided - control ({len(seeds_ok)} seeds)", est, *ci(sb - sc), p_two(sb - sc)))
    print(json.dumps(DID, indent=1, default=float))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ks = list(DID)
    for j, k in enumerate(ks):
        v = DID[k]; ax.bar(j, v["drop"], yerr=[[v["drop"] - v["ci"][0]], [v["ci"][1] - v["drop"]]], capsize=6, color=["gray", "seagreen", "navy"][j], alpha=0.85)
        ax.scatter([j] * len(v["per_seed"]), v["per_seed"], color="k", s=14, zorder=3)
        ax.text(j, min(v["ci"][0], min(v["per_seed"]), 0) - 0.01, f"{v['drop']:+.3f}" + (f"\np={v['p']:.3f}" if "p" in v else ""), ha="center", va="top", fontsize=9)
    ax.axhline(0, c="k"); ax.set_xticks(range(len(ks))); ax.set_xticklabels(["control\ndrop", "box-guided\ndrop", "difference\n(DiD)"])
    lo_ = min(min(v["ci"][0], min(v["per_seed"])) for v in DID.values())
    ax.set(ylabel="macro-F1 change on phone-B images (95% CI)", title=f"Device shift: does box guidance reduce the drop? (dots = seeds)",
           ylim=(lo_ - 0.07, max(0.03, max(max(v["ci"][1], max(v["per_seed"])) for v in DID.values()) + 0.02)))
    save(fig, "box_device_shift")

# %% [markdown]
# ## Part B5. External datasets (H2): box-guided vs control on the same external images (paired, image bootstrap)

# %%
EXR = []
if all((v, "ALL") in R for v in VARIANTS):
    rng2 = np.random.default_rng(1)
    for ds in EXT_DS:
        e = EXT.index[EXT.dataset == ds].values; cls = sorted(set(EXT.label.values[e]))
        remap = {c: i for i, c in enumerate(cls)}; ye = np.array([remap[v_] for v_ in EXT.label.values[e]]); k = len(cls)
        We = np.stack([np.bincount(rng2.integers(0, len(e), len(e)), minlength=len(e)) for _ in range(B)])
        pr = {v: R[(v, "ALL")]["ext"][e][:, cls].argmax(1) for v in VARIANTS}
        bs = {v: np.array([f1c(conf(ye, pr[v], w, k)) for w in We]) for v in VARIANTS}
        d = bs["box-guided"] - bs["control"]
        f = {v: f1c(conf(ye, pr[v], k=k)) for v in VARIANTS}
        EXR.append(dict(dataset=ds, n=len(e), f1_control=f["control"], f1_box=f["box-guided"], delta=f["box-guided"] - f["control"],
                        ci_lo=ci(d)[0], ci_hi=ci(d)[1], p=p_two(d), ci_control=ci(bs["control"]).tolist(), ci_box=ci(bs["box-guided"]).tolist()))
        TESTS.append((f"external {ds}: box-guided - control", f["box-guided"] - f["control"], *ci(d), p_two(d)))
    EXR = pd.DataFrame(EXR); print(EXR.round(4).to_string(index=False))
    fig, ax = plt.subplots(figsize=(10, 4.2)); x = np.arange(len(EXR))
    for j, v in enumerate(VARIANTS):
        col = "f1_control" if v == "control" else "f1_box"; cc = "ci_control" if v == "control" else "ci_box"
        lo = [c[0] for c in EXR[cc]]; hi = [c[1] for c in EXR[cc]]
        ax.bar(x + (j - 0.5) * 0.4, EXR[col], 0.4, yerr=[EXR[col] - lo, hi - EXR[col]], capsize=4, color=COLORS[v], label=v)
    for j, r in EXR.iterrows(): ax.text(j, max(r.ci_box[1], r.ci_control[1]) + 0.02, f"{r.delta:+.3f}\np={r.p:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{r.dataset}\n(n={r.n})" for r in EXR.itertuples()]); ax.set(ylabel="macro-F1 over shared classes", ylim=(0, 1.1), title="External datasets")
    ax.legend(fontsize=8); save(fig, "box_external")

# %% [markdown]
# ## Part B6. All hypothesis tests (Holm-corrected) and summary

# %%
T = pd.DataFrame(TESTS, columns=["test", "estimate", "ci_lo", "ci_hi", "p"])
if len(T): T["p_holm"] = holm(T.p)
T.to_csv(f"{OUT}/box_tests.csv", index=False); print(T.round(4).to_string(index=False))
lines = [f"{r.test}: {r.estimate:+.3f} (95% CI {r.ci_lo:+.3f} to {r.ci_hi:+.3f}, Holm p = {r.p_holm:.3f})" for r in T.itertuples()]
print("\n".join(lines))
json.dump(dict(accuracy=ACC, pointing_game=LOC, device_did=DID, external=EXR.to_dict("records") if len(EXR) else [], tests=T.to_dict("records"),
               summary=lines, minutes=(time.time() - T0) / 60), open(f"{OUT}/box_summary.json", "w"), indent=1, default=float)

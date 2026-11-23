# %% [markdown]
# # RLD 11: Which backbone? Training and statistical comparison of 7 image classifiers
#
# **Question.** Which network should classify rice-leaf diseases, and is its advantage real or just noise?
#
# **Protocol.** Grouped stratified 5-fold cross-validation (P1, from kernel 10): near-duplicate groups never cross
# train/test. Every model gets the **same recipe**: ImageNet-pretrained weights, 224 px input, AdamW (lr 1e-4,
# weight decay 0.05), one-cycle schedule, 12 epochs, batch 32, mixed precision, label smoothing 0.1, drop-path 0.1,
# GPU augmentation from kernel 10 (random resized crop, flips, rotation, colour jitter). 10% of the training groups
# are held out to pick the best epoch; the test fold is never used for any choice.
#
# | Model | Family | Why included |
# |---|---|---|
# | ConvNeXtV2-T | modern CNN | strong CNN, ImageNet-22k |
# | Swin-T | vision transformer (windows) | strong ViT, ImageNet-22k |
# | ResNet-50 | classic CNN | most-used baseline in the literature |
# | EfficientNetV2-S | efficient CNN | accuracy/compute trade-off |
# | DINOv2 ViT-S/14 | self-supervised ViT | self-supervised features |
# | EfficientNet-B0 | small CNN | common in plant-disease papers |
# | MobileNetV3-L | mobile CNN | edge deployment |
#
# **Statistics.** Every image gets exactly one out-of-fold prediction, so all models are compared on the same
# 9,769 images. 95% CIs and p-values come from a **paired group bootstrap** (resampling whole near-duplicate groups,
# B = 2000) with **Holm correction**. Friedman test over folds is reported as supporting evidence only (5 folds is
# too few for strong fold-level tests). Calibration: expected calibration error (ECE) and Brier score.
#
# Part A trains (GPU) and saves one file per run; Part B only reads those files, so it also works on partial results.

# %%
import os, glob, json, time, random, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from scipy import stats
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score, roc_curve, roc_auc_score, confusion_matrix

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
T0 = time.time()
OUT = "/kaggle/working"; FIG = f"{OUT}/figs"; RUNS = f"{OUT}/runs"
for d in (FIG, RUNS): os.makedirs(d, exist_ok=True)
CLASSES = ["Healthy", "Blast", "Brown Spot", "Leaf Smut", "Rice Tungro", "Sheath Blight"]
SHORT = ["Healthy", "Blast", "BrownSpot", "LeafSmut", "Tungro", "ShBlight"]
EPOCHS, BS, LR, WD, SIZE = 12, 32, 1e-4, 0.05, 224
LOAD = SIZE * 8 // 7                 # images are kept at 256 px; training crops / evaluation resizes to 224
TIME_BUDGET_H = 10.3                 # no new run starts after this (Kaggle limit 12 h)
MODELS = {  # display name: (timm name, extra kwargs)   -- ordered by importance: full 5 folds per model first
    "ConvNeXtV2-T": ("convnextv2_tiny.fcmae_ft_in22k_in1k", {}),
    "Swin-T": ("swin_tiny_patch4_window7_224.ms_in22k_ft_in1k", {}),
    "ResNet-50": ("resnet50.a1_in1k", {}),
    "EfficientNetV2-S": ("tf_efficientnetv2_s.in21k_ft_in1k", {}),
    "DINOv2 ViT-S": ("vit_small_patch14_dinov2.lvd142m", {"img_size": SIZE}),
    "EfficientNet-B0": ("efficientnet_b0.ra_in1k", {}),
    "MobileNetV3-L": ("mobilenetv3_large_100.ra_in1k", {}),
}
COLORS = dict(zip(MODELS, sns.color_palette("tab10", len(MODELS))))

def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{FIG}/{name}.png", dpi=150); fig.savefig(f"{FIG}/{name}.pdf"); plt.show()

def find(pattern):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    assert hits, f"input file not found: {pattern}"
    return hits[0]

def tag(name): return name.replace(" ", "_").replace("/", "")

# %% [markdown]
# ## Part A1. Data: folds and the preprocessed image cache (kernel 10)

# %%
df = pd.read_csv(find("folds.csv"))
CACHE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(find("cache384/*/*.jpg"))))
y_all, groups = df.label.values, df.group_id.values

def load(rel):
    return np.asarray(Image.open(f"{CACHE_ROOT}/{rel}").convert("RGB").resize((LOAD, LOAD), Image.BICUBIC))

t = time.time()
with ThreadPoolExecutor(8) as ex:
    IMGS = np.stack(list(ex.map(load, df.cache_path)))
print(f"{len(df)} images, cache {IMGS.shape} ({IMGS.nbytes / 1e9:.1f} GB) in {time.time() - t:.0f} s")

# %% [markdown]
# ## Part A2. Training (same recipe for every model)

# %%
import torch, torch.nn as nn, torch.nn.functional as F, timm
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU", "| timm", timm.__version__)

def augment(x, out_size, scale=(0.6, 1.0), ratio=(3 / 4, 4 / 3), max_rot=20, jitter=0.2):
    """Kernel 10's augmentation. x: float (B, 3, H, W) in [0, 1] -> (B, 3, out_size, out_size)."""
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

def batches(idx, train, model):
    """Yields normalised (x, y) GPU batches. Training: shuffled, augmented. Evaluation: plain resize to SIZE."""
    cfg = model.pretrained_cfg
    mean = torch.tensor(cfg["mean"], device=dev)[None, :, None, None]; std = torch.tensor(cfg["std"], device=dev)[None, :, None, None]
    idx = np.random.permutation(idx) if train else idx
    stop = len(idx) - BS + 1 if train else len(idx)
    for s in range(0, max(stop, 1), BS):
        b = idx[s:s + BS]
        x = torch.from_numpy(IMGS[b]).to(dev).permute(0, 3, 1, 2).float().div(255)
        x = augment(x, SIZE) if train else F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", antialias=True, align_corners=False)
        yield (x - mean) / std, torch.from_numpy(y_all[b]).to(dev)

@torch.no_grad()
def predict(model, idx):
    model.eval(); out = []
    for x, _ in batches(idx, False, model):
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out.append(model(x).float().softmax(1).cpu())
    return torch.cat(out).numpy()

def train_run(name, fold, split="fold_P1", epochs=EPOCHS, max_imgs=None):
    """Trains one model on one fold; returns (test indices, test probabilities, history, info)."""
    random.seed(fold); np.random.seed(fold); torch.manual_seed(fold)
    arch, kw = MODELS[name]
    tr_all, te = np.where(df[split] != fold)[0], np.where(df[split] == fold)[0]
    a, b = next(GroupShuffleSplit(1, test_size=0.1, random_state=fold).split(tr_all, groups=groups[tr_all]))
    tr, va = tr_all[a], tr_all[b]
    if max_imgs: tr, va, te = tr[:max_imgs], va[:max_imgs // 4], te[:max_imgs // 4]
    model = timm.create_model(arch, pretrained=True, num_classes=6, drop_path_rate=0.1, **kw).to(dev)
    steps = epochs * (len(tr) // BS)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
    scaler, crit = torch.amp.GradScaler(enabled=dev.type == "cuda"), nn.CrossEntropyLoss(label_smoothing=0.1)
    best, hist, ckpt, t0 = -1, [], f"{OUT}/best.pt", time.time()
    for ep in range(epochs):
        model.train(); tl, nb = 0.0, 0
        for x, yb in batches(tr, True, model):
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                loss = crit(model(x), yb)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item(); nb += 1
        pv = predict(model, va)
        vf1 = f1_score(y_all[va], pv.argmax(1), average="macro")
        vloss = float(-np.log(pv[np.arange(len(va)), y_all[va]] + 1e-8).mean())
        hist.append(dict(model=name, fold=fold, epoch=ep + 1, train_loss=tl / max(nb, 1), val_loss=vloss, val_f1=vf1))
        print(f"{name} f{fold} ep{ep + 1:2d} loss {tl / max(nb, 1):.3f} val-loss {vloss:.3f} val-F1 {vf1:.3f} "
              f"[{(time.time() - T0) / 60:.0f} min]", flush=True)
        if vf1 > best: best = vf1; torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    prob = predict(model, te)
    # efficiency: parameters and inference speed (batch 1 latency and batch 64 throughput)
    model.eval(); x1 = torch.randn(1, 3, SIZE, SIZE, device=dev); x64 = torch.randn(64, 3, SIZE, SIZE, device=dev)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        for _ in range(5): model(x1)
        if dev.type == "cuda": torch.cuda.synchronize()
        t1 = time.time(); [model(x1) for _ in range(30)]
        if dev.type == "cuda": torch.cuda.synchronize()
        lat = (time.time() - t1) / 30 * 1000
        t1 = time.time(); [model(x64) for _ in range(5)]
        if dev.type == "cuda": torch.cuda.synchronize()
        thr = 64 * 5 / (time.time() - t1)
    info = dict(model=name, fold=fold, split=split, params_m=sum(p.numel() for p in model.parameters()) / 1e6,
                latency_ms=lat, throughput=thr, minutes=(time.time() - t0) / 60, best_val_f1=best,
                test_macro_f1=f1_score(y_all[te], prob.argmax(1), average="macro"))
    del model, opt; torch.cuda.empty_cache()
    return te, prob, hist, info

# %% [markdown]
# ## Part A3. Smoke test: every model loads, trains and predicts; time one epoch to plan the budget

# %%
SMOKE = {}
for name in MODELS:
    t = time.time()
    te, prob, hist, info = train_run(name, 0, epochs=1, max_imgs=256)
    assert prob.shape == (len(te), 6) and np.allclose(prob.sum(1), 1, atol=1e-3)
    SMOKE[name] = (time.time() - t) / 256           # seconds per training image (rough)
n_tr = int((df.fold_P1 != 0).sum() * 0.9)
proj = {k: v * n_tr * EPOCHS * 5 / 3600 for k, v in SMOKE.items()}
print("SMOKE OK. projected hours for 5 folds:", {k: round(v, 1) for k, v in proj.items()}, "total", round(sum(proj.values()), 1))

# %% [markdown]
# ## Part A4. Full training: 7 models x 5 folds (one model at a time, all its folds)
# Every run writes `runs/<model>_f<k>.npz` (test indices + probabilities), its history and its info, so Part B can run on
# whatever finished. A model with fewer than 5 finished folds is left out of the pooled comparisons.

# %%
for name in MODELS:
    for fold in range(5):
        f = f"{RUNS}/{tag(name)}_f{fold}.npz"
        if os.path.exists(f): continue
        if (time.time() - T0) / 3600 > TIME_BUDGET_H:
            print("time budget reached, skipping", name, fold); continue
        te, prob, hist, info = train_run(name, fold)
        np.savez(f, te=te, prob=prob)
        pd.DataFrame(hist).to_csv(f"{RUNS}/{tag(name)}_f{fold}_hist.csv", index=False)
        json.dump(info, open(f"{RUNS}/{tag(name)}_f{fold}_info.json", "w"), indent=1, default=float)
        print(f"==> {name} fold {fold}: test macro-F1 {info['test_macro_f1']:.4f} ({info['minutes']:.1f} min)", flush=True)
if os.path.exists(f"{OUT}/best.pt"): os.remove(f"{OUT}/best.pt")
print(f"Part A done in {(time.time() - T0) / 60:.0f} min")

# %% [markdown]
# ## Part B1. Collect out-of-fold predictions

# %%
PROB, INFO, HIST = {}, [], []
for name in MODELS:
    files = sorted(glob.glob(f"{RUNS}/{tag(name)}_f[0-4].npz"))
    for f in files:
        INFO.append(json.load(open(f.replace(".npz", "_info.json")))); HIST.append(pd.read_csv(f.replace(".npz", "_hist.csv")))
    if len(files) == 5:
        P = np.zeros((len(df), 6))
        for f in files:
            z = np.load(f); P[z["te"]] = z["prob"]
        miss = P.sum(1) == 0
        if miss.any(): print(f"WARNING {miss.sum()} images without a prediction (uniform used)"); P[miss] = 1 / 6
        PROB[name] = P
INFO, HIST = pd.DataFrame(INFO), pd.concat(HIST, ignore_index=True)
NAMES = list(PROB)
print("models with all 5 folds:", NAMES)
PRED = {m: p.argmax(1) for m, p in PROB.items()}

# %% [markdown]
# ## Part B2. Learning curves
# Mean over the 5 folds (shaded = min-max). The validation set is 10% of the training groups.

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
for name in HIST.model.unique():
    h = HIST[HIST.model == name].groupby("epoch")
    for ax, col in zip(axes, ["train_loss", "val_loss", "val_f1"]):
        m = h[col].mean(); ax.plot(m.index, m.values, label=name, color=COLORS[name])
        ax.fill_between(m.index, h[col].min(), h[col].max(), color=COLORS[name], alpha=0.12)
for ax, t in zip(axes, ["training loss (label-smoothed)", "validation loss", "validation macro-F1"]): ax.set(title=t, xlabel="epoch")
axes[2].legend(fontsize=8); save(fig, "models_learning_curves")
print("Read: curves flatten by epoch 12 -> the recipe is long enough; a rising validation loss would mean overfitting.")

# %% [markdown]
# ## Part B3. Main results table
# Fold-level mean +- SD (how much a single split can vary) and the pooled out-of-fold macro-F1 with a 95% group-bootstrap CI.

# %%
rng = np.random.default_rng(0); B = 2000
ug, ginv = np.unique(groups, return_inverse=True)
W = np.stack([np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[ginv] for _ in range(B)])   # (B, n) image weights

def conf(y, p, w=None): return np.bincount(y * 6 + p, weights=w, minlength=36).reshape(6, 6)
def f1_from_conf(C):
    tp = np.diag(C); return np.mean(2 * tp / np.maximum(C.sum(0) + C.sum(1), 1e-9))
def mcc_from_conf(C):
    t, p, c, s = C.sum(1), C.sum(0), np.trace(C), C.sum()
    return (c * s - t @ p) / np.sqrt(max((s ** 2 - p @ p) * (s ** 2 - t @ t), 1e-9))
def boot(pred, metric=f1_from_conf):
    return np.array([metric(conf(y_all, pred, w)) for w in W])
def ci(v): return np.percentile(v, [2.5, 97.5])
def p_two(d): return min(1.0, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / B))
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); r = 0
    for k, i in enumerate(o): r = max(r, min(1, (len(p) - k) * p[i])); adj[i] = r
    return adj

BOOT = {m: boot(PRED[m]) for m in NAMES}
rows = []
for m in NAMES:
    fi = INFO[INFO.model == m]
    pf = [f1_score(y_all[df.fold_P1 == k], PRED[m][df.fold_P1 == k], average="macro") for k in range(5)]
    C = conf(y_all, PRED[m]); lo, hi = ci(BOOT[m])
    rows.append(dict(model=m, macro_f1=f1_from_conf(C), ci_lo=lo, ci_hi=hi, fold_mean=np.mean(pf), fold_sd=np.std(pf, ddof=1),
                     accuracy=np.trace(C) / C.sum(), mcc=mcc_from_conf(C),
                     macro_auc=roc_auc_score(y_all, PROB[m], multi_class="ovr", average="macro"),
                     params_m=fi.params_m.mean(), latency_ms=fi.latency_ms.mean(), throughput=fi.throughput.mean(),
                     train_min=fi.minutes.sum()))
RES = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
RES.to_csv(f"{OUT}/model_results.csv", index=False)
BEST = RES.model.iat[0]
print(RES.round(4).to_string(index=False))

# %% [markdown]
# ## Part B4. Is the best model really better? Paired group bootstrap vs the best model
# Delta = macro-F1(model) - macro-F1(best) on the same images and the same bootstrap resamples. If the 95% CI contains 0
# (Holm-adjusted p >= 0.05) the model is **statistically tied** with the best.

# %%
cmp = []
for m in NAMES:
    if m == BEST: continue
    d = BOOT[m] - BOOT[BEST]; obs = RES.set_index("model").macro_f1
    cmp.append(dict(model=m, delta=obs[m] - obs[BEST], ci_lo=ci(d)[0], ci_hi=ci(d)[1], p=p_two(d)))
CMP = pd.DataFrame(cmp)
if len(CMP): CMP["p_holm"] = holm(CMP.p); CMP["verdict"] = np.where(CMP.p_holm < 0.05, "worse", "tied")
CMP.to_csv(f"{OUT}/model_vs_best.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
r = RES.iloc[::-1]
axes[0].errorbar(r.macro_f1, range(len(r)), xerr=[r.macro_f1 - r.ci_lo, r.ci_hi - r.macro_f1], fmt="o", capsize=4, color="k")
for i, row in enumerate(r.itertuples()): axes[0].text(row.ci_hi + 0.003, i, f"{row.macro_f1:.3f}", va="center", fontsize=9)
axes[0].set_yticks(range(len(r))); axes[0].set_yticklabels(r.model); axes[0].set(xlabel="pooled out-of-fold macro-F1 (95% CI)", title="Macro-F1 per model")
if len(CMP):
    c = CMP.sort_values("delta")
    for i, row in enumerate(c.itertuples()):
        col = "firebrick" if row.verdict == "worse" else "gray"
        axes[1].errorbar(row.delta, i, xerr=[[row.delta - row.ci_lo], [row.ci_hi - row.delta]], fmt="o", capsize=4, color=col)
        axes[1].text(row.ci_hi + 0.002, i, f"p_holm={row.p_holm:.3f} ({row.verdict})", va="center", fontsize=8)
    axes[1].axvline(0, c="k", lw=1); axes[1].set_yticks(range(len(c))); axes[1].set_yticklabels(c.model)
    axes[1].set(xlabel=f"macro-F1 difference vs {BEST} (95% CI)", title=f"Paired comparison with {BEST}")
save(fig, "models_comparison")
TIED = [BEST] + (CMP[CMP.verdict == "tied"].model.tolist() if len(CMP) else [])
print(CMP.round(4).to_string(index=False)); print("statistically tied with the best:", TIED)

# %% [markdown]
# ## Part B5. All pairs (Holm over every pair)
# Cell = macro-F1(row) - macro-F1(column). Stars: Holm-adjusted p < 0.05 (*), < 0.01 (**), < 0.001 (***).

# %%
order = RES.model.tolist(); pairs = [(a, b) for i, a in enumerate(order) for b in order[i + 1:]]
pp = holm([p_two(BOOT[a] - BOOT[b]) for a, b in pairs]); Dm = pd.DataFrame(0.0, order, order); Am = pd.DataFrame("", order, order)
obs = RES.set_index("model").macro_f1
for (a, b), p in zip(pairs, pp):
    s = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    Dm.loc[a, b], Dm.loc[b, a] = obs[a] - obs[b], obs[b] - obs[a]
    Am.loc[a, b], Am.loc[b, a] = f"{obs[a] - obs[b]:+.3f}{s}", f"{obs[b] - obs[a]:+.3f}{s}"
fig, ax = plt.subplots(figsize=(8.5, 6.5))
sns.heatmap(Dm, annot=Am, fmt="", cmap="RdBu", center=0, ax=ax, annot_kws=dict(size=8), cbar_kws=dict(label="delta macro-F1"))
ax.set_title("Pairwise macro-F1 differences (row - column)"); ax.tick_params(axis="x", rotation=35); save(fig, "models_pairwise")

# %% [markdown]
# ## Part B6. Fold-level view (supporting evidence)
# Lines connect the same fold. Friedman test: do the models rank differently across folds? Kendall's W: agreement of the
# ranking across folds (0 = none, 1 = identical in every fold).

# %%
FOLD = pd.DataFrame({m: [f1_score(y_all[df.fold_P1 == k], PRED[m][df.fold_P1 == k], average="macro") for k in range(5)] for m in order})
if len(order) >= 3:
    chi2, p_fr = stats.friedmanchisquare(*[FOLD[m] for m in order]); kw = chi2 / (5 * (len(order) - 1))
else:
    chi2, p_fr, kw = np.nan, np.nan, np.nan
fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
for k in range(5): axes[0].plot(order, FOLD.loc[k], "o-", alpha=0.7, label=f"fold {k}")
axes[0].set(ylabel="macro-F1", title=f"Per-fold macro-F1 (Friedman p = {p_fr:.3g}, Kendall W = {kw:.2f})")
axes[0].tick_params(axis="x", rotation=30); axes[0].legend(fontsize=8)
ranks = FOLD.rank(axis=1, ascending=False).mean().sort_values()
axes[1].barh(ranks.index[::-1], ranks.values[::-1], color=[COLORS[m] for m in ranks.index[::-1]])
axes[1].set(xlabel="mean rank over folds (1 = best)", title="Average rank"); save(fig, "models_folds")

# %% [markdown]
# ## Part B7. Where do the models fail? Confusion matrices (row-normalised)

# %%
nc = min(4, len(order)); nr = int(np.ceil(len(order) / nc))
fig, axes = plt.subplots(nr, nc, figsize=(4.6 * nc, 4.2 * nr), squeeze=False)
for ax, m in zip(axes.flat, order):
    C = confusion_matrix(y_all, PRED[m], normalize="true")
    sns.heatmap(C, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax, xticklabels=SHORT, yticklabels=SHORT, annot_kws=dict(size=7))
    ax.set(title=m, xlabel="predicted", ylabel="true")
for ax in axes.flat[len(order):]: ax.axis("off")
save(fig, "models_confusion")
C = confusion_matrix(y_all, PRED[BEST]); np.fill_diagonal(C, 0); i, j = np.unravel_index(C.argmax(), C.shape)
print(f"{BEST}: most frequent error = {CLASSES[i]} predicted as {CLASSES[j]} ({C[i, j]} images)")

# %% [markdown]
# ## Part B8. Per-class F1 (with 95% CI for the best model)

# %%
PC = pd.DataFrame({m: f1_score(y_all, PRED[m], average=None) for m in order}, index=CLASSES).T
def class_f1(C): tp = np.diag(C); return 2 * tp / np.maximum(C.sum(0) + C.sum(1), 1e-9)
pcb = np.array([class_f1(conf(y_all, PRED[BEST], w)) for w in W])
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5), gridspec_kw=dict(width_ratios=[1.4, 1]))
sns.heatmap(PC, annot=True, fmt=".2f", cmap="YlGn", vmin=0.3, vmax=1, ax=axes[0]); axes[0].set_title("Per-class F1"); axes[0].tick_params(axis="x", rotation=25)
lo, hi = np.percentile(pcb, [2.5, 97.5], axis=0)
axes[1].bar(SHORT, PC.loc[BEST], yerr=[PC.loc[BEST] - lo, hi - PC.loc[BEST]], capsize=4, color=sns.color_palette("tab10", 6))
axes[1].set(ylim=(0, 1), ylabel="F1 (95% CI)", title=f"{BEST}: per-class F1"); axes[1].tick_params(axis="x", rotation=25)
save(fig, "models_per_class")
print("hardest class for every model:", PC.idxmin(axis=1).to_dict())

# %% [markdown]
# ## Part B9. ROC curves (one-vs-rest) of the best model, and macro-AUC of every model

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
for k, c in enumerate(CLASSES):
    fpr, tpr, _ = roc_curve(y_all == k, PROB[BEST][:, k])
    axes[0].plot(fpr, tpr, label=f"{c} (AUC {roc_auc_score(y_all == k, PROB[BEST][:, k]):.3f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=0.8); axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title=f"ROC, {BEST}")
axes[0].legend(fontsize=8)
axes[1].barh(RES.model[::-1], RES.macro_auc[::-1], color=[COLORS[m] for m in RES.model[::-1]])
for i, v in enumerate(RES.macro_auc[::-1]): axes[1].text(v + 0.001, i, f"{v:.3f}", va="center", fontsize=8)
axes[1].set(xlim=(RES.macro_auc.min() - 0.03, 1), xlabel="macro one-vs-rest AUC", title="Ranking quality")
save(fig, "models_roc")

# %% [markdown]
# ## Part B10. Calibration: are the probabilities trustworthy?
# ECE = average gap between confidence and accuracy over 15 confidence bins (0 = perfect). Brier = mean squared error of the
# probability vector. 95% CI of ECE by group bootstrap (200 resamples).

# %%
def ece(prob, y, w=None, bins=15):
    conf_, pred = prob.max(1), prob.argmax(1); w = np.ones(len(y)) if w is None else w
    e = np.digitize(conf_, np.linspace(0, 1, bins + 1)[1:-1]); tot = 0
    for b in range(bins):
        m = e == b
        if w[m].sum() > 0: tot += w[m].sum() * abs(np.average(pred[m] == y[m], weights=w[m]) - np.average(conf_[m], weights=w[m]))
    return tot / w.sum()
CAL = []
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
for m in order:
    e = ece(PROB[m], y_all); eb = [ece(PROB[m], y_all, w) for w in W[:200]]
    brier = np.mean(((PROB[m] - np.eye(6)[y_all]) ** 2).sum(1))
    CAL.append(dict(model=m, ece=e, ece_lo=np.percentile(eb, 2.5), ece_hi=np.percentile(eb, 97.5), brier=brier))
    cf, pr = PROB[m].max(1), PRED[m]; edges = np.linspace(0, 1, 11); mid, acc = [], []
    for lo_, hi_ in zip(edges[:-1], edges[1:]):
        s = (cf > lo_) & (cf <= hi_)
        if s.sum() > 20: mid.append(cf[s].mean()); acc.append((pr[s] == y_all[s]).mean())
    axes[0].plot(mid, acc, "o-", color=COLORS[m], label=f"{m} (ECE {e:.3f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=0.8); axes[0].set(xlabel="confidence", ylabel="accuracy", title="Reliability diagram"); axes[0].legend(fontsize=7)
CAL = pd.DataFrame(CAL); CAL.to_csv(f"{OUT}/model_calibration.csv", index=False)
axes[1].barh(CAL.model[::-1], CAL.ece[::-1], xerr=[CAL.ece[::-1] - CAL.ece_lo[::-1], CAL.ece_hi[::-1] - CAL.ece[::-1]], capsize=3,
             color=[COLORS[m] for m in CAL.model[::-1]])
axes[1].set(xlabel="ECE (95% CI)", title="Expected calibration error"); save(fig, "models_calibration")
print(CAL.round(4).to_string(index=False))

# %% [markdown]
# ## Part B11. Accuracy vs cost
# A model on the Pareto front is not beaten by any other model on both macro-F1 and speed.

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
for ax, col, lab in [(axes[0], "params_m", "parameters (millions)"), (axes[1], "latency_ms", "GPU latency, batch 1 (ms)")]:
    for r_ in RES.itertuples():
        ax.errorbar(getattr(r_, col), r_.macro_f1, yerr=[[r_.macro_f1 - r_.ci_lo], [r_.ci_hi - r_.macro_f1]], fmt="o", ms=8, capsize=3, color=COLORS[r_.model])
        ax.annotate(r_.model, (getattr(r_, col), r_.macro_f1), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set(xlabel=lab, ylabel="macro-F1 (95% CI)", xscale="log")
pareto = [r_.model for r_ in RES.itertuples() if not ((RES.macro_f1 > r_.macro_f1) & (RES.latency_ms < r_.latency_ms)).any()]
axes[1].set_title(f"Pareto front (F1 vs latency): {', '.join(pareto)}"); axes[0].set_title("Accuracy vs model size")
save(fig, "models_efficiency")

# %% [markdown]
# ## Part B12. Verdict and summary

# %%
cheapest_tied = RES[RES.model.isin(TIED)].sort_values("latency_ms").model.iat[0]
verdict = (f"Best pooled macro-F1: {BEST} ({RES.macro_f1.iat[0]:.3f}, 95% CI {RES.ci_lo.iat[0]:.3f}-{RES.ci_hi.iat[0]:.3f}). "
           f"Statistically tied with it (Holm p >= 0.05): {', '.join(TIED[1:]) or 'none'}. "
           f"All other models are significantly worse. Among the tied models the fastest is {cheapest_tied}.")
print(verdict)
json.dump(dict(results=RES.to_dict("records"), vs_best=CMP.to_dict("records") if len(CMP) else [], tied=TIED, best=BEST,
               friedman=dict(chi2=chi2, p=p_fr, kendall_w=kw), calibration=CAL.to_dict("records"), pareto=pareto, verdict=verdict,
               minutes=(time.time() - T0) / 60), open(f"{OUT}/models_summary.json", "w"), indent=1, default=float)

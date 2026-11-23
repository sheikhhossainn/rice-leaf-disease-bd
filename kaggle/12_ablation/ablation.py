# %% [markdown]
# # RLD 12: Ablation study: which preprocessing and evaluation choices matter?
#
# One model (ConvNeXtV2-T, the best backbone in kernel 11) is trained 5 times (5 grouped folds) under each condition.
# Exactly one thing changes from the baseline:
#
# | Condition | What changes | Question |
# |---|---|---|
# | baseline | grouped split P1, augmentation, 224 px | reference |
# | random split (P0) | stratified random 5-fold instead of grouped | how much does leakage inflate the score? |
# | no augmentation | plain resize, no crop / flip / rotation / jitter | is augmentation needed? |
# | 128 px | input 128 px | does lower resolution lose small lesions? |
# | 320 px | input 320 px | does higher resolution help? |
#
# **Statistics.** All conditions predict every one of the 9,769 images once, so they are compared **image by image**.
# 95% CIs and p-values: **paired group bootstrap** (B = 2000, resampling near-duplicate groups), Holm-corrected over the
# four comparisons with the baseline. For the random split we also run a **placebo-controlled leakage test**
# (difference-in-differences, section B5).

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
ARCH = "convnextv2_tiny.fcmae_ft_in22k_in1k"
EPOCHS, BS, LR, WD = 12, 32, 1e-4, 0.05
TIME_BUDGET_H = 10.3
CONDITIONS = {  # name: (split column, augmentation on?, input size)   -- ordered by importance
    "baseline": ("fold_P1", True, 224),
    "random split (P0)": ("fold_P0", True, 224),
    "no augmentation": ("fold_P1", False, 224),
    "320 px": ("fold_P1", True, 320),
    "128 px": ("fold_P1", True, 128),
}
COLORS = dict(zip(CONDITIONS, ["black", "firebrick", "darkorange", "seagreen", "steelblue"]))

def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{FIG}/{name}.png", dpi=150); fig.savefig(f"{FIG}/{name}.pdf"); plt.show()

def find(pattern):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    assert hits, f"input file not found: {pattern}"
    return hits[0]

def tag(name): return "".join(ch if ch.isalnum() else "_" for ch in name)

# %% [markdown]
# ## Part A1. Data (kernel 10 cache) and the training code (same as kernel 11)

# %%
import torch, torch.nn as nn, torch.nn.functional as F, timm
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
df = pd.read_csv(find("folds.csv"))
CACHE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(find("cache384/*/*.jpg"))))
y_all, groups = df.label.values, df.group_id.values
IMGS, IMGS_SIZE = None, None

def load_cache(size):
    """Keeps all images in RAM at size * 8/7 px (training crops / evaluation resizes to `size`)."""
    global IMGS, IMGS_SIZE
    if IMGS_SIZE == size: return
    load = size * 8 // 7
    with ThreadPoolExecutor(8) as ex:
        IMGS = np.stack(list(ex.map(lambda r: np.asarray(Image.open(f"{CACHE_ROOT}/{r}").convert("RGB").resize((load, load), Image.BICUBIC)), df.cache_path)))
    IMGS_SIZE = size; print(f"cache at {load} px: {IMGS.nbytes / 1e9:.1f} GB")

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

def batches(idx, train, model, size, aug):
    cfg = model.pretrained_cfg
    mean = torch.tensor(cfg["mean"], device=dev)[None, :, None, None]; std = torch.tensor(cfg["std"], device=dev)[None, :, None, None]
    idx = np.random.permutation(idx) if train else idx
    stop = len(idx) - BS + 1 if train else len(idx)
    for s in range(0, max(stop, 1), BS):
        b = idx[s:s + BS]
        x = torch.from_numpy(IMGS[b]).to(dev).permute(0, 3, 1, 2).float().div(255)
        x = augment(x, size) if (train and aug) else F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
        yield (x - mean) / std, torch.from_numpy(y_all[b]).to(dev)

@torch.no_grad()
def predict(model, idx, size):
    model.eval(); out = []
    for x, _ in batches(idx, False, model, size, False):
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out.append(model(x).float().softmax(1).cpu())
    return torch.cat(out).numpy()

def train_run(cond, fold, epochs=EPOCHS, max_imgs=None):
    split, aug, size = CONDITIONS[cond]
    load_cache(size); random.seed(fold); np.random.seed(fold); torch.manual_seed(fold)
    tr_all, te = np.where(df[split] != fold)[0], np.where(df[split] == fold)[0]
    if split == "fold_P0":     # random split: the validation images are random too (consistent with the protocol)
        perm = np.random.default_rng(fold).permutation(len(tr_all)); a, b = perm[len(tr_all) // 10:], perm[:len(tr_all) // 10]
    else:
        a, b = next(GroupShuffleSplit(1, test_size=0.1, random_state=fold).split(tr_all, groups=groups[tr_all]))
    tr, va = tr_all[a], tr_all[b]
    if max_imgs: tr, va, te = tr[:max_imgs], va[:max_imgs // 4], te[:max_imgs // 4]
    model = timm.create_model(ARCH, pretrained=True, num_classes=6, drop_path_rate=0.1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=epochs * (len(tr) // BS), pct_start=0.1)
    scaler, crit = torch.amp.GradScaler(enabled=dev.type == "cuda"), nn.CrossEntropyLoss(label_smoothing=0.1)
    best, hist, ckpt, t0 = -1, [], f"{OUT}/best.pt", time.time()
    for ep in range(epochs):
        model.train(); tl, nb = 0.0, 0
        for x, yb in batches(tr, True, model, size, aug):
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                loss = crit(model(x), yb)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item(); nb += 1
        pv = predict(model, va, size)
        vf1 = f1_score(y_all[va], pv.argmax(1), average="macro")
        vloss = float(-np.log(pv[np.arange(len(va)), y_all[va]] + 1e-8).mean())
        hist.append(dict(condition=cond, fold=fold, epoch=ep + 1, train_loss=tl / max(nb, 1), val_loss=vloss, val_f1=vf1))
        print(f"{cond} f{fold} ep{ep + 1:2d} loss {tl / max(nb, 1):.3f} val-loss {vloss:.3f} val-F1 {vf1:.3f} [{(time.time() - T0) / 60:.0f} min]", flush=True)
        if vf1 > best: best = vf1; torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    prob = predict(model, te, size)
    info = dict(condition=cond, fold=fold, minutes=(time.time() - t0) / 60, best_val_f1=best,
                test_macro_f1=f1_score(y_all[te], prob.argmax(1), average="macro"))
    del model, opt; torch.cuda.empty_cache()
    return te, prob, hist, info

# %% [markdown]
# ## Part A2. Smoke test (every condition runs end to end on 256 images)

# %%
for cond in CONDITIONS:
    te, prob, _, _ = train_run(cond, 0, epochs=1, max_imgs=256)
    assert prob.shape == (len(te), 6)
print("SMOKE OK")

# %% [markdown]
# ## Part A3. Full training: 5 conditions x 5 folds

# %%
for cond in CONDITIONS:
    for fold in range(5):
        f = f"{RUNS}/{tag(cond)}_f{fold}.npz"
        if os.path.exists(f): continue
        if (time.time() - T0) / 3600 > TIME_BUDGET_H:
            print("time budget reached, skipping", cond, fold); continue
        te, prob, hist, info = train_run(cond, fold)
        np.savez(f, te=te, prob=prob)
        pd.DataFrame(hist).to_csv(f"{RUNS}/{tag(cond)}_f{fold}_hist.csv", index=False)
        json.dump(info, open(f"{RUNS}/{tag(cond)}_f{fold}_info.json", "w"), indent=1, default=float)
        print(f"==> {cond} fold {fold}: test macro-F1 {info['test_macro_f1']:.4f} ({info['minutes']:.1f} min)", flush=True)
if os.path.exists(f"{OUT}/best.pt"): os.remove(f"{OUT}/best.pt")
print(f"Part A done in {(time.time() - T0) / 60:.0f} min")

# %% [markdown]
# ## Part B1. Collect out-of-fold predictions and bootstrap helpers

# %%
PROB, HIST, INFO = {}, [], []
for cond in CONDITIONS:
    files = sorted(glob.glob(f"{RUNS}/{tag(cond)}_f[0-4].npz"))
    for f in files:
        HIST.append(pd.read_csv(f.replace(".npz", "_hist.csv"))); INFO.append(json.load(open(f.replace(".npz", "_info.json"))))
    if len(files) == 5:
        P = np.zeros((len(df), 6))
        for f in files:
            z = np.load(f); P[z["te"]] = z["prob"]
        miss = P.sum(1) == 0
        if miss.any(): print(f"WARNING {miss.sum()} images without a prediction (uniform used)"); P[miss] = 1 / 6
        PROB[cond] = P
HIST, INFO = pd.concat(HIST, ignore_index=True), pd.DataFrame(INFO)
NAMES = list(PROB); PRED = {c: p.argmax(1) for c, p in PROB.items()}
print("conditions with all 5 folds:", NAMES)
assert "baseline" in PROB, "the baseline did not finish"

rng = np.random.default_rng(0); B = 2000
ug, ginv = np.unique(groups, return_inverse=True)
W = np.stack([np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[ginv] for _ in range(B)])
def conf(y, p, w=None): return np.bincount(y * 6 + p, weights=w, minlength=36).reshape(6, 6)
def f1c(C): tp = np.diag(C); return np.mean(2 * tp / np.maximum(C.sum(0) + C.sum(1), 1e-9))
def class_f1(C): tp = np.diag(C); return 2 * tp / np.maximum(C.sum(0) + C.sum(1), 1e-9)
def boot(pred): return np.array([f1c(conf(y_all, pred, w)) for w in W])
def ci(v): return np.percentile(v, [2.5, 97.5])
def p_two(d): return min(1.0, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / B))
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); r = 0
    for k, i in enumerate(o): r = max(r, min(1, (len(p) - k) * p[i])); adj[i] = r
    return adj
BOOT = {c: boot(PRED[c]) for c in NAMES}

# %% [markdown]
# ## Part B2. Effect of each change (paired with the baseline)

# %%
F1 = {c: f1c(conf(y_all, PRED[c])) for c in NAMES}
rows = []
for c in NAMES:
    d = BOOT[c] - BOOT["baseline"]
    rows.append(dict(condition=c, macro_f1=F1[c], ci_lo=ci(BOOT[c])[0], ci_hi=ci(BOOT[c])[1], delta=F1[c] - F1["baseline"],
                     d_lo=ci(d)[0], d_hi=ci(d)[1], p=p_two(d) if c != "baseline" else np.nan,
                     accuracy=(PRED[c] == y_all).mean()))
ABL = pd.DataFrame(rows)
m = ABL.condition != "baseline"; ABL.loc[m, "p_holm"] = holm(ABL.loc[m, "p"])
ABL.to_csv(f"{OUT}/ablation_results.csv", index=False)
print(ABL.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
axes[0].bar(ABL.condition, ABL.macro_f1, yerr=[ABL.macro_f1 - ABL.ci_lo, ABL.ci_hi - ABL.macro_f1], capsize=5, color=[COLORS[c] for c in ABL.condition])
for i, v in enumerate(ABL.macro_f1): axes[0].text(i, ABL.ci_hi.iat[i] + 0.005, f"{v:.3f}", ha="center", fontsize=9)
axes[0].set(ylabel="macro-F1 (95% CI)", title="Macro-F1 under each condition", ylim=(max(0, ABL.ci_lo.min() - 0.08), min(1, ABL.ci_hi.max() + 0.05)))
axes[0].tick_params(axis="x", rotation=20)
r = ABL[m].reset_index(drop=True)
for i, row in r.iterrows():
    axes[1].errorbar(row.delta, i, xerr=[[row.delta - row.d_lo], [row.d_hi - row.delta]], fmt="o", capsize=5, color=COLORS[row.condition])
    axes[1].text(row.d_hi + 0.003, i, f"{row.delta:+.3f}, p_holm={row.p_holm:.3f}", va="center", fontsize=8)
axes[1].axvline(0, c="k"); axes[1].set_yticks(range(len(r))); axes[1].set_yticklabels(r.condition)
axes[1].set(xlabel="macro-F1 minus baseline (95% paired CI)", title="Effect of each change")
save(fig, "ablation_effects")

# %% [markdown]
# ## Part B3. Which classes are affected? (per-class F1 change vs baseline)

# %%
PCD = pd.DataFrame({c: class_f1(conf(y_all, PRED[c])) - class_f1(conf(y_all, PRED["baseline"])) for c in NAMES if c != "baseline"}, index=SHORT).T
fig, ax = plt.subplots(figsize=(9, 3.6))
sns.heatmap(PCD, annot=True, fmt="+.3f", cmap="RdBu", center=0, ax=ax); ax.set_title("Per-class F1 change vs baseline")
save(fig, "ablation_per_class")

# %% [markdown]
# ## Part B4. Learning curves: why does a change help or hurt?
# Without augmentation, training loss keeps falling while validation loss rises (overfitting). Resolution changes how
# fast the model learns.

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
for c in HIST.condition.unique():
    h = HIST[HIST.condition == c].groupby("epoch")
    for ax, col in zip(axes, ["train_loss", "val_loss", "val_f1"]):
        mu = h[col].mean(); ax.plot(mu.index, mu.values, label=c, color=COLORS[c])
        ax.fill_between(mu.index, h[col].min(), h[col].max(), color=COLORS[c], alpha=0.12)
for ax, t in zip(axes, ["training loss", "validation loss", "validation macro-F1"]): ax.set(title=t, xlabel="epoch")
axes[2].legend(fontsize=8)
axes[2].text(0.02, 0.02, "P0 validation is a random split too (leaky)", transform=axes[2].transAxes, fontsize=8)
save(fig, "ablation_learning_curves")
if "no augmentation" in NAMES:
    gap = lambda c: (HIST[(HIST.condition == c) & (HIST.epoch == HIST.epoch.max())].val_loss - HIST[(HIST.condition == c) & (HIST.epoch == HIST.epoch.max())].train_loss).mean()
    print(f"final val-train loss gap: baseline {gap('baseline'):.3f}, no augmentation {gap('no augmentation'):.3f}")

# %% [markdown]
# ## Part B5. Leakage test with a placebo (random split vs grouped split)
# Images that belong to a multi-image group (bursts) could be easier by nature. Under the grouped split (P1) no copy of a
# test image is ever in training, so the accuracy gap "multi-image group minus singleton" under P1 measures easiness
# only (**placebo**). Under the random split (P0) the gap = easiness + leakage. The **difference of the two gaps**
# (difference-in-differences) is the leakage effect. Both are measured on the same 9,769 images, so the test is paired.

# %%
if "random split (P0)" in PROB:
    multi = pd.Series(groups).map(pd.Series(groups).value_counts()).values > 1
    c0, c1 = (PRED["random split (P0)"] == y_all).astype(float), (PRED["baseline"] == y_all).astype(float)
    def gap_w(c, w): return np.average(c[multi], weights=w[multi]) - np.average(c[~multi], weights=w[~multi])
    g0 = np.array([gap_w(c0, w) for w in W]); g1 = np.array([gap_w(c1, w) for w in W]); one = np.ones(len(df))
    LEAK = {k: dict(value=v, ci_lo=ci(b)[0], ci_hi=ci(b)[1], p=p_two(b)) for k, v, b in
            [("gap under P0 (easiness + leakage)", gap_w(c0, one), g0), ("gap under P1 (placebo: easiness)", gap_w(c1, one), g1),
             ("difference = leakage effect", gap_w(c0, one) - gap_w(c1, one), g0 - g1)]}
    acc_tab = pd.DataFrame({"P0": [c0[multi].mean(), c0[~multi].mean()], "P1": [c1[multi].mean(), c1[~multi].mean()]},
                           index=[f"multi-image group (n={multi.sum()})", f"singleton (n={(~multi).sum()})"])
    print(acc_tab.round(3)); print(pd.DataFrame(LEAK).T.round(4))

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    acc_tab.T.plot.bar(ax=axes[0], color=["slategray", "lightgray"], rot=0)
    axes[0].set(ylabel="accuracy", title="Accuracy by split and image type", ylim=(0, 1.05)); axes[0].legend(fontsize=8)
    for i, (k, v) in enumerate(LEAK.items()):
        axes[1].bar(i, v["value"], yerr=[[v["value"] - v["ci_lo"]], [v["ci_hi"] - v["value"]]], capsize=6,
                    color=["firebrick", "gray", "navy"][i])
        axes[1].text(i, v["ci_hi"] + 0.005, f"{v['value']:+.3f}\np={v['p']:.3f}", ha="center", fontsize=9)
    axes[1].axhline(0, c="k", lw=0.8); axes[1].set_xticks(range(3))
    axes[1].set_xticklabels(["P0 gap\n(easiness + leak)", "P1 gap\n(placebo)", "difference\n(leakage)"])
    axes[1].set(ylabel="accuracy gap: multi-group - singleton (95% CI)", title="Placebo-controlled leakage test")
    axes[1].set_ylim(min(0, min(v["ci_lo"] for v in LEAK.values())) - 0.02, max(v["ci_hi"] for v in LEAK.values()) + 0.06)
    save(fig, "ablation_leakage_placebo")
else:
    LEAK = {}

# %% [markdown]
# ## Part B6. Resolution: macro-F1 against input size

# %%
res_c = [(s, c) for c, (sp, au, s) in CONDITIONS.items() if c in NAMES and sp == "fold_P1" and au]
if len(res_c) >= 2:
    res_c.sort()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    xs = [s for s, _ in res_c]; ys = [F1[c] for _, c in res_c]
    lo = [ci(BOOT[c])[0] for _, c in res_c]; hi = [ci(BOOT[c])[1] for _, c in res_c]
    axes[0].errorbar(xs, ys, yerr=[np.subtract(ys, lo), np.subtract(hi, ys)], fmt="o-", capsize=5, color="k")
    axes[0].set(xlabel="input size (px)", ylabel="macro-F1 (95% CI)", title="Resolution vs macro-F1", xticks=xs)
    for k, cl in enumerate(SHORT):
        axes[1].plot(xs, [class_f1(conf(y_all, PRED[c]))[k] for _, c in res_c], "o-", label=cl)
    axes[1].set(xlabel="input size (px)", ylabel="F1", title="Per-class F1 vs resolution", xticks=xs); axes[1].legend(fontsize=8)
    save(fig, "ablation_resolution")

# %% [markdown]
# ## Part B7. Summary

# %%
lines = []
for r_ in ABL[m].itertuples():
    sig = "significant" if r_.p_holm < 0.05 else "not significant"
    lines.append(f"{r_.condition}: {r_.delta:+.3f} macro-F1 vs baseline (95% CI {r_.d_lo:+.3f} to {r_.d_hi:+.3f}, Holm p = {r_.p_holm:.3f}, {sig})")
print("\n".join(lines))
json.dump(dict(results=ABL.to_dict("records"), leakage=LEAK, summary=lines, minutes=(time.time() - T0) / 60),
          open(f"{OUT}/ablation_summary.json", "w"), indent=1, default=float)

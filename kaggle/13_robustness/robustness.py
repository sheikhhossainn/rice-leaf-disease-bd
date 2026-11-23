# %% [markdown]
# # RLD 13: Are the conclusions robust? Label noise and training seeds
#
# Kernel 11 found ConvNeXtV2-T and Swin-T tied at the top and all other backbones significantly worse. Two things
# could still break that conclusion:
#
# | Threat | Test | Question |
# |---|---|---|
# | **Label noise** | 139 near-identical image pairs sit in *different* class folders (kernel 01). (a) Re-score every kernel-11 model without those images. (b) Retrain ConvNeXtV2-T with them removed from training. | Do noisy labels change the score or the ranking? |
# | **Training randomness** | Kernel 11 trained each model once per fold (seed = fold, fully deterministic). Here ConvNeXtV2-T, Swin-T and ResNet-50 get **two more seeds** (same folds, same validation split; only initialisation of the head, batch order, augmentation and drop-path change). | Is the ranking larger than seed-to-seed noise? |
#
# **Statistics.** Same as kernel 11: every image has one out-of-fold prediction per run, so runs are compared image by
# image with a **paired group bootstrap** (B = 2000, resampling near-duplicate groups) and **Holm** correction inside
# each family of tests. A three-way ANOVA (model x fold x seed) on run-level macro-F1 splits the variance into its sources.

# %%
import os, glob, json, time, random, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from scipy import stats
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
LOAD = SIZE * 8 // 7
TIME_BUDGET_H = 10.3
MODELS = {  # same timm names as kernel 11
    "ConvNeXtV2-T": "convnextv2_tiny.fcmae_ft_in22k_in1k",
    "Swin-T": "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",
    "ResNet-50": "resnet50.a1_in1k",
}
ALL11 = ["ConvNeXtV2-T", "Swin-T", "DINOv2 ViT-S", "ResNet-50", "EfficientNetV2-S", "EfficientNet-B0", "MobileNetV3-L"]
SEEDS = [0, 1, 2]                      # seed 0 = the kernel-11 run (loaded, not retrained)
COLORS = dict(zip(ALL11, sns.color_palette("tab10", len(ALL11))))

def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{FIG}/{name}.png", dpi=150); fig.savefig(f"{FIG}/{name}.pdf"); plt.show()

def find(pattern):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    assert hits, f"input file not found: {pattern}"
    return hits[0]

def tag(name): return name.replace(" ", "_").replace("/", "")

# %% [markdown]
# ## Part A1. Data, and the images involved in cross-class near-duplicate pairs

# %%
def find_folds():
    """Kernel 10's folds.csv (kernel 01's has paths into its own cache448 folder)."""
    for f in glob.glob("/kaggle/input/**/folds.csv", recursive=True):
        d = pd.read_csv(f)
        if d.cache_path.str.startswith("cache384").all(): return d
    raise FileNotFoundError("kernel 10 folds.csv not found")
df = find_folds()
CACHE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(find("cache384/*/*.jpg"))))
y_all, groups = df.label.values, df.group_id.values
key = dict(zip(zip(df.cls, df.stem), range(len(df))))

xc = pd.read_csv(find("cross_class_near_duplicates.csv"))
def idx_of(path, cls):
    return key[(cls, os.path.splitext(os.path.basename(path))[0].lower().replace(" ", "_"))]   # same stem rule as kernel 10
xc["ia"] = [idx_of(p, c) for p, c in zip(xc.a_path, xc.a_cls)]
xc["ib"] = [idx_of(p, c) for p, c in zip(xc.b_path, xc.b_cls)]
assert (y_all[xc.ia] != y_all[xc.ib]).all(), "pair mapping is wrong: partners should have different labels"
FLAG = np.zeros(len(df), bool); FLAG[xc.ia] = True; FLAG[xc.ib] = True
PARTNER = {}                                      # image -> set of labels of its cross-class partners
for a, b in zip(xc.ia, xc.ib):
    PARTNER.setdefault(a, set()).add(y_all[b]); PARTNER.setdefault(b, set()).add(y_all[a])
print(f"{len(xc)} cross-class pairs involve {FLAG.sum()} images ({FLAG.mean():.1%} of the data)")
print(pd.crosstab(pd.Series(xc.a_cls, name="class A"), pd.Series(xc.b_cls, name="class B")))

fig, ax = plt.subplots(figsize=(7, 3.5))
pd.Series(np.array(SHORT)[y_all[FLAG]]).value_counts().reindex(SHORT, fill_value=0).plot.bar(ax=ax, color="slategray", rot=0)
ax.set(ylabel="images", title=f"Images in a cross-class near-duplicate pair (n = {FLAG.sum()}), by folder label")
save(fig, "robust_flagged_by_class")

# kernel-11 out-of-fold predictions (seed 0 of every model): load now, so a missing input fails before hours of training
def assemble(files):
    if len(files) != 5: return None
    P = np.zeros((len(df), 6))
    for f in files:
        z = np.load(f); P[z["te"]] = z["prob"]
    miss = P.sum(1) == 0
    if miss.any(): print(f"WARNING {miss.sum()} images without a prediction (uniform used)"); P[miss] = 1 / 6
    return P
K11 = os.path.dirname(find("runs/ConvNeXtV2-T_f0.npz"))
PROB11 = {m: assemble(sorted(glob.glob(f"{K11}/{tag(m)}_f[0-4].npz"))) for m in ALL11}
assert all(p is not None for p in PROB11.values()), f"kernel-11 runs incomplete: {[m for m, p in PROB11.items() if p is None]}"
print("kernel-11 predictions loaded for", list(PROB11))

# %% [markdown]
# ## Part A2. Training code (identical to kernel 11, plus a seed and an optional list of excluded training images)

# %%
import torch, torch.nn as nn, torch.nn.functional as F, timm
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU", "| timm", timm.__version__)
with ThreadPoolExecutor(8) as ex:
    IMGS = np.stack(list(ex.map(lambda r: np.asarray(Image.open(f"{CACHE_ROOT}/{r}").convert("RGB").resize((LOAD, LOAD), Image.BICUBIC)), df.cache_path)))
print("cache", IMGS.shape)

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

def batches(idx, train, model):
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

def train_run(name, fold, seed=0, exclude=None, epochs=EPOCHS, max_imgs=None):
    """Kernel 11's run. seed 0 reproduces kernel 11 exactly; the validation split never depends on the seed."""
    s = fold + 1000 * seed
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    tr_all, te = np.where(df.fold_P1 != fold)[0], np.where(df.fold_P1 == fold)[0]
    a, b = next(GroupShuffleSplit(1, test_size=0.1, random_state=fold).split(tr_all, groups=groups[tr_all]))
    tr, va = tr_all[a], tr_all[b]
    if exclude is not None: tr, va = tr[~exclude[tr]], va[~exclude[va]]
    if max_imgs: tr, va, te = tr[:max_imgs], va[:max_imgs // 4], te[:max_imgs // 4]
    model = timm.create_model(MODELS[name], pretrained=True, num_classes=6, drop_path_rate=0.1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=epochs * (len(tr) // BS), pct_start=0.1)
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
        hist.append(dict(model=name, fold=fold, seed=seed, epoch=ep + 1, train_loss=tl / max(nb, 1), val_f1=vf1))
        print(f"{name} s{seed} f{fold} ep{ep + 1:2d} loss {tl / max(nb, 1):.3f} val-F1 {vf1:.3f} [{(time.time() - T0) / 60:.0f} min]", flush=True)
        if vf1 > best: best = vf1; torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    prob = predict(model, te)
    info = dict(model=name, fold=fold, seed=seed, clean=exclude is not None, n_train=len(tr), minutes=(time.time() - t0) / 60,
                best_val_f1=best, test_macro_f1=f1_score(y_all[te], prob.argmax(1), average="macro"))
    del model, opt; torch.cuda.empty_cache()
    return te, prob, hist, info

# %% [markdown]
# ## Part A3. Smoke test (each model, and the clean-training variant, on 256 images)

# %%
for name in MODELS:
    te, prob, _, _ = train_run(name, 0, seed=1, epochs=1, max_imgs=256)
    assert prob.shape == (len(te), 6)
_, _, _, _ = train_run("ConvNeXtV2-T", 0, seed=0, exclude=FLAG, epochs=1, max_imgs=256)
print("SMOKE OK")

# %% [markdown]
# ## Part A4. Full training (ordered by importance, so the time budget cuts the least important runs)
# 1. ConvNeXtV2-T seeds 1, 2 &nbsp; 2. Swin-T seeds 1, 2 &nbsp; 3. ConvNeXtV2-T trained without the flagged images &nbsp; 4. ResNet-50 seeds 1, 2

# %%
JOBS = [("ConvNeXtV2-T", 1, False), ("ConvNeXtV2-T", 2, False), ("Swin-T", 1, False), ("Swin-T", 2, False),
        ("ConvNeXtV2-T", 0, True), ("ResNet-50", 1, False), ("ResNet-50", 2, False)]
def run_file(name, seed, clean, fold): return f"{RUNS}/{tag(name)}_s{seed}{'_clean' if clean else ''}_f{fold}.npz"
for name, seed, clean in JOBS:
    for fold in range(5):
        f = run_file(name, seed, clean, fold)
        if os.path.exists(f): continue
        if (time.time() - T0) / 3600 > TIME_BUDGET_H:
            print("time budget reached, skipping", name, seed, clean, fold); continue
        te, prob, hist, info = train_run(name, fold, seed=seed, exclude=FLAG if clean else None)
        np.savez(f, te=te, prob=prob)
        pd.DataFrame(hist).to_csv(f.replace(".npz", "_hist.csv"), index=False)
        json.dump(info, open(f.replace(".npz", "_info.json"), "w"), indent=1, default=float)
        print(f"==> {name} seed {seed}{' clean' if clean else ''} fold {fold}: test macro-F1 {info['test_macro_f1']:.4f} ({info['minutes']:.1f} min)", flush=True)
if os.path.exists(f"{OUT}/best.pt"): os.remove(f"{OUT}/best.pt")
print(f"Part A done in {(time.time() - T0) / 60:.0f} min")

# %% [markdown]
# ## Part B1. Collect out-of-fold predictions (seed 0 = kernel 11) and bootstrap helpers

# %%
SEEDP = {}                                         # (model, seed) -> probabilities
for m in MODELS:
    if m in PROB11: SEEDP[(m, 0)] = PROB11[m]
    for s in SEEDS[1:]:
        p = assemble(sorted(glob.glob(f"{RUNS}/{tag(m)}_s{s}_f[0-4].npz")))
        if p is not None: SEEDP[(m, s)] = p
CLEANP = assemble(sorted(glob.glob(f"{RUNS}/ConvNeXtV2-T_s0_clean_f[0-4].npz")))
print("kernel-11 models:", list(PROB11)); print("seed runs:", list(SEEDP)); print("clean run complete:", CLEANP is not None)

rng = np.random.default_rng(0); B = 2000
ug, ginv = np.unique(groups, return_inverse=True)
W = np.stack([np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[ginv] for _ in range(B)])
def conf(y, p, w=None): return np.bincount(y * 6 + p, weights=w, minlength=36).reshape(6, 6)
def f1c(C): tp = np.diag(C); return np.mean(2 * tp / np.maximum(C.sum(0) + C.sum(1), 1e-9))
def class_f1(C): tp = np.diag(C); return 2 * tp / np.maximum(C.sum(0) + C.sum(1), 1e-9)
def f1(pred, mask=None): return f1c(conf(y_all[mask] if mask is not None else y_all, pred[mask] if mask is not None else pred))
def boot(pred, mask=None):
    m = np.ones(len(df), bool) if mask is None else mask
    return np.array([f1c(conf(y_all[m], pred[m], w[m])) for w in W])
def ci(v): return np.percentile(v, [2.5, 97.5])
def p_two(d): return min(1.0, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / B))
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); r = 0
    for k, i in enumerate(o): r = max(r, min(1, (len(p) - k) * p[i])); adj[i] = r
    return adj
CLEAN = ~FLAG

# %% [markdown]
# ## Part B2. Label noise (a): re-score every kernel-11 model without the flagged images
# If the flagged images are mislabelled, removing them from the **test** side should raise every model's score by a similar
# amount and leave the ranking unchanged. For the flagged images we also ask: does the model agree with the folder label,
# with the partner's label (= the label of a near-identical image in another folder), or with neither?

# %%
rows, BOOT_ALL, BOOT_CLEAN = [], {}, {}
for m, P in PROB11.items():
    pr = P.argmax(1)
    BOOT_ALL[m], BOOT_CLEAN[m] = boot(pr), boot(pr, CLEAN)
    d = BOOT_CLEAN[m] - BOOT_ALL[m]
    fl = np.where(FLAG)[0]
    own = (pr[fl] == y_all[fl]).mean(); partner = np.mean([pr[i] in PARTNER[i] for i in fl])
    rows.append(dict(model=m, f1_all=f1(pr), f1_clean=f1(pr, CLEAN), change=f1(pr, CLEAN) - f1(pr), ch_lo=ci(d)[0], ch_hi=ci(d)[1],
                     p=p_two(d), flagged_acc_folder=own, flagged_acc_partner=partner, flagged_other=1 - own - partner,
                     acc_unflagged=(pr[CLEAN] == y_all[CLEAN]).mean()))
LN = pd.DataFrame(rows); LN["p_holm"] = holm(LN.p)
LN["rank_all"] = LN.f1_all.rank(ascending=False).astype(int); LN["rank_clean"] = LN.f1_clean.rank(ascending=False).astype(int)
tau = stats.kendalltau(LN.rank_all, LN.rank_clean)
LN.to_csv(f"{OUT}/label_noise_rescore.csv", index=False)
print(LN.round(4).to_string(index=False)); print(f"ranking agreement all vs clean: Kendall tau = {tau.statistic:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
x = np.arange(len(LN))
axes[0].bar(x - 0.2, LN.f1_all, 0.4, label="all 9,769 images", color="lightgray")
axes[0].bar(x + 0.2, LN.f1_clean, 0.4, label=f"without the {FLAG.sum()} flagged images", color="steelblue")
axes[0].set_xticks(x); axes[0].set_xticklabels(LN.model, rotation=25, ha="right")
axes[0].set(ylabel="macro-F1", ylim=(LN.f1_all.min() - 0.05, LN.f1_clean.max() + 0.03), title=f"Re-scoring without flagged images (ranking Kendall tau = {tau.statistic:.2f})")
axes[0].legend(fontsize=8)
bot = np.zeros(len(LN))
for col, lab, c in [("flagged_acc_folder", "agrees with folder label", "seagreen"), ("flagged_acc_partner", "agrees with near-duplicate's label", "firebrick"), ("flagged_other", "neither", "lightgray")]:
    axes[1].bar(x, LN[col], bottom=bot, label=lab, color=c); bot += LN[col].values
axes[1].set_xticks(x); axes[1].set_xticklabels(LN.model, rotation=25, ha="right")
axes[1].set(ylabel="share of flagged images", title="What models predict for the flagged images"); axes[1].legend(fontsize=8, loc="lower right")
save(fig, "robust_label_noise_rescore")

# %% [markdown]
# **Reading.** Chance agreement with the partner label would be about 1/6 per partner. A large "near-duplicate's label"
# share means the two folders really contain the same picture under two diseases, so at most one folder can be right:
# these images are evidence of label noise, not of model error.

# %% [markdown]
# ## Part B3. Label noise (b): does training on the flagged images hurt? (ConvNeXtV2-T retrained without them)
# Both runs use seed 0 and identical folds; only the ~1-2% flagged images are dropped from training. Both are scored on the
# **unflagged** images only, so the test set is identical and clean. The bootstrap CI covers image sampling but not
# training randomness, so the difference is also compared with the **seed spread** of ConvNeXtV2-T (seeds 0, 1, 2 on the
# same clean images): an effect is only claimed if the clean run lies outside that range *and* the CI excludes 0.

# %%
if CLEANP is not None:
    p_base, p_cl = PROB11["ConvNeXtV2-T"].argmax(1), CLEANP.argmax(1)
    d = boot(p_cl, CLEAN) - BOOT_CLEAN["ConvNeXtV2-T"]
    CLEAN_RES = dict(f1_trained_with=f1(p_base, CLEAN), f1_trained_without=f1(p_cl, CLEAN), delta=f1(p_cl, CLEAN) - f1(p_base, CLEAN),
                     ci_lo=ci(d)[0], ci_hi=ci(d)[1], p=p_two(d),
                     per_class_delta=dict(zip(SHORT, class_f1(conf(y_all[CLEAN], p_cl[CLEAN])) - class_f1(conf(y_all[CLEAN], p_base[CLEAN])))))
    seed_f1 = [f1(SEEDP[("ConvNeXtV2-T", s_)].argmax(1), CLEAN) for s_ in SEEDS if ("ConvNeXtV2-T", s_) in SEEDP]
    CLEAN_RES.update(seed_f1_clean=seed_f1, seed_sd=float(np.std(seed_f1, ddof=1)) if len(seed_f1) > 1 else float("nan"),
                     outside_seed_range=bool(len(seed_f1) > 1 and not (min(seed_f1) <= CLEAN_RES["f1_trained_without"] <= max(seed_f1))))
    CLEAN_RES["verdict"] = "effect" if (CLEAN_RES["outside_seed_range"] and (CLEAN_RES["ci_lo"] > 0 or CLEAN_RES["ci_hi"] < 0)) else "no effect beyond seed noise"
    print(json.dumps(CLEAN_RES, indent=1, default=float))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].errorbar([0], [CLEAN_RES["delta"]], yerr=[[CLEAN_RES["delta"] - CLEAN_RES["ci_lo"]], [CLEAN_RES["ci_hi"] - CLEAN_RES["delta"]]], fmt="o", capsize=8, color="navy")
    axes[0].axhline(0, c="k"); axes[0].set_xticks([0]); axes[0].set_xticklabels(["trained without flagged\nminus trained with"])
    for s_, v_ in zip(SEEDS, CLEAN_RES["seed_f1_clean"]):
        axes[0].scatter(0.25, v_ - CLEAN_RES["f1_trained_with"], color="gray", s=18, zorder=3)
    axes[0].text(0.3, 0, "gray dots: other seeds of the\nbaseline (seed noise)", fontsize=8, va="center")
    axes[0].set_xlim(-0.5, 1.2)
    axes[0].set(ylabel="macro-F1 difference (95% paired CI)", title=f"Removing flagged images from training: {CLEAN_RES['verdict']}")
    pcd = pd.Series(CLEAN_RES["per_class_delta"])
    axes[1].bar(pcd.index, pcd.values, color=["firebrick" if v < 0 else "seagreen" for v in pcd.values]); axes[1].axhline(0, c="k")
    axes[1].set(ylabel="F1 change", title="Per-class F1 change (clean test images)")
    save(fig, "robust_label_noise_retrain")
else:
    CLEAN_RES = {}; print("clean retraining did not finish")

# %% [markdown]
# ## Part B4. Seeds: macro-F1 of every (model, seed) run
# Each dot is a full 5-fold out-of-fold evaluation. If the dots of two models overlap, seed noise is as large as the model gap.

# %%
srows = []
for (m, s), P in SEEDP.items():
    pr = P.argmax(1); b = boot(pr)
    srows.append(dict(model=m, seed=s, macro_f1=f1(pr), ci_lo=ci(b)[0], ci_hi=ci(b)[1], accuracy=(pr == y_all).mean()))
SR = pd.DataFrame(srows)
SUM = SR.groupby("model").macro_f1.agg(["mean", "std", "min", "max", "count"]).reindex([m for m in MODELS if m in SR.model.values])
ENS = {m: f1(np.mean([SEEDP[(m, s)] for s in SEEDS if (m, s) in SEEDP], 0).argmax(1)) for m in SUM.index}
SUM["seed_ensemble_f1"] = pd.Series(ENS)
SR.to_csv(f"{OUT}/seed_runs.csv", index=False); SUM.to_csv(f"{OUT}/seed_summary.csv")
print(SR.round(4).to_string(index=False)); print(SUM.round(4))

fig, ax = plt.subplots(figsize=(9, 4))
for i, m in enumerate(SUM.index):
    r = SR[SR.model == m]
    ax.errorbar(i + (r.seed.values - 1) * 0.12, r.macro_f1, yerr=[r.macro_f1 - r.ci_lo, r.ci_hi - r.macro_f1], fmt="o", capsize=3, color=COLORS[m])
    ax.hlines(r.macro_f1.mean(), i - 0.25, i + 0.25, color=COLORS[m], lw=2)
    ax.text(i + 0.3, r.macro_f1.mean(), f"mean {r.macro_f1.mean():.3f}\nSD {r.macro_f1.std():.3f}", va="center", fontsize=8)
ax.set_xticks(range(len(SUM))); ax.set_xticklabels(SUM.index); ax.set_xlim(-0.5, len(SUM) - 0.1)
ax.set(ylabel="pooled out-of-fold macro-F1 (95% CI)", title="Every seed of every model (bar = mean over seeds)")
save(fig, "robust_seeds")

# %% [markdown]
# ## Part B5. Is each model gap larger than seed noise?
# For each pair of models we compare the **seed-averaged** macro-F1 (mean of the per-seed macro-F1s). The group
# bootstrap is applied jointly to all runs, so the CI covers image sampling; the per-seed differences (small dots)
# show the seed spread. A pair is called *different* only if the seed-averaged CI excludes 0 after Holm **and** every
# seed pairing points the same way.

# %%
SBOOT = {k: boot(P.argmax(1)) for k, P in SEEDP.items()}
mods = list(SUM.index); prs = []
for i in range(len(mods)):
    for j in range(i + 1, len(mods)):
        a, b = mods[i], mods[j]
        sa = [s for s in SEEDS if (a, s) in SEEDP]; sb = [s for s in SEEDS if (b, s) in SEEDP]
        avg = lambda m, ss: np.mean([SBOOT[(m, s)] for s in ss], 0)
        d = avg(a, sa) - avg(b, sb)
        per_seed = [SR[(SR.model == a) & (SR.seed == s)].macro_f1.iat[0] - SR[(SR.model == b) & (SR.seed == s)].macro_f1.iat[0] for s in sorted(set(sa) & set(sb))]
        prs.append(dict(a=a, b=b, delta=SUM.loc[a, "mean"] - SUM.loc[b, "mean"], ci_lo=ci(d)[0], ci_hi=ci(d)[1], p=p_two(d),
                        per_seed=per_seed, same_sign=bool(np.all(np.sign(per_seed) == np.sign(np.mean(per_seed)))) if per_seed else False))
PR = pd.DataFrame(prs); PR["p_holm"] = holm(PR.p)
PR["verdict"] = np.where((PR.p_holm < 0.05) & PR.same_sign, "different", "tied")
PR.to_csv(f"{OUT}/seed_pairwise.csv", index=False); print(PR.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 3.8))
for k, r in PR.iterrows():
    ax.errorbar(r.delta, k, xerr=[[r.delta - r.ci_lo], [r.ci_hi - r.delta]], fmt="o", capsize=5, color="firebrick" if r.verdict == "different" else "gray")
    ax.scatter(r.per_seed, [k] * len(r.per_seed), s=14, color="k", zorder=3)
    ax.text(max(r.ci_hi, max(r.per_seed, default=r.ci_hi)) + 0.003, k, f"p_holm={r.p_holm:.3f} ({r.verdict})", va="center", fontsize=8)
ax.axvline(0, c="k"); ax.set_yticks(range(len(PR))); ax.set_yticklabels([f"{r.a} - {r.b}" for r in PR.itertuples()])
ax.set(xlabel="seed-averaged macro-F1 difference (95% CI); black dots = single seeds", title="Model gaps vs seed noise")
save(fig, "robust_seed_pairwise")

# %% [markdown]
# ## Part B6. Where does the variance come from? (ANOVA on run-level fold macro-F1)
# Each (model, seed, fold) run gives one test-fold macro-F1. A three-way additive ANOVA splits the total variance into
# model, fold (which images are tested) and seed (training randomness). Effect size: eta-squared (share of total sum of squares).

# %%
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
fr = []
for (m, s), P in SEEDP.items():
    pr = P.argmax(1)
    for k in range(5):
        msk = (df.fold_P1 == k).values
        fr.append(dict(model=m, seed=s, fold=k, f1=f1_score(y_all[msk], pr[msk], average="macro")))
FR = pd.DataFrame(fr)
if FR.seed.nunique() > 1 and FR.model.nunique() > 1:
    A = anova_lm(smf.ols("f1 ~ C(model) + C(fold) + C(seed)", data=FR).fit(), typ=2)
    A["eta_sq"] = A.sum_sq / A.sum_sq.sum()
    A.to_csv(f"{OUT}/seed_anova.csv"); print(A.round(5))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    A.eta_sq.rename(index=lambda s: s.replace("C(", "").replace(")", "")).plot.bar(ax=axes[0], color=["navy", "darkorange", "seagreen", "lightgray"], rot=0)
    axes[0].set(ylabel="share of variance (eta-squared)", title="Sources of variance in fold macro-F1")
    sns.pointplot(data=FR, x="fold", y="f1", hue="model", errorbar=("pi", 100), dodge=0.3, ax=axes[1], palette=COLORS)
    axes[1].set(ylabel="fold macro-F1 (range over seeds)", title="Fold x model, bars = seed range"); axes[1].legend(fontsize=8)
    save(fig, "robust_variance")
    ANOVA = A.eta_sq.to_dict()
else:
    ANOVA = {}

# %% [markdown]
# ## Part B7. Summary

# %%
lines = [f"Label noise: {len(xc)} cross-class near-duplicate pairs, {FLAG.sum()} images ({FLAG.mean():.1%})."]
lines.append(f"Re-scoring without them changes macro-F1 by {LN.change.min():+.3f} to {LN.change.max():+.3f}; ranking Kendall tau = {tau.statistic:.2f}.")
lines.append(f"On flagged images models agree with the near-duplicate's (other) label {LN.flagged_acc_partner.mean():.0%} of the time on average.")
if CLEAN_RES:
    lines.append(f"Retraining ConvNeXtV2-T without them: {CLEAN_RES['delta']:+.3f} macro-F1 (95% CI {CLEAN_RES['ci_lo']:+.3f} to {CLEAN_RES['ci_hi']:+.3f}, p = {CLEAN_RES['p']:.3f}); "
                 f"seed SD {CLEAN_RES['seed_sd']:.3f} -> {CLEAN_RES['verdict']}.")
for m, r in SUM.iterrows():
    lines.append(f"{m}: {int(r['count'])} seeds, mean macro-F1 {r['mean']:.3f} (SD {r['std']:.3f}, range {r['min']:.3f}-{r['max']:.3f}).")
for r in PR.itertuples():
    lines.append(f"{r.a} vs {r.b}: {r.delta:+.3f} seed-averaged (95% CI {r.ci_lo:+.3f} to {r.ci_hi:+.3f}, Holm p = {r.p_holm:.3f}) -> {r.verdict}.")
if ANOVA: lines.append("Variance shares (eta-squared): " + ", ".join(f"{k.replace('C(', '').replace(')', '')} {v:.2f}" for k, v in ANOVA.items()))
print("\n".join(lines))
json.dump(dict(label_noise=LN.to_dict("records"), kendall_tau=tau.statistic, clean_retrain=CLEAN_RES, seed_summary=SUM.reset_index().to_dict("records"),
               pairwise=PR.to_dict("records"), anova_eta_sq=ANOVA, summary=lines, minutes=(time.time() - T0) / 60),
          open(f"{OUT}/robustness_summary.json", "w"), indent=1, default=float)

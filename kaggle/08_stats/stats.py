# %% [markdown]
# # RLD 08: Statistical comparison of the models (grouped 5-fold CV, P1, 224 px)
#
# Input: the out-of-fold class probabilities of the seven backbones from the final benchmark (kernel rld-11, one
# shared recipe, seed = fold) and the oracle lesion-crop model of the earlier pipeline (kernel rld-04).
# Question: **which model is best, is the difference real, and where and why do models fail?**
#
# Sections 1-7 reproduce kernel rld-11 exactly (same probabilities, same group-bootstrap resamples, seed 0).
# Sections 8-9 combine the new rld-11 global model with the older rld-04 crop model, so their numbers differ
# slightly from the earlier-pipeline values.
#
# **Why these statistics.**
# * Images from one burst are near-copies, so they are **not independent**. Every confidence interval and
#   p-value below comes from a **group bootstrap**: we resample whole near-duplicate groups (2,198 groups),
#   recompute the metric, and repeat 2,000 times.
# * Models are compared **paired** (same resampled images for both), which removes image difficulty from
#   the comparison. The bootstrap p-value is the two-sided share of resamples where the difference changes sign.
# * Several models are compared with the same reference, so p-values are **Holm-corrected**.
# * A Friedman test over the five folds is shown for completeness, but with only five folds it has low power.

# %%
import os, glob, json, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
ON_KAGGLE = os.path.exists("/kaggle/input")
ROOT = "/kaggle/input" if ON_KAGGLE else os.path.abspath("..")          # local run: the kaggle/ folder
OUT = "/kaggle/working" if ON_KAGGLE else os.path.abspath("output_v3")
FIG = f"{OUT}/figs"; os.makedirs(FIG, exist_ok=True)
CLASSES = ["Healthy", "Blast", "Brown Spot", "Leaf Smut", "Rice Tungro", "Sheath Blight"]
SHORT = ["Healthy", "Blast", "BrownSpot", "LeafSmut", "Tungro", "ShBlight"]
B = 2000                                          # bootstrap resamples
# input kernel -> folder name on Kaggle (/kaggle/input/<slug>) and locally (kaggle/<folder>)
SRC = {"01": ("rld-01-audit-folds", "01_audit_folds"), "04": ("rld-04-lesion-bench", "04_lesion_bench"),
       "07": ("rld-07-eda", "07_eda"), "10": ("rld-10-preprocessing", "10_preprocessing"),
       "11": ("rld-11-models", "11_models")}

def find(pattern, src, required=True):
    """First file matching `pattern` inside the output of input kernel `src` only."""
    hits = sorted(h for h in glob.glob(f"{ROOT}/**/{pattern}", recursive=True)
                  if any(s in h.replace("\\", "/").split("/") for s in SRC[src]))
    assert hits or not required, f"input file not found: {pattern} (kernel {SRC[src][0]})"
    return hits[0] if hits else None

def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{FIG}/{name}.png", dpi=150); fig.savefig(f"{FIG}/{name}.pdf"); plt.show()

# %% [markdown]
# ## 1. Load out-of-fold predictions
# Each image is predicted exactly once, by the model of the fold in which it was a test image.

# %%
df = pd.read_csv(find("folds.csv", "01"))
RES11 = pd.read_csv(find("model_results.csv", "11")).set_index("model")     # kernel rld-11 results table
GLOBAL = RES11.index.tolist()                      # the seven backbones, best first
PARAMS = RES11.params_m.round(1).to_dict()
CROP = "Lesion crops (oracle)"

P = {}                                             # model -> (n_images, 6) probabilities in df row order
for m in GLOBAL:                                   # rld-11 stores test indices next to the probabilities
    prob = np.zeros((len(df), 6))
    for f in range(5):
        z = np.load(find(f"{m.replace(' ', '_')}_f{f}.npz", "11"))
        assert np.array_equal(np.sort(z["te"]), np.where(df.fold_P1 == f)[0]), (m, f)   # fold f = rld-01 fold f
        prob[z["te"]] = z["prob"]
    P[m] = prob
prob = np.zeros((len(df), 6))                      # rld-04 stores probabilities in fold row order
for f in range(5):
    prob[np.where(df.fold_P1 == f)[0]] = np.load(find(f"probs_crop_convnextv2_t_f{f}.npy", "04"))
P[CROP] = prob
y, fold, groups = df.label.values, df.fold_P1.values, df.group_id.values
REF = "ConvNeXtV2-T"
for m in GLOBAL:                                   # same predictions as the rld-11 table
    assert abs(f1_score(y, P[m].argmax(1), average="macro") - RES11.macro_f1[m]) < 1e-9, m
print("pooled macro-F1 of all seven backbones reproduces rld-11 model_results.csv")
print({m: p.shape for m, p in P.items()})

# %% [markdown]
# ## 2. Helpers: fast macro-F1 and the group bootstrap

# %%
def macro_f1(yt, yp):
    cm = np.bincount(yt * 6 + yp, minlength=36).reshape(6, 6)
    tp = np.diag(cm); denom = cm.sum(0) + cm.sum(1)
    return np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0))

# exactly the resamples of kernel rld-11 (seed 0): draw groups with replacement, an image appears as often as its group
rng = np.random.default_rng(0)
ug, ginv = np.unique(groups, return_inverse=True)
BOOT = [np.repeat(np.arange(len(df)), np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[ginv])
        for _ in range(B)]

def boot(metric):
    """metric(idx) -> value; returns array of B bootstrap values."""
    return np.array([metric(idx) for idx in BOOT])

def ci(v): return np.percentile(v, [2.5, 97.5])
def boot_p(diff): return min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))    # two-sided

def holm(pvals):
    p = np.asarray(pvals); order = np.argsort(p); adj = np.empty_like(p)
    adj[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return adj

PRED = {m: P[m].argmax(1) for m in P}

# %% [markdown]
# ## 3. Per-fold scores (the usual "mean +- SD" view)

# %%
FOLD_F1 = pd.DataFrame({m: [macro_f1(y[fold == f], PRED[m][fold == f]) for f in range(5)] for m in GLOBAL})
order = FOLD_F1.mean().sort_values(ascending=False).index.tolist()
fig, ax = plt.subplots(figsize=(9, 4))
for f in range(5): ax.plot(order, FOLD_F1.loc[f, order], "o-", alpha=0.5, label=f"fold {f}")
ax.errorbar(order, FOLD_F1[order].mean(), FOLD_F1[order].std(ddof=1), fmt="ks", capsize=5, label="mean +- SD", zorder=5)
ax.set(ylabel="macro-F1", title="Grouped 5-fold CV: macro-F1 of each fold"); ax.legend(fontsize=8, ncol=3)
plt.xticks(rotation=20); save(fig, "stats_folds")

chi2, p_fr = stats.friedmanchisquare(*[FOLD_F1[m] for m in GLOBAL])
ranks = FOLD_F1.rank(axis=1, ascending=False).mean().sort_values()
print(FOLD_F1.agg(["mean", "std"]).T.loc[order].round(4))
print(f"\nFriedman test over 5 folds: chi2 = {chi2:.2f}, p = {p_fr:.4f};  mean ranks: {ranks.round(1).to_dict()}")
print("Kendall's W (agreement of fold rankings) =", round(chi2 / (5 * (len(GLOBAL) - 1)), 3))

# %% [markdown]
# ## 4. Main comparison: pooled macro-F1 with group-bootstrap confidence intervals
# Left: each model's macro-F1 (95% CI). Right: the **paired difference** to ConvNeXtV2-T. If the CI of the difference
# crosses 0, the two models cannot be told apart on this data.

# %%
BF1 = {m: boot(lambda idx, m=m: macro_f1(y[idx], PRED[m][idx])) for m in GLOBAL}
rows = []
for m in order:
    d = BF1[m] - BF1[REF]
    rows.append(dict(model=m, params_M=PARAMS[m], macro_f1=macro_f1(y, PRED[m]), ci_lo=ci(BF1[m])[0], ci_hi=ci(BF1[m])[1],
                     diff_vs_ref=macro_f1(y, PRED[m]) - macro_f1(y, PRED[REF]), diff_lo=ci(d)[0], diff_hi=ci(d)[1],
                     p_boot=boot_p(d) if m != REF else np.nan))
CMP = pd.DataFrame(rows)
mask = CMP.model != REF
CMP.loc[mask, "p_holm"] = holm(CMP.loc[mask, "p_boot"].clip(lower=1 / B))
CMP.to_csv(f"{OUT}/model_comparison.csv", index=False)
for m in GLOBAL:                                   # same bootstrap CIs as the rld-11 table
    assert np.allclose(CMP.set_index("model").loc[m, ["ci_lo", "ci_hi"]].values.astype(float),
                       RES11.loc[m, ["ci_lo", "ci_hi"]].values.astype(float), atol=1e-9), m
print("group-bootstrap CIs reproduce rld-11 model_results.csv")
print(CMP.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
yy = np.arange(len(CMP))[::-1]
axes[0].errorbar(CMP.macro_f1, yy, xerr=[CMP.macro_f1 - CMP.ci_lo, CMP.ci_hi - CMP.macro_f1], fmt="o", capsize=4)
axes[0].set_yticks(yy); axes[0].set_yticklabels([f"{m} ({PARAMS[m]}M)" for m in CMP.model])
axes[0].set(xlabel="macro-F1 (95% group-bootstrap CI)", title="Pooled out-of-fold macro-F1")
c = ["grey" if m == REF else ("seagreen" if p > 0.05 else "firebrick") for m, p in zip(CMP.model, CMP.p_holm.fillna(1))]
for x_, l_, h_, y_, c_ in zip(CMP.diff_vs_ref, CMP.diff_lo, CMP.diff_hi, yy, c):
    axes[1].errorbar(x_, y_, xerr=[[x_ - l_], [h_ - x_]], fmt="none", ecolor=c_, capsize=4)
axes[1].scatter(CMP.diff_vs_ref, yy, c=c, zorder=3); axes[1].axvline(0, c="k", ls="--")
for x_, y_, p in zip(CMP.diff_hi, yy, CMP.p_holm):
    if not np.isnan(p): axes[1].text(x_ + 0.003, y_, f"p={p:.3f}" if p >= 0.001 else "p<0.001", va="center", fontsize=8)
axes[1].set(xlabel=f"difference to {REF} (95% CI)", title="Paired difference (green = not significant, Holm)")
save(fig, "stats_model_comparison")

# %% [markdown]
# ## 5. All pairs: which models are statistically different?
# Cell = macro-F1 of the row model minus the column model. Stars: Holm-corrected bootstrap p
# (* < 0.05, ** < 0.01, *** < 0.001).

# %%
pairs = [(a, b) for i, a in enumerate(order) for b in order[i + 1:]]
pp = holm([max(boot_p(BF1[a] - BF1[b]), 1 / B) for a, b in pairs])
D = pd.DataFrame(0.0, order, order); S = pd.DataFrame("", order, order)
for (a, b), p in zip(pairs, pp):
    d = macro_f1(y, PRED[a]) - macro_f1(y, PRED[b])
    D.loc[a, b], D.loc[b, a] = d, -d
    star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
    S.loc[a, b] = S.loc[b, a] = star
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(D, annot=D.round(3).astype(str) + "\n" + S, fmt="", cmap="RdBu", center=0, ax=ax, annot_kws=dict(size=8))
ax.set_title("Pairwise macro-F1 difference (row - column)"); save(fig, "stats_pairwise")

# %% [markdown]
# ## 6. Per-class F1: where does each model fail?

# %%
PC = pd.DataFrame({m: f1_score(y, PRED[m], average=None) for m in order}, index=CLASSES).T
bpc = np.array([f1_score(y[idx], PRED[REF][idx], average=None) for idx in BOOT[:500]])
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5), gridspec_kw=dict(width_ratios=[1.3, 1]))
sns.heatmap(PC.round(3), annot=True, fmt=".3f", cmap="viridis", ax=axes[0], cbar=False)
axes[0].set_title("Per-class F1 (pooled out-of-fold)")
lo, hi = np.percentile(bpc, [2.5, 97.5], axis=0)
axes[1].bar(SHORT, PC.loc[REF], yerr=[PC.loc[REF] - lo, hi - PC.loc[REF]], capsize=5, color=sns.color_palette("tab10", 6))
axes[1].set(ylim=(0, 1), ylabel="F1 (95% CI)", title=f"{REF}: per-class F1")
save(fig, "stats_per_class")

cm = confusion_matrix(y, PRED[REF]); cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
sns.heatmap(cmn, annot=np.array([[f"{v:.2f}\n({n})" for v, n in zip(r1, r2)] for r1, r2 in zip(cmn, cm)]), fmt="",
            cmap="Blues", xticklabels=SHORT, yticklabels=SHORT, ax=ax, annot_kws=dict(size=8))
ax.set(xlabel="predicted", ylabel="true", title=f"{REF} confusion matrix (row-normalised)"); save(fig, "stats_confusion")
off = [(CLASSES[i], CLASSES[j], cm[i, j]) for i in range(6) for j in range(6) if i != j]
print("largest confusions:", sorted(off, key=lambda t: -t[2])[:5])

# %% [markdown]
# ## 7. Are the probabilities trustworthy? (calibration)
# ECE = expected calibration error (15 bins): average gap between confidence and accuracy. Lower is better.

# %%
def ece(prob, yt, bins=15):
    conf, ok = prob.max(1), prob.argmax(1) == yt
    e = np.linspace(0, 1, bins + 1); b = np.clip(np.digitize(conf, e) - 1, 0, bins - 1)
    return sum(abs(ok[b == k].mean() - conf[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any())

def brier(prob, yt): return ((prob - np.eye(6)[yt]) ** 2).sum(1).mean()

CAL = []
for m in order:
    lo_, hi_ = np.percentile([ece(P[m][i], y[i]) for i in BOOT[:300]], [2.5, 97.5])
    CAL.append(dict(model=m, ECE=ece(P[m], y), ECE_lo=lo_, ECE_hi=hi_, Brier=brier(P[m], y)))
CAL = pd.DataFrame(CAL)
print(CAL.round(4).to_string(index=False))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for m in [REF, "Swin-T", "EfficientNet-B0"]:
    conf, ok = P[m].max(1), P[m].argmax(1) == y
    e = np.linspace(0, 1, 11); b = np.clip(np.digitize(conf, e) - 1, 0, 9)
    axes[0].plot([conf[b == k].mean() for k in range(10) if (b == k).sum() > 20],
                 [ok[b == k].mean() for k in range(10) if (b == k).sum() > 20], "o-", label=f"{m} (ECE {ece(P[m], y):.3f})")
axes[0].plot([0, 1], [0, 1], "k--"); axes[0].set(xlabel="confidence", ylabel="accuracy", title="Reliability diagram"); axes[0].legend(fontsize=8)

# selective prediction: if the app refers low-confidence images to an expert, how accurate is the rest?
conf = P[REF].max(1); ok = PRED[REF] == y; srt = np.argsort(-conf)
cov = np.arange(1, len(y) + 1) / len(y); acc = np.cumsum(ok[srt]) / np.arange(1, len(y) + 1)
k0 = int(0.02 * len(y))                     # skip the first 2%: too few images for a stable accuracy
axes[1].plot(cov[k0:], acc[k0:]); axes[1].set(xlabel="coverage (share of images answered)", ylabel="accuracy of answered images",
                                     title=f"{REF}: refer the least confident images to an expert")
for c_ in (0.5, 0.8, 1.0):
    k = int(c_ * len(y)) - 1; axes[1].plot(cov[k], acc[k], "ro"); axes[1].text(cov[k], acc[k] + 0.005, f"{acc[k]:.3f}", fontsize=8)
save(fig, "stats_calibration")

# %% [markdown]
# ## 8. Why is the best model wrong? (error analysis)
# Logistic regression of **"ConvNeXtV2-T is wrong on this image"** on image properties, with the true class as a
# covariate (some classes are simply harder). Odds ratios are per 1 SD of each property; 95% CIs come from the group
# bootstrap. OR > 1 = the property makes errors more likely.

# %%
X = pd.DataFrame(index=df.index)
img_stats = find("image_stats.csv", "07")            # written by kernel rld-07
boxes_csv = find("boxes_v2_remapped.csv", "10")
if boxes_csv:
    bx = pd.read_csv(boxes_csv); bx["side"] = bx[["w", "h"]].max(1) * 1024
    agg = bx.groupby(["cls", "stem"]).side.agg(["median", "size"])
    key = list(zip(df.cls, df.stem))
    X["log_lesion_size"] = np.log([agg["median"].get(k, np.nan) for k in key])
    X["n_boxes"] = np.log1p([agg["size"].get(k, 0) for k in key])
if img_stats:
    st = pd.read_csv(img_stats).set_index(["cls", "stem"]).loc[list(zip(df.cls, df.stem))].reset_index(drop=True)
    X[["brightness", "sharpness", "saturation"]] = st[["brightness", "sharpness", "saturation"]].values
X["group_size"] = np.log(df.groupby("group_id").group_id.transform("size"))
X["date_style_name"] = (df.device == "conv_DATE").astype(float)
# confident learning (Northcutt et al. 2021) on the 5-backbone ensemble: flag likely label errors
ens5 = np.mean([P[m] for m in ["ConvNeXtV2-T", "Swin-T", "ResNet-50", "DINOv2 ViT-S", "EfficientNetV2-S"]], 0)
thr = np.array([ens5[y == c, c].mean() for c in range(6)])             # per-class self-confidence threshold
above = ens5 >= thr
likely = np.where(above.any(1), np.where(above, ens5, -1).argmax(1), -1)
flagged = (likely >= 0) & (likely != y) & (ens5[np.arange(len(y)), y] < thr[y])
print(f"confident learning flags {flagged.sum()} images ({flagged.mean():.1%}) as likely mislabelled")
X["flagged_label_noise"] = flagged.astype(float)

sel = (df.cls != "Healthy").values & X.notna().all(1).values       # lesion features exist only for diseased images
feat = X.columns.tolist()
assert set(feat) == {"log_lesion_size", "n_boxes", "brightness", "sharpness", "saturation", "group_size",
                     "date_style_name", "flagged_label_noise"}, feat
Z = StandardScaler().fit_transform(X[sel])
Zc = np.hstack([Z, pd.get_dummies(df.cls[sel]).iloc[:, 1:].values.astype(float)])   # class as covariate
err = (~ok)[sel].astype(int)
fit = lambda idx: LogisticRegression(C=1e3, max_iter=2000).fit(Zc[idx], err[idx]).coef_[0][:len(feat)]
beta = fit(np.arange(sel.sum()))
gsel = groups[sel]; gr = pd.Series(np.arange(sel.sum())).groupby(gsel).apply(np.array).values
bb = np.array([fit(np.concatenate(gr[rng.integers(0, len(gr), len(gr))])) for _ in range(300)])
ER = pd.DataFrame(dict(feature=feat, odds_ratio=np.exp(beta), lo=np.exp(np.percentile(bb, 2.5, 0)),
                       hi=np.exp(np.percentile(bb, 97.5, 0)))).sort_values("odds_ratio")
ER.to_csv(f"{OUT}/error_analysis.csv", index=False); print(ER.round(3).to_string(index=False))
fig, ax = plt.subplots(figsize=(7, 4))
c = ["firebrick" if l > 1 else "seagreen" if h < 1 else "grey" for l, h in zip(ER.lo, ER.hi)]
for k, (o_, l_, h_, c_) in enumerate(zip(ER.odds_ratio, ER.lo, ER.hi, c)):
    ax.errorbar(o_, k, xerr=[[o_ - l_], [h_ - o_]], fmt="none", ecolor=c_, capsize=4)
ax.scatter(ER.odds_ratio, range(len(ER)), c=c, zorder=3); ax.axvline(1, c="k", ls="--"); ax.set_xscale("log")
ax.set_yticks(range(len(ER))); ax.set_yticklabels(ER.feature)
ax.set(xlabel="odds ratio of an error per 1 SD (95% group-bootstrap CI)",
       title=f"What makes {REF} wrong? (diseased images, class-adjusted)")
save(fig, "stats_error_analysis")

# %% [markdown]
# ## 9. Does lesion detail help? Global model vs global + oracle lesion crops
# Global model: rld-11 ConvNeXtV2-T; crop model: rld-04 (earlier pipeline, trained with its own recipe).
# Late fusion p = (1 - w) p_global + w p_crop; w is chosen on the other four folds (never on the test fold).

# %%
W = np.linspace(0, 1, 21); fused = np.zeros_like(P[REF])
for f in range(5):
    tr = fold != f
    w = max(W, key=lambda w: macro_f1(y[tr], ((1 - w) * P[REF][tr] + w * P["Lesion crops (oracle)"][tr]).argmax(1)))
    fused[fold == f] = (1 - w) * P[REF][fold == f] + w * P["Lesion crops (oracle)"][fold == f]
ens = np.mean([P[m] for m in ["ConvNeXtV2-T", "Swin-T", "ResNet-50", "DINOv2 ViT-S", "EfficientNetV2-S"]], 0)
VAR = {"Global ConvNeXtV2-T": P[REF], "Lesion crops alone": P["Lesion crops (oracle)"],
       "5-backbone ensemble": ens, "Global + lesion crops": fused}
bv = {k: boot(lambda i, v=v: macro_f1(y[i], v[i].argmax(1))) for k, v in VAR.items()}
rows = [dict(variant=k, macro_f1=macro_f1(y, v.argmax(1)), ci_lo=ci(bv[k])[0], ci_hi=ci(bv[k])[1],
             diff=macro_f1(y, v.argmax(1)) - macro_f1(y, P[REF].argmax(1)),
             diff_lo=ci(bv[k] - bv["Global ConvNeXtV2-T"])[0], diff_hi=ci(bv[k] - bv["Global ConvNeXtV2-T"])[1],
             p_boot=boot_p(bv[k] - bv["Global ConvNeXtV2-T"])) for k, v in VAR.items()]
FU = pd.DataFrame(rows); FU.to_csv(f"{OUT}/fusion_comparison.csv", index=False); print(FU.round(4).to_string(index=False))
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.barh(FU.variant, FU.macro_f1, xerr=[FU.macro_f1 - FU.ci_lo, FU.ci_hi - FU.macro_f1], capsize=4,
        color=["grey", "lightsteelblue", "khaki", "seagreen"])
for i, r in FU.iterrows():
    if i: ax.text(r.ci_hi + 0.005, i, f"{r['diff']:+.3f} (p={max(r.p_boot, 1 / B):.3f})", va="center", fontsize=8)
ax.set(xlim=(0.55, 0.85), xlabel="macro-F1 (95% group-bootstrap CI)", title="Value of lesion-level detail (expert boxes)")
save(fig, "stats_fusion")

# %% [markdown]
# ## 10. Summary

# %%
summary = dict(friedman=dict(chi2=chi2, p=p_fr), comparison=CMP.to_dict("records"), calibration=CAL.to_dict("records"),
               error_analysis=ER.to_dict("records"), fusion=FU.to_dict("records"),
               coverage_accuracy={c_: float(acc[int(c_ * len(y)) - 1]) for c_ in (0.5, 0.8, 1.0)})
json.dump(summary, open(f"{OUT}/stats_summary.json", "w"), indent=1, default=float)
print(json.dumps({k: summary[k] for k in ["friedman", "coverage_accuracy"]}, indent=1, default=float))

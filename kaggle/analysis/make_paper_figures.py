"""Builds every result figure + the numbers quoted in the draft paper from the saved Kaggle outputs.
Output: paper/figures/*.pdf and paper/figures/paper_numbers.json"""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import (f1_score, precision_recall_fscore_support, roc_auc_score, roc_curve, precision_recall_curve,
                             average_precision_score, confusion_matrix, accuracy_score, balanced_accuracy_score, matthews_corrcoef)

HERE = os.path.dirname(os.path.abspath(__file__)); K = os.path.dirname(HERE)
FIG = os.path.join(os.path.dirname(K), "paper", "figures"); os.makedirs(FIG, exist_ok=True)
CL = ["Healthy", "Blast", "Brown Spot", "Leaf Smut", "Tungro", "Sheath Blight"]
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
C1, C2, C3, C4 = "#1f4e79", "#c55a11", "#548235", "#7f7f7f"
N = {}
df = pd.read_csv(f"{K}/01_audit_folds/output/folds.csv")
Y = {f: df[df.fold_P1 == f].label.values for f in range(5)}
yall = np.concatenate([Y[f] for f in range(5)])
def save(fig, name): fig.savefig(f"{FIG}/{name}.pdf"); fig.savefig(f"{FIG}/{name}.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- 1. leakage + shift (kernel 02)
r2 = json.load(open(f"{K}/02_baseline_convnext/output/results.json"))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
runs = ["P0_224", "P1_224", "P0_384", "P1_384"]
x = np.arange(2); w = 0.36
for i, (p, c) in enumerate([("P0", C2), ("P1", C1)]):
    v = [r2[f"{p}_{s}"]["macro_f1"] for s in (224, 384)]
    b = ax[0].bar(x + (i - .5) * w, v, w, color=c, label={"P0": "P0 random split", "P1": "P1 grouped split"}[p])
    ax[0].bar_label(b, fmt="%.3f", fontsize=7)
ax[0].set_xticks(x, ["224 px", "384 px"]); ax[0].set_ylabel("Macro-F1 (fold 0)"); ax[0].set_ylim(0.5, 0.95); ax[0].legend(frameon=False, fontsize=7)
ax[0].set_title("(a) Leakage inflation", fontsize=9)
pc = pd.DataFrame({k: r2[k]["per_class_f1"] for k in ["P1_384", "P2_384", "P3_384"]}).T
pc.columns = CL
for i, (k, c, lab) in enumerate([("P1_384", C1, "P1 grouped"), ("P2_384", C2, "P2 temporal"), ("P3_384", C3, "P3 device")]):
    ax[1].bar(np.arange(6) + (i - 1) * 0.27, pc.loc[k], 0.27, color=c, label=lab)
ax[1].set_xticks(np.arange(6), CL, rotation=30, ha="right"); ax[1].set_ylabel("F1"); ax[1].legend(frameon=False, fontsize=7, ncol=3, loc="upper left")
ax[1].set_ylim(0, 1.12); ax[1].set_title("(b) Per-class F1 under distribution shift", fontsize=9)
save(fig, "fig_leakage_shift")
N["k02"] = {k: {m: round(r2[k][m], 4) for m in ["acc", "macro_f1", "bal_acc", "mcc", "n_train", "n_test"]} for k in r2}
N["k02_pc"] = {k: r2[k]["per_class_f1"] for k in r2}

# ---------------------------------------------------------------- 2. resolution study (kernel 03)
r3 = json.load(open(f"{K}/03_cv_resolution/output/results.json"))
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for s, c in [(224, C1), (384, C2), (512, C3)]:
    v = [r3[k]["macro_f1"] for k in r3 if r3[k]["size"] == s]
    ax.scatter([s] * len(v), v, color=c, s=14, zorder=3)
    ax.errorbar(s, np.mean(v), yerr=np.std(v, ddof=1) if len(v) > 1 else 0, fmt="_", color="k", ms=18, capsize=3, zorder=4)
ax.set_xticks([224, 384, 512]); ax.set_xlabel("Input resolution (px)"); ax.set_ylabel("Macro-F1 (P1, per fold)")
ax.set_ylim(0.70, 0.78)
save(fig, "fig_resolution")
N["k03"] = {str(s): dict(mean=float(np.mean([r3[k]["macro_f1"] for k in r3 if r3[k]["size"] == s])),
                         sd=float(np.std([r3[k]["macro_f1"] for k in r3 if r3[k]["size"] == s], ddof=1)) if s != 512 else None,
                         minutes=float(np.mean([r3[k]["minutes"] for k in r3 if r3[k]["size"] == s]))) for s in (224, 384, 512)}

# ---------------------------------------------------------------- 3. training curves (kernel 03, 224, all folds)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
for k in sorted(k for k in r3 if r3[k]["size"] == 224):
    h = pd.DataFrame(r3[k]["history"])
    ax[0].plot(h.epoch, h.train_loss, color=C1, alpha=.7, lw=1)
    ax[1].plot(h.epoch, h.val_macro_f1, color=C2, alpha=.7, lw=1, label=f"fold {r3[k]['fold']}")
ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Training loss (CE, LS = 0.1)"); ax[0].set_title("(a) Training loss", fontsize=9)
ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Inner-validation macro-F1"); ax[1].set_title("(b) Grouped inner validation", fontsize=9)
ax[1].legend(frameon=False, fontsize=6, ncol=2)
save(fig, "fig_training_curves")

# ---------------------------------------------------------------- 4. backbone benchmark (kernels 03 + 04)
r4 = json.load(open(f"{K}/04_lesion_bench/output/results.json"))
P = {"ConvNeXtV2-T": {f: np.load(f"{K}/03_cv_resolution/output/probs_P1f{f}_224.npy") for f in range(5)}}
names = {"swin_t": "Swin-T", "resnet50": "ResNet-50", "dinov2_vits14": "DINOv2 ViT-S/14", "effnetv2_s": "EfficientNetV2-S",
         "mobilenetv3_l": "MobileNetV3-L", "effnet_b0": "EfficientNet-B0"}
params = {"ConvNeXtV2-T": 27.87}
for b, nm in names.items():
    P[nm] = {f: np.load(f"{K}/04_lesion_bench/output/probs_global_{b}_f{f}.npy") for f in range(5)}
    params[nm] = round(r4[f"global_{b}_f0"]["params_m"], 2)
rows = []
ref = np.array([f1_score(Y[f], P["ConvNeXtV2-T"][f].argmax(1), average="macro") for f in range(5)])
pa = np.concatenate([P["ConvNeXtV2-T"][f].argmax(1) for f in range(5)])
for nm, pf in P.items():
    s = np.array([f1_score(Y[f], pf[f].argmax(1), average="macro") for f in range(5)])
    pr = np.concatenate([pf[f] for f in range(5)]); pp = pr.argmax(1)
    prec, rec, f1c, _ = precision_recall_fscore_support(yall, pp, average="macro", zero_division=0)
    cm = confusion_matrix(yall, pp); spec = np.mean([(cm.sum() - cm[i].sum() - cm[:, i].sum() + cm[i, i]) / (cm.sum() - cm[i].sum()) for i in range(6)])
    r = dict(model=nm, params=params[nm], f1_mean=s.mean(), f1_sd=s.std(ddof=1), ci95=stats.t.ppf(.975, 4) * s.std(ddof=1) / np.sqrt(5),
             acc=accuracy_score(yall, pp), prec=prec, rec=rec, spec=spec, bal_acc=balanced_accuracy_score(yall, pp),
             mcc=matthews_corrcoef(yall, pp), auc=roc_auc_score(yall, pr, multi_class="ovr", average="macro"), folds=s.tolist())
    if nm != "ConvNeXtV2-T":
        n01 = int(((pa == yall) & (pp != yall)).sum()); n10 = int(((pa != yall) & (pp == yall)).sum())
        r.update(t_p=float(stats.ttest_rel(ref, s).pvalue), mcn_p=float(stats.chi2.sf((abs(n01 - n10) - 1) ** 2 / (n01 + n10), 1)), n01=n01, n10=n10)
    rows.append(r)
T = pd.DataFrame(rows).sort_values("f1_mean", ascending=False).reset_index(drop=True)
ps = T.t_p.dropna().sort_values(); m = len(ps); holm = {}; run = 0
for j, (i, p) in enumerate(ps.items()): run = max(run, min(1, (m - j) * p)); holm[i] = run
T["t_p_holm"] = T.index.map(holm)
N["backbones"] = T.to_dict("records")
fig, ax = plt.subplots(figsize=(3.6, 2.6))
Ts = T.iloc[::-1]
ax.barh(range(len(Ts)), Ts.f1_mean, xerr=Ts.f1_sd, color=[C2 if m == "ConvNeXtV2-T" else C1 for m in Ts.model], ecolor=C4, capsize=2, height=.6)
ax.set_yticks(range(len(Ts)), [f"{m} ({p:.1f}M)" for m, p in zip(Ts.model, Ts.params)], fontsize=7)
for i, (v, sd) in enumerate(zip(Ts.f1_mean, Ts.f1_sd)): ax.text(v + sd + 0.005, i, f"{v:.3f}", va="center", fontsize=6.5)
ax.set_xlim(0.55, 0.80); ax.set_xlabel("Macro-F1 (P1, 5 folds, mean ± SD)")
save(fig, "fig_backbones")

# ---------------------------------------------------------------- 5. confusion matrix + ROC/PR (ConvNeXtV2-T, pooled OOF)
pr = np.concatenate([P["ConvNeXtV2-T"][f] for f in range(5)]); pp = pr.argmax(1)
cm = confusion_matrix(yall, pp); cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(3.6, 3.1))
ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if cmn[i, j] > .5 else "black")
ax.set_xticks(range(6), CL, rotation=35, ha="right"); ax.set_yticks(range(6), CL); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.spines[:].set_visible(False)
save(fig, "fig_confusion_convnext")
p_, r_, f_, s_ = precision_recall_fscore_support(yall, pp, zero_division=0)
N["classwise_convnext"] = {CL[i]: dict(precision=float(p_[i]), recall=float(r_[i]), f1=float(f_[i]), support=int(s_[i]),
                                      auc=float(roc_auc_score(yall == i, pr[:, i])), ap=float(average_precision_score(yall == i, pr[:, i]))) for i in range(6)}
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
cols = plt.cm.tab10(np.arange(6))
for i in range(6):
    fpr, tpr, _ = roc_curve(yall == i, pr[:, i]); ax[0].plot(fpr, tpr, color=cols[i], lw=1, label=f"{CL[i]} (AUC {N['classwise_convnext'][CL[i]]['auc']:.3f})")
    pc_, rc_, _ = precision_recall_curve(yall == i, pr[:, i]); ax[1].plot(rc_, pc_, color=cols[i], lw=1, label=f"{CL[i]} (AP {N['classwise_convnext'][CL[i]]['ap']:.3f})")
ax[0].plot([0, 1], [0, 1], "k:", lw=.8); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].set_title("(a) One-vs-rest ROC", fontsize=9)
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("(b) Precision–recall", fontsize=9)
for a in ax: a.legend(frameon=False, fontsize=6, loc="lower right" if a is ax[0] else "lower left")
save(fig, "fig_roc_pr_convnext")
# calibration
conf = pr.max(1); corr = (pp == yall); bins = np.linspace(0, 1, 16); ece = 0
for lo, hi in zip(bins[:-1], bins[1:]):
    m_ = (conf > lo) & (conf <= hi)
    if m_.any(): ece += m_.mean() * abs(corr[m_].mean() - conf[m_].mean())
N["ece_convnext"] = float(ece)

# ---------------------------------------------------------------- 6. lesion oracle vs realistic (kernels 04-06)
def F1(pf, folds): return np.array([f1_score(Y[f], pf[f].argmax(1), average="macro") for f in folds])
def nested(G, C, folds):
    W = np.linspace(0, 1, 21); out = []
    for f in folds:
        o = [g for g in folds if g != f]
        w = max(W, key=lambda w: np.mean([f1_score(Y[g], ((1 - w) * G[g] + w * C[g]).argmax(1), average="macro") for g in o]))
        out.append(f1_score(Y[f], ((1 - w) * G[f] + w * C[f]).argmax(1), average="macro"))
    return np.array(out)
G = P["ConvNeXtV2-T"]; F4 = [0, 1, 2, 3]
L = lambda fmt, fs: {f: np.load(fmt.format(f=f)) for f in fs}
crop_gt5 = L(f"{K}/04_lesion_bench/output/probs_crop_convnextv2_t_f{{f}}.npy", range(5))
crop_det = L(f"{K}/05_detector_pipeline/output/probs_cropdet_f{{f}}.npy", F4)
crop_gt4 = L(f"{K}/05_detector_pipeline/output/probs_cropgt_f{{f}}.npy", F4)
lesion = {
    "Global only": (F1(G, F4), None),
    "+ GT-box crops (oracle)": (nested(G, crop_gt4, F4), F1(crop_gt4, F4)),
    "+ YOLO11n crops (conf 0.15)": (nested(G, crop_det, F4), F1(crop_det, F4)),
}
N["lesion_folds0to3"] = {k: dict(fused=v[0].tolist(), crop=None if v[1] is None else v[1].tolist()) for k, v in lesion.items()}
N["oracle_k04_5fold"] = dict(crop=F1(crop_gt5, range(5)).tolist(), fused=nested(G, crop_gt5, list(range(5))).tolist())
r5 = {r["fold"]: r for r in json.load(open(f"{K}/05_detector_pipeline/output/results.json"))}
N["detector"] = {f: {k: r5[f]["detector"][k] for k in ["map50", "map50_95", "precision", "recall", "test_images_with_detections"]} for f in F4}
N["detector_rate_by_class"] = pd.DataFrame([r5[f]["detector"]["test_det_rate_by_class"] for f in F4]).mean().to_dict()
F2 = [0, 1]
k6 = lambda n: L(f"{K}/06_box_supervised/output/probs_{n}_f{{f}}.npy", F2)
GB, GC, CH, CD8 = k6("globalbox"), k6("globalctl"), k6("cropheat"), k6("cropdet8")
CG2 = {f: crop_gt4[f] for f in F2}
N["k06_folds01"] = {"global_ctl": F1(GC, F2).tolist(), "global_box": F1(GB, F2).tolist(), "crop_heat": F1(CH, F2).tolist(),
                    "crop_det8": F1(CD8, F2).tolist(), "fuse_det8": nested(G, CD8, F2).tolist(), "fuse_heat": nested(G, CH, F2).tolist(),
                    "fuse_gt": nested(G, CG2, F2).tolist(), "global_k03": F1(G, F2).tolist(),
                    "pointing": [json.load(open(f"{K}/06_box_supervised/output/res_f{f}.json"))["global_box"]["pointing_game"] for f in F2]}
crop_det2 = {f: crop_det[f] for f in F2}
N["k06_folds01"]["fuse_det15"] = nested(G, crop_det2, F2).tolist()
fig, ax = plt.subplots(figsize=(3.8, 2.5))
labels = [s.replace("|", "\n") for s in ["Global|only", "+YOLO|conf 0.15", "+YOLO|top-8", "+Heatmap|peaks", "+GT boxes|(oracle)"]]
vals = [F1(G, F2).mean(), np.mean(N["k06_folds01"]["fuse_det15"]), np.mean(N["k06_folds01"]["fuse_det8"]),
        np.mean(N["k06_folds01"]["fuse_heat"]), np.mean(N["k06_folds01"]["fuse_gt"])]
b = ax.bar(range(5), vals, color=[C4, C1, C1, C1, C2], width=.65); ax.bar_label(b, fmt="%.3f", fontsize=7)
ax.set_xticks(range(5), labels, fontsize=6.5); ax.set_ylim(0.72, 0.775); ax.set_ylabel("Macro-F1 (folds 0-1)")
save(fig, "fig_lesion_oracle")

# ---------------------------------------------------------------- 7. label-noise transitions
cand = pd.read_csv(f"{HERE}/label_noise_candidates.csv")
M = pd.crosstab(cand.given, cand.likely).reindex(index=["Healthy", "Blast", "Brown Spot", "Leaf Smut", "Rice Tungro", "Sheath Blight"],
                                                  columns=["Healthy", "Blast", "Brown Spot", "Leaf Smut", "Rice Tungro", "Sheath Blight"], fill_value=0)
fig, ax = plt.subplots(figsize=(3.4, 2.9))
ax.imshow(M.values, cmap="Oranges")
for i in range(6):
    for j in range(6):
        if M.values[i, j]: ax.text(j, i, M.values[i, j], ha="center", va="center", fontsize=7)
ax.set_xticks(range(6), CL, rotation=35, ha="right"); ax.set_yticks(range(6), CL)
ax.set_xlabel("Likely label (confident learning)"); ax.set_ylabel("Given label"); ax.spines[:].set_visible(False)
save(fig, "fig_label_noise")
N["label_noise"] = dict(n=int(len(cand)), rate=len(cand) / len(df), by_given=cand.given.value_counts().to_dict())
json.dump(N, open(f"{FIG}/paper_numbers.json", "w"), indent=1, default=float)
print(T[["model", "params", "f1_mean", "f1_sd", "ci95", "acc", "prec", "rec", "spec", "bal_acc", "mcc", "auc", "t_p_holm", "mcn_p"]].round(4).to_string())
print("ECE", round(ece, 4)); print(pd.DataFrame(N["classwise_convnext"]).T.round(3))
print("lesion", {k: (v[0].mean().round(4), None if v[1] is None else v[1].mean().round(4)) for k, v in lesion.items()})
print("k06", {k: np.round(np.mean(v), 4) for k, v in N["k06_folds01"].items()})
print("oracle5", np.mean(N["oracle_k04_5fold"]["fused"]).round(4))

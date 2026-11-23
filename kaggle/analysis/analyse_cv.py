"""
Local CPU analysis of the grouped 5-fold (P1) out-of-fold predictions from kernels 03 and 04.
  1. Backbone table: mean +- SD over folds, paired t-test and Wilcoxon vs ConvNeXtV2-T (Holm), pooled McNemar.
  2. Late fusion: global ConvNeXtV2-T + lesion-crop oracle (weight chosen per fold on the other 4 folds).
  3. Ensembles of global backbones.
  4. Label-noise candidates: confident learning on the OOF probabilities of the best ensemble.
Writes analysis_results.json and label_noise_candidates.csv next to this script.
"""
import json, os, itertools
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, accuracy_score, matthews_corrcoef

HERE = os.path.dirname(os.path.abspath(__file__))
K = os.path.dirname(HERE)
CLASSES = ["Healthy", "Blast", "Brown Spot", "Leaf Smut", "Rice Tungro", "Sheath Blight"]
df = pd.read_csv(f"{K}/01_audit_folds/output/folds.csv")

def probs(path_fmt):
    return {f: np.load(path_fmt.format(f=f)) for f in range(5)}

P = {"convnextv2_t": probs(f"{K}/03_cv_resolution/output/probs_P1f{{f}}_224.npy")}
for b in ["swin_t", "resnet50", "dinov2_vits14", "effnetv2_s", "mobilenetv3_l", "effnet_b0"]:
    P[b] = probs(f"{K}/04_lesion_bench/output/probs_global_{b}_f{{f}}.npy")
CROP = probs(f"{K}/04_lesion_bench/output/probs_crop_convnextv2_t_f{{f}}.npy")
Y = {f: df[df.fold_P1 == f].label.values for f in range(5)}
STEM = {f: df[df.fold_P1 == f].stem.values for f in range(5)}
for f in range(5):
    for m in P: assert len(P[m][f]) == len(Y[f]), (m, f)

def fold_scores(pf):
    return np.array([f1_score(Y[f], pf[f].argmax(1), average="macro") for f in range(5)])

def pooled(pf):
    y = np.concatenate([Y[f] for f in range(5)]); p = np.concatenate([pf[f].argmax(1) for f in range(5)])
    return y, p

def mcnemar(pa, pb):
    y, a = pooled(pa); _, b = pooled(pb)
    n01 = int(((a == y) & (b != y)).sum()); n10 = int(((a != y) & (b == y)).sum())
    chi = (abs(n01 - n10) - 1) ** 2 / max(n01 + n10, 1)
    return n01, n10, float(stats.chi2.sf(chi, 1))

out = {}
# ------------------------------------------------------------- 1. backbone table
ref = fold_scores(P["convnextv2_t"]); rows = []
for m, pf in P.items():
    s = fold_scores(pf); y, p = pooled(pf)
    r = dict(model=m, f1_mean=s.mean(), f1_sd=s.std(ddof=1), acc=accuracy_score(y, p), mcc=matthews_corrcoef(y, p))
    if m != "convnextv2_t":
        r["t_p"] = float(stats.ttest_rel(s, ref).pvalue)
        r["wilcoxon_p"] = float(stats.wilcoxon(s, ref).pvalue)
        r["mcnemar_n01_n10_p"] = mcnemar(P["convnextv2_t"], pf)
    rows.append(r)
T = pd.DataFrame(rows).sort_values("f1_mean", ascending=False)
ps = T.t_p.dropna().sort_values()                        # Holm on paired t-test p-values
holm = {i: min(1.0, max((len(ps) - k) * ps.iloc[k] for k in range(j + 1))) for j, i in enumerate(ps.index)}
T["t_p_holm"] = T.index.map(holm)
print("BACKBONES (P1, 224 px, 5 folds)\n", T.round(4).to_string(index=False))
out["backbones"] = T.to_dict("records")

# ------------------------------------------------------------- 2. global + crop late fusion (nested weight choice)
def fuse(pa, pb, w): return {f: (1 - w) * pa[f] + w * pb[f] for f in range(5)}
W = np.linspace(0, 1, 21); fused = {}
for f in range(5):
    others = [g for g in range(5) if g != f]
    best_w = max(W, key=lambda w: np.mean([f1_score(Y[g], ((1 - w) * P["convnextv2_t"][g] + w * CROP[g]).argmax(1), average="macro") for g in others]))
    fused[f] = (1 - best_w) * P["convnextv2_t"][f] + best_w * CROP[f]
    out.setdefault("fusion_w", []).append(float(best_w))
s_crop, s_fuse = fold_scores(CROP), fold_scores(fused)
print(f"\nCROP ORACLE  macroF1 {s_crop.mean():.4f} +- {s_crop.std(ddof=1):.4f}")
print(f"GLOBAL+CROP  macroF1 {s_fuse.mean():.4f} +- {s_fuse.std(ddof=1):.4f}  (w per fold {out['fusion_w']})  "
      f"paired t p={stats.ttest_rel(s_fuse, ref).pvalue:.4f}  McNemar {mcnemar(P['convnextv2_t'], fused)}")
yf, pfz = pooled(fused); yg, pg = pooled(P["convnextv2_t"])
print("per-class F1 global:", f1_score(yg, pg, average=None).round(3), "\nper-class F1 fused: ", f1_score(yf, pfz, average=None).round(3))
out["crop"] = dict(f1=s_crop.tolist()); out["fusion"] = dict(f1=s_fuse.tolist())

# ------------------------------------------------------------- 3. ensembles of global backbones (mean prob)
ens = []
names = [m for m in P if m not in ("mobilenetv3_l", "effnet_b0")]
for k in (2, 3, len(names)):
    for combo in itertools.combinations(names, k):
        pf = {f: np.mean([P[m][f] for m in combo], 0) for f in range(5)}
        s = fold_scores(pf); ens.append((s.mean(), s.std(ddof=1), combo))
ens.sort(reverse=True)
print("\nTOP ENSEMBLES"); [print(f"  {m:.4f} +- {sd:.4f}  {'+'.join(c)}") for m, sd, c in ens[:5]]
out["ensembles_top"] = [dict(f1=m, sd=sd, models=c) for m, sd, c in ens[:5]]

# ------------------------------------------------------------- 4. confident learning (Northcutt et al. 2021)
best = ens[0][2]
pf = {f: np.mean([P[m][f] for m in best], 0) for f in range(5)}
Pall = np.concatenate([pf[f] for f in range(5)]); yall = np.concatenate([Y[f] for f in range(5)])
stems = np.concatenate([STEM[f] for f in range(5)])
thr = np.array([Pall[yall == c, c].mean() for c in range(6)])          # per-class self-confidence threshold
above = Pall >= thr
pred_conf = np.where(above.any(1), np.where(above, Pall, -1).argmax(1), -1)
issue = (pred_conf >= 0) & (pred_conf != yall) & (Pall[np.arange(len(yall)), yall] < thr[yall])
C = pd.crosstab(pd.Series(yall[issue], name="given").map(dict(enumerate(CLASSES))),
                pd.Series(pred_conf[issue], name="likely").map(dict(enumerate(CLASSES))))
print(f"\nCONFIDENT LEARNING: {issue.sum()} / {len(yall)} ({issue.mean():.1%}) suspected label issues\n", C.to_string())
cand = pd.DataFrame(dict(stem=stems[issue], given=np.array(CLASSES)[yall[issue]], likely=np.array(CLASSES)[pred_conf[issue]],
                         p_given=Pall[issue, yall[issue]].round(4), p_likely=Pall[issue].max(1).round(4))).sort_values("p_given")
cand.to_csv(f"{HERE}/label_noise_candidates.csv", index=False)
cc = f"{K}/01_audit_folds/output/cross_class_near_duplicates.csv"
if os.path.exists(cc):
    x = pd.read_csv(cc)
    cc_stems = set(x.a_path.map(lambda p: os.path.splitext(os.path.basename(p))[0].lower())) | \
               set(x.b_path.map(lambda p: os.path.splitext(os.path.basename(p))[0].lower()))
    hit = cand.stem.isin(cc_stems).sum()
    print(f"cross-class near-duplicate images: {len(cc_stems)}, of which flagged by CL: {hit}")
    out["cl_cross_dup_overlap"] = int(hit)
out["cl"] = dict(n_issues=int(issue.sum()), rate=float(issue.mean()), matrix=C.to_dict())

# ------------------------------------------------------------- 5. ceiling estimate after removing suspected noise
keep = ~issue
for nm, pp in [("convnextv2_t", P["convnextv2_t"]), ("best_ensemble", pf)]:
    pa = np.concatenate([pp[f] for f in range(5)]).argmax(1)
    print(f"{nm}: macroF1 all {f1_score(yall, pa, average='macro'):.4f} | excluding CL-flagged {f1_score(yall[keep], pa[keep], average='macro'):.4f}")
json.dump(out, open(f"{HERE}/analysis_results.json", "w"), indent=1, default=str)

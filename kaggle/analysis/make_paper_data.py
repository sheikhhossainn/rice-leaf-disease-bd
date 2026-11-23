"""Export every number used by the paper's figures to small CSV files (paper/figures/data/*.csv).

The figures in paper/figures/tikz/*.tex are pgfplots plots that read these CSVs, so a figure can be edited
(values, colours, labels) directly in LaTeX / Overleaf without re-running any notebook.

Inputs: the local copies of the Kaggle kernel outputs (kaggle/<kernel>/output) and the kernel-11 out-of-fold
probabilities (runs/*.npz, downloaded with `kaggle kernels output shahiismyname/rld-11-models --file-pattern "\\.npz$"`).

Usage (from the kaggle/ folder):  python analysis/make_paper_data.py <folder containing runs/*.npz>
"""
import sys, os, glob, json
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, average_precision_score, confusion_matrix

K = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(K, "..", "paper", "figures", "data"); os.makedirs(OUT, exist_ok=True)
NPZ = sys.argv[1]
CLASSES = ["Healthy", "Blast", "Brown Spot", "Leaf Smut", "Rice Tungro", "Sheath Blight"]
SHORT = ["Healthy", "Blast", "BrownSpot", "LeafSmut", "Tungro", "ShBlight"]
J = lambda p: json.load(open(os.path.join(K, p)))
def save(df, name): df.to_csv(os.path.join(OUT, name), index=False, float_format="%.4f"); print("wrote", name, df.shape)
NUM = {}                                                  # numbers quoted in the text, checked in review

# ------------------------------------------------------------------ dataset / audit (kernels 01, 07, 10)
A = J("01_audit_folds/output/audit_stats.json")
df = pd.read_csv(os.path.join(K, "01_audit_folds/output/folds.csv"))
y = df.label.values
dv = A["device_by_class"]
save(pd.DataFrame([dict(cls=SHORT[i], img=dv["conv_IMG"][c], date=dv["conv_DATE"][c], other=dv["other"][c],
                        total=A["class_counts"][c]) for i, c in enumerate(CLASSES)]), "class_device.csv")

gs = df.group_id.value_counts()
bins = [(1, 1, "1"), (2, 2, "2"), (3, 5, "3--5"), (6, 10, "6--10"), (11, 20, "11--20"), (21, 50, "21--50"), (51, 1000, "51--101")]
save(pd.DataFrame([dict(bin=l, groups=int(((gs >= a) & (gs <= b)).sum()), images=int(gs[(gs >= a) & (gs <= b)].sum()))
                   for a, b, l in bins]), "group_sizes.csv")

bx = pd.read_csv(os.path.join(K, "10_preprocessing/output/boxes_v2_remapped.csv"))
side = np.sqrt(bx.w * bx.h) * 1024                       # geometric-mean side at 1024 px (same rule as kernel 01)
sizes = [96, 128, 160, 224, 288, 320, 384, 512, 768, 1024]
save(pd.DataFrame([dict(size=s, share_ge8=float((side * s / 1024 >= 8).mean())) for s in sizes]), "box_survival.csv")
q = pd.DataFrame({"cls": bx.cls, "side": side}).groupby("cls").side.quantile([.25, .5, .75]).unstack()
order = ["Blast", "Brown Spot", "Leaf Smut", "Rice Tungro", "Sheath Blight"]
save(pd.DataFrame([dict(cls=SHORT[CLASSES.index(c)], q1=q.loc[c, .25], med=q.loc[c, .5], q3=q.loc[c, .75],
                        n=int((bx.cls == c).sum())) for c in order]), "box_sizes.csv")
NUM["share_lt8_224"] = float((side * 224 / 1024 < 8).mean()); NUM["share_lt8_384"] = float((side * 384 / 1024 < 8).mean())

E = J("07_eda/output/eda_summary.json")
sc = pd.DataFrame(E["shortcut"])
ab = pd.read_csv(os.path.join(K, "12_ablation/output/ablation_results.csv")).set_index("condition")
rows = [dict(feat="ConvNeXtV2-T", split=s, f1=ab.loc[c, "macro_f1"], lo=ab.loc[c, "ci_lo"], hi=ab.loc[c, "ci_hi"])
        for s, c in [("P0", "random split (P0)"), ("P1", "baseline")]]
rows += [dict(feat=r.features, split=r.split, f1=r.macro_f1, lo=r.ci_lo, hi=r.ci_hi) for r in sc.itertuples()]
L = pd.DataFrame(rows)
wide = L.pivot(index="feat", columns="split")
wide.columns = [f"{a}_{b}" for a, b in wide.columns]
wide = wide.reindex(["metadata only", "image statistics", "ConvNeXtV2-T"]).reset_index()
wide["label"] = ["Metadata", "Image statistics", "ConvNeXtV2-T"]
for s in ("P0", "P1"): wide[f"em_{s}"] = wide[f"f1_{s}"] - wide[f"lo_{s}"]; wide[f"ep_{s}"] = wide[f"hi_{s}"] - wide[f"f1_{s}"]
save(wide, "leakage.csv"); NUM["chance_f1"] = E["chance_f1"]

# ------------------------------------------------------------------ benchmark (kernel 11)
R = pd.read_csv(os.path.join(K, "11_models/output/model_results.csv"))
V = pd.read_csv(os.path.join(K, "11_models/output/model_vs_best.csv")).set_index("model")
C = pd.read_csv(os.path.join(K, "11_models/output/model_calibration.csv")).set_index("model")
R["delta"] = [V.delta.get(m, 0.0) for m in R.model]; R["d_lo"] = [V.ci_lo.get(m, 0.0) for m in R.model]
R["d_hi"] = [V.ci_hi.get(m, 0.0) for m in R.model]; R["p_holm"] = [V.p_holm.get(m, np.nan) for m in R.model]
R["ece"] = C.ece.reindex(R.model).values; R["brier"] = C.brier.reindex(R.model).values
R["em"] = R.macro_f1 - R.ci_lo; R["ep"] = R.ci_hi - R.macro_f1
R["rank"] = np.arange(len(R), 0, -1)                    # y position for horizontal bars (best on top)
R["anchor"] = R.model.map({"ConvNeXtV2-T": "south", "Swin-T": "north", "DINOv2 ViT-S": "south west", "ResNet-50": "north west",
                           "EfficientNetV2-S": "west", "EfficientNet-B0": "south", "MobileNetV3-L": "north"})  # scatter label side
save(R, "benchmark.csv")

# per-class metrics and confusion matrix from the kernel-11 out-of-fold probabilities
PROB = {}
for m in R.model:
    P = np.zeros((len(df), 6))
    for f in sorted(glob.glob(os.path.join(NPZ, "**", f"{m.replace(' ', '_')}_f[0-4].npz"), recursive=True)):
        z = np.load(f); P[z["te"]] = z["prob"]
    assert (P.sum(1) > 0).all(), m
    PROB[m] = P
    chk = f1_score(y, P.argmax(1), average="macro")
    assert abs(chk - R.set_index("model").macro_f1[m]) < 1e-6, (m, chk)
print("pooled macro-F1 from npz reproduces model_results.csv for all models")
pc = pd.DataFrame({m: f1_score(y, PROB[m].argmax(1), average=None, labels=range(6)) for m in R.model}, index=SHORT).T
pc.index.name = "model"; save(pc.reset_index(), "perclass_f1_models.csv")
long = [dict(model=m, mi=i, cls=SHORT[c], ci=c, f1=pc.loc[m, SHORT[c]]) for i, m in enumerate(R.model) for c in range(6)]
save(pd.DataFrame(long), "perclass_f1_long.csv")

best = R.model.iat[0]; Pb = PROB[best]; pb = Pb.argmax(1)
Y1 = np.eye(6)[y]
save(pd.DataFrame(dict(cls=CLASSES, precision=precision_score(y, pb, average=None), recall=recall_score(y, pb, average=None),
                       f1=f1_score(y, pb, average=None), auc=[roc_auc_score(Y1[:, c], Pb[:, c]) for c in range(6)],
                       ap=[average_precision_score(Y1[:, c], Pb[:, c]) for c in range(6)], support=np.bincount(y))),
     "classwise_best.csv")
CM = confusion_matrix(y, pb); CMn = CM / CM.sum(1, keepdims=True)
save(pd.DataFrame([dict(x=j, y=i, rate=CMn[i, j], count=int(CM[i, j])) for i in range(6) for j in range(6)]), "confusion_best.csv")
NUM["blast_to"] = {SHORT[j]: CMn[1, j] for j in range(6)}; NUM["smut_to"] = {SHORT[j]: CMn[3, j] for j in range(6)}

H = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(K, "11_models/output/runs/*_hist.csv"))])
cur = H.groupby(["model", "epoch"]).val_f1.agg(["mean", "min", "max"]).reset_index()
wide = cur.pivot(index="epoch", columns="model", values="mean"); wide.columns = [c.replace(" ", "").replace("-", "") for c in wide.columns]
save(wide.reset_index(), "curves_valf1.csv")

# ------------------------------------------------------------------ seeds (kernel 13): pooled macro-F1 per seed
S = J("13_robustness/output/robustness_summary.json")
seed0 = R.set_index("model").macro_f1
ss = {r["model"]: r for r in S["seed_summary"]}
pw = {(r["a"], r["b"]): r for r in S["pairwise"]}
# seeds 1, 2 recovered from the stored per-seed paired differences (exact): F1_s(B) = F1_s(A) - delta_s
cnx = [seed0["ConvNeXtV2-T"]]
res_ = [seed0["ResNet-50"]] + [None, None]; swn = [seed0["Swin-T"]] + [None, None]
tot = 3 * ss["ConvNeXtV2-T"]["mean"] - cnx[0]
# solve ConvNeXt seeds from Swin/ResNet consistency: c_s - w_s = d_cw[s], c_s - r_s = d_cr[s], w_s - r_s = d_wr[s]
d_cw = pw[("ConvNeXtV2-T", "Swin-T")]["per_seed"]; d_cr = pw[("ConvNeXtV2-T", "ResNet-50")]["per_seed"]
sw_tot = 3 * ss["Swin-T"]["mean"]
# c1 + c2 = tot ; (c1 - d_cw1) + (c2 - d_cw2) = sw_tot - w0  -> consistent; use min/max to identify
c_pair = sorted([ss["ConvNeXtV2-T"]["min"], tot - ss["ConvNeXtV2-T"]["min"]])
c1 = next(c for c in c_pair if abs((c - d_cw[1]) - ss["Swin-T"]["max"]) < 1e-6 or abs((c - d_cw[1]) - ss["Swin-T"]["min"]) < 1e-6)
c2 = tot - c1
cnx = [cnx[0], c1, c2]; swn = [cnx[s] - d_cw[s] for s in range(3)]; res_ = [cnx[s] - d_cr[s] for s in range(3)]
for name, v in [("ConvNeXtV2-T", cnx), ("Swin-T", swn), ("ResNet-50", res_)]:
    assert abs(np.mean(v) - ss[name]["mean"]) < 1e-6 and abs(min(v) - ss[name]["min"]) < 1e-6, name
seeds = pd.DataFrame([dict(model=m, mi=i, seed=s, f1=v[s]) for i, (m, v) in enumerate(
    [("ConvNeXtV2-T", cnx), ("Swin-T", swn), ("ResNet-50", res_)]) for s in range(3)])
save(seeds, "seeds.csv")
an = pd.read_csv(os.path.join(K, "13_robustness/output/seed_anova.csv")).rename(columns={"Unnamed: 0": "source"})
an["label"] = an.source.str.replace("C(", "", regex=False).str.replace(")", "", regex=False).str.capitalize()
save(an, "seed_anova.csv")
save(pd.read_csv(os.path.join(K, "13_robustness/output/label_noise_rescore.csv")), "label_noise.csv")

# ------------------------------------------------------------------ ablation (kernel 12)
ab = ab.reset_index()
ab["label"] = ab.condition.map({"baseline": "Baseline", "random split (P0)": "Random split (P0)", "no augmentation": "No augmentation",
                               "320 px": "Input 320 px", "128 px": "Input 128 px"})
ab = ab[ab.condition != "baseline"].copy(); ab["pos"] = np.arange(len(ab), 0, -1)
ab["em"] = ab.delta - ab.d_lo; ab["ep"] = ab.d_hi - ab.delta
save(ab, "ablation.csv")

# ------------------------------------------------------------------ domain shift (kernel 14)
D = J("14_domain_shift/output/shift_summary.json")
ps = pd.DataFrame(D["paired_shift"])
w = ps.pivot(index="model", columns="shift", values=["f1_in", "f1_shift", "drop", "d_lo", "d_hi"])
w.columns = [f"{a}_{b}" for a, b in w.columns]
w = w.reindex(["ConvNeXtV2-T", "Swin-T", "ResNet-50", "DINOv2 ViT-S"]).reset_index()
save(w, "shift_paired.csv")
ex = pd.DataFrame(D["external"])
ew = ex.pivot(index="dataset", columns="model", values="f1_external")
ew.columns = [c.replace(" ", "").replace("-", "") for c in ew.columns]
meta = ex.groupby("dataset").agg(n=("n", "first"), chance=("chance", "first"), classes=("classes", "first"))
ew = ew.join(meta).reindex(["Dhan-Shomadhan field", "Dhan-Shomadhan white bg", "UCI rice leaf", "Rice Diseases (VN)"])
ew["label"] = ["DS field", "DS white bg", "UCI", "RDID"]; ew["classes"] = ew.classes.str.replace(", ", "/")
save(ew.reset_index(), "external.csv")
save(ex, "external_long.csv")
pcs = pd.read_csv(os.path.join(K, "14_domain_shift/output/shift_per_class.csv")).rename(columns={"Unnamed: 0": "run"})
save(pd.DataFrame([dict(x=j, y=i, run=r.run, cls=c, drop=getattr(r, c)) for i, r in enumerate(pcs.itertuples())
                   for j, c in enumerate(SHORT)]), "shift_per_class_long.csv")
dd = D["device_decomposition"]
save(pd.DataFrame([dict(part=k, value=v["value"], lo=v["ci_lo"], hi=v["ci_hi"]) for k, v in dd.items()]), "device_decomposition.csv")

# ------------------------------------------------------------------ box guidance (kernel 15) and lesion crops (kernels 05, 06, 08)
B = J("15_box_guided/output/box_summary.json")
pg = pd.read_csv(os.path.join(K, "15_box_guided/output/box_pointing_by_class.csv")).rename(columns={"Unnamed: 0": "cls"})
pg.columns = ["cls", "cam_ctl", "cam_box", "head", "chance"]; save(pg, "pointing_by_class.csv")
dv = B["device_did"]
save(pd.DataFrame([dict(seed=s, control=dv["control"]["per_seed"][s], box=dv["box-guided"]["per_seed"][s],
                        diff=dv["difference (box - control)"]["per_seed"][s]) for s in range(3)]), "box_p3_seeds.csv")
save(pd.DataFrame(B["tests"]), "box_tests.csv")
fu = J("08_stats/output_v3/stats_summary.json")["fusion"]
save(pd.DataFrame(fu), "fusion.csv")

json.dump(NUM, open(os.path.join(OUT, "numbers_extra.json"), "w"), indent=1, default=float)
print(json.dumps(NUM, indent=1, default=float))

# %% [markdown]
# # 09b - XAI follow-up checks (runs locally on the downloaded 09 outputs, CPU, ~1 min)
# Three extra checks that make the 09 conclusions safer:
# 1. **Placebo for the leakage test.** Are images from multi-image groups just easier? Under the grouped
#    split (P1) a group never crosses train/test, so any gap there is "easiness", not leakage.
#    Leakage effect = gap under P0 minus gap under P1 (difference-in-differences).
# 2. **Background use, the fair test.** Wrong vs correct predictions: border share of Grad-CAM.
# 3. **Holm correction** across every p-value in the XAI table.
# All CIs and p-values: group bootstrap (resample whole groups), B = 2000. Scope: fold 0, one seed.

# %%
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style="whitegrid", font_scale=1.1)
OUT = "09_xai/output"
R = pd.read_csv(f"{OUT}/xai_per_image.csv")
df = pd.read_csv("01_audit_folds/output/folds.csv")
size = df.group_id.value_counts()
R["multi"] = R.group_id.map(size) > 1          # image belongs to a burst / near-duplicate group
rng = np.random.default_rng(0)
B = 2000
NAMES = {"convnext_P1": "ConvNeXtV2-T", "swin_P1": "Swin-T", "effb0_P1": "EfficientNet-B0"}

def gboot(d, stat):
    """Bootstrap distribution of stat(d) resampling whole groups."""
    g = d.groupby("group_id").indices
    keys = np.array(list(g))
    out = []
    for _ in range(B):
        idx = np.concatenate([g[k] for k in rng.choice(keys, len(keys))])
        out.append(stat(d.iloc[idx]))
    return np.array(out)

def summ(boot, obs):
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return dict(value=obs, ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5), p_boot=max(p, 1 / B))

gap = lambda s: s[s.multi].correct.mean() - s[~s.multi].correct.mean()

# %% [markdown]
# ## 1. Placebo: accuracy gap (multi-image group minus singleton) under P0 and P1

# %%
P0, P1 = R[R.run == "convnext_P0"], R[R.run == "convnext_P1"]
b0, b1 = gboot(P0, gap), gboot(P1, gap)
G0, G1 = summ(b0, gap(P0)), summ(b1, gap(P1))
DID = summ(b0 - b1, gap(P0) - gap(P1))   # independent test sets, so independent bootstraps
print("P0 gap", G0, "\nP1 gap (placebo)", G1, "\nDiD", DID)

fig, ax = plt.subplots(figsize=(7, 4))
for i, (k, v, c) in enumerate([("random split (P0)\nleak possible", G0, "firebrick"),
                               ("grouped split (P1)\nplacebo: no leak", G1, "grey"),
                               ("difference\n= leakage effect", DID, "navy")]):
    ax.bar(i, v["value"], color=c, yerr=[[v["value"] - v["ci_lo"]], [v["ci_hi"] - v["value"]]], capsize=6)
    ax.text(i, v["ci_hi"] + 0.01, f"{v['value']:+.3f}\np={v['p_boot']:.3f}", ha="center", fontsize=9)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(range(3)); ax.set_xticklabels([t.split("\n")[0] + "\n" + t.split("\n")[1] for t in
                                             ["random split (P0)\nleak possible", "grouped split (P1)\nplacebo: no leak", "difference\n= leakage effect"]])
ax.set(ylim=(-0.03, 0.30), ylabel="accuracy gap: multi-group - singleton", title="Leakage test with placebo (ConvNeXtV2-T, fold 0)")
fig.tight_layout(); fig.savefig(f"{OUT}/figs/xai_leakage_placebo.png", dpi=150)

# %% [markdown]
# ## 2. Background use: border share of Grad-CAM, wrong minus correct

# %%
BORDER = {}
for run, name in NAMES.items():
    d = R[R.run == run]
    f = lambda s: s[~s.correct].border_energy.mean() - s[s.correct].border_energy.mean()
    BORDER[name] = summ(gboot(d, f), f(d))
    print(name, BORDER[name])

fig, ax = plt.subplots(figsize=(7, 4))
for i, (k, v) in enumerate(BORDER.items()):
    ax.errorbar(i, v["value"], yerr=[[v["value"] - v["ci_lo"]], [v["ci_hi"] - v["value"]]], fmt="o", capsize=6, color="firebrick")
    ax.text(i + 0.08, v["value"], f"{v['value']:+.3f}\np={v['p_boot']:.3f}", fontsize=9, va="center")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(range(3)); ax.set_xticklabels(BORDER.keys()); ax.set_xlim(-0.5, 2.7)
ax.set(ylabel="border share: wrong - correct (95% CI)", title="Do wrong predictions look more at the background?")
fig.tight_layout(); fig.savefig(f"{OUT}/figs/xai_border_wrong_vs_correct.png", dpi=150)

# %% [markdown]
# ## 3. Updated test table with Holm-adjusted p-values

# %%
T = pd.read_csv(f"{OUT}/xai_tests.csv")
T["question"] = T.question.replace({"does the better model look at lesions more?":
                                    "do models differ in lesion focus? (architecture-dependent, not an accuracy ranking)"})
T["test"] = T.test.str.replace("has near-copy", "same group (pHash / <=10 s burst) in training").str.replace(
    "no near-copy", "no same-group image in training")
extra = [dict(question="random split inflates? (placebo)", test="accuracy gap multi-group - singleton, P1 test set (placebo)", **G1),
         dict(question="random split inflates? (placebo)", test="difference-in-differences P0 gap - P1 gap (leakage effect)", **DID)]
extra += [dict(question="does the model use the background?", test=f"border share wrong - correct, {k}", **v) for k, v in BORDER.items()]
T = pd.concat([T, pd.DataFrame(extra)], ignore_index=True)
# Holm
p = T.p_boot.values; order = np.argsort(p); m = len(p); adj = np.empty(m); run_max = 0
for r, i in enumerate(order):
    run_max = max(run_max, min(1, (m - r) * p[i])); adj[i] = run_max
T["p_holm"] = adj
T.to_csv(f"{OUT}/xai_tests_final.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 70)
print(T[["test", "value", "ci_lo", "ci_hi", "p_boot", "p_holm"]].round(4).to_string())
json.dump(dict(placebo_P1=G1, gap_P0=G0, did=DID, border_wrong_minus_correct=BORDER),
          open(f"{OUT}/xai_followup.json", "w"), indent=1, default=float)

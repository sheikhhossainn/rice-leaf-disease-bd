# %% [markdown]
# # RLD 07: Exploratory data analysis of RiceLeafDiseaseBD (v2)
#
# **Goal.** Understand the data before modelling, and find every property that can make a model look better
# (or worse) than it really is. Each section ends with a short *finding* and the decision it leads to.
#
# | # | Section | Question |
# |---|---------|----------|
# | 1 | Load | what files do we have? |
# | 2 | Inventory | resolution, file size, format, unreadable files |
# | 3 | Class balance | is the data balanced? |
# | 4 | Samples | what do the classes look like? |
# | 5 | Annotation integrity | do the lesion boxes match the class folders? |
# | 6 | Lesion boxes | how many, how small, where? |
# | 7 | Image statistics | do classes differ in colour / brightness / sharpness? |
# | 8 | Mean images and colour | is there a colour signature per class? |
# | 9 | Outliers | dark, blurry or unusual images |
# | 10 | Separability | can simple features separate classes? |
# | 11 | Capture confounds | is class tied to date, device or orientation? |
# | 12 | Near-duplicates | burst photography and data leakage |
# | 13 | Shortcut baselines | can a class be guessed without lesions? |
# | 14 | Summary | all tests + preprocessing decisions |
#
# **Statistics used.** Chi-square with Cramér's V (categorical), Kruskal-Wallis with epsilon-squared (numeric
# across classes), pairwise Mann-Whitney with Holm correction and Cliff's delta (post-hoc), silhouette score
# (separability), group bootstrap 95% CIs (macro-F1). Burst photos are not independent, so numeric tests use
# **one value per near-duplicate group** (group mean). With ~10k images almost everything is "significant", so
# we interpret the **effect size**: eps2 0.01 small / 0.06 medium / 0.14 large; |Cliff's delta| 0.15 small /
# 0.33 medium / 0.47 large; Cramér's V 0.1 small / 0.3 medium / 0.5 large.

# %%
import os, glob, json, warnings, itertools
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, ndimage
from PIL import Image, ImageOps, ImageDraw
from concurrent.futures import ThreadPoolExecutor
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
OUT = "/kaggle/working"
FIG = f"{OUT}/figs"; os.makedirs(FIG, exist_ok=True)
CLASSES = ["Healthy", "Blast", "Brown Spot", "Leaf Smut", "Rice Tungro", "Sheath Blight"]
PALETTE = dict(zip(CLASSES, sns.color_palette("tab10", 6)))
TESTS = []          # every statistical test is appended here and saved at the end
DECISIONS = []      # finding -> preprocessing / evaluation decision

def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{FIG}/{name}.png", dpi=150); fig.savefig(f"{FIG}/{name}.pdf"); plt.show()

def find(pattern):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    assert hits, f"input file not found: {pattern}"
    return hits[0]

def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (len(p) - r) * p[i])); adj[i] = run
    return adj

def cliffs_delta(a, b):
    """P(a > b) - P(a < b): effect size for two groups, robust to outliers."""
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).mean(); lt = (a[:, None] < b[None, :]).mean()
    return gt - lt

def kruskal_eps2(groups):
    H, p = stats.kruskal(*groups)
    n, k = sum(len(g) for g in groups), len(groups)
    return H, p, (H - k + 1) / (n - k)

# %% [markdown]
# ## 1. Load the image list, folds and lesion boxes
# `folds.csv` (kernel 01) gives one row per image with its near-duplicate group; `boxes_v2_remapped.csv`
# (kernel 03) gives the lesion boxes with class IDs repaired from the class folder (the v2 release has a class-ID bug,
# see section 5).

# %%
df = pd.read_csv(find("folds.csv"))
boxes = pd.read_csv(find("boxes_v2_remapped.csv"))

def norm_class(s):
    s = s.lower().replace("_", " ").strip()
    return next((c for c in CLASSES if s == c.lower()), None)

# map (class, file stem) -> image path in the dataset (skip the annotated/visualisation copies)
paths = {}
for p in glob.glob("/kaggle/input/**/*.*", recursive=True):
    if "rld-0" in p or not p.lower().endswith((".jpg", ".jpeg", ".png")): continue
    if any("visual" in q.lower() or q.lower().startswith("annotated images") for q in p.split(os.sep)): continue
    c = norm_class(os.path.basename(os.path.dirname(p)))
    if c: paths[(c, os.path.splitext(os.path.basename(p))[0].lower().replace(" ", "_"))] = p
df["img"] = [paths.get((c, s)) for c, s in zip(df.cls, df.stem)]
assert df.img.notna().all(), "some images not found"

nbox = boxes.groupby(["cls", "stem"]).size()
df["n_boxes"] = [nbox.get((c, s), 0) for c, s in zip(df.cls, df.stem)]
boxes["side_px"] = boxes[["w", "h"]].max(axis=1) * 1024          # box side in the 1024x1024 image
print(f"images {len(df)}, near-duplicate groups {df.group_id.nunique()}, lesion boxes {len(boxes)}")
df.head(3)

# %% [markdown]
# ## 2. Dataset inventory: resolution, file size, format, unreadable files
# The released images are 1024 x 1024. The metadata sheet keeps the **original** phone resolution. File size is
# checked too: if one class is saved with stronger JPEG compression, a network can learn compression artefacts.

# %%
def inspect(path):
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            ok, w, h, fmt = True, im.width, im.height, im.format
            orient = im.getexif().get(274, 1)                     # EXIF orientation tag
    except Exception:
        ok, w, h, fmt, orient = False, 0, 0, "unreadable", 0
    return dict(readable=ok, width=w, height=h, format=fmt, exif_orient=orient, file_kb=os.path.getsize(path) / 1024)

with ThreadPoolExecutor(8) as ex:
    INV = pd.DataFrame(list(ex.map(inspect, df.img)))
df = pd.concat([df, INV], axis=1)
print("unreadable files:", (~df.readable).sum())
print("released size(s):", df.groupby(["width", "height"]).size().to_dict())
print("formats:", df.format.value_counts().to_dict(), "| EXIF rotation tag != 1:", (df.exif_orient > 1).sum())

gm_kb = df.groupby(["group_id", "cls"]).file_kb.mean().reset_index()
H, p, eps2_kb = kruskal_eps2([gm_kb[gm_kb.cls == c].file_kb for c in CLASSES])
TESTS.append(dict(test="JPEG file size by class (Kruskal-Wallis, group means)", stat=H, p=p, effect=f"eps2={eps2_kb:.3f}"))

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
if "Original_Width_px" in df:
    res = df.groupby(["Original_Width_px", "Original_Height_px"]).size().sort_values(ascending=False).head(8)
    axes[0].barh([f"{int(w)}x{int(h)}" for w, h in res.index], res.values, color="slategray")
    axes[0].invert_yaxis(); axes[0].set(title="Original phone resolution (top 8)", xlabel="images")
sns.boxplot(data=df, x="cls", y="file_kb", order=CLASSES, palette=PALETTE, ax=axes[1], showfliers=False)
axes[1].set(title=f"JPEG file size (eps2 = {eps2_kb:.2f})", xlabel="", ylabel="kB"); axes[1].tick_params(axis="x", rotation=30)
ct = pd.crosstab(df.cls, df.orient).reindex(CLASSES)
ct.plot.bar(stacked=True, ax=axes[2], color=["#4c72b0", "#dd8452"])
axes[2].set(title="Original orientation per class", xlabel="", ylabel="images"); axes[2].tick_params(axis="x", rotation=30)
save(fig, "eda_inventory")
n_bad, sizes_ = int((~df.readable).sum()), df.groupby(["width", "height"]).size()
print(f"Finding: {n_bad} unreadable files; released sizes {sizes_.to_dict()}; file size by class eps2 = {eps2_kb:.2f}.")
DECISIONS.append((f"{n_bad} unreadable, {len(sizes_)} released size(s)", "resize once to a fixed cache size; no cleaning step needed"))
DECISIONS.append((f"file size differs by class (eps2 {eps2_kb:.2f})", "re-encode every image the same way in the cache"))

# %% [markdown]
# ## 3. Class balance

# %%
counts = df.cls.value_counts().reindex(CLASSES)
chi2, p = stats.chisquare(counts)
TESTS.append(dict(test="class counts vs uniform (chi-square GOF)", stat=chi2, p=p,
                  effect=f"imbalance ratio {counts.max() / counts.min():.2f}"))
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.bar(CLASSES, counts, color=[PALETTE[c] for c in CLASSES])
for i, v in enumerate(counts): ax.text(i, v + 20, f"{v}\n({v / len(df):.1%})", ha="center", fontsize=8)
ax.set_ylabel("images"); ax.set_ylim(0, counts.max() * 1.2)
ax.set_title(f"Class distribution (largest/smallest = {counts.max() / counts.min():.1f}x)")
plt.xticks(rotation=20); save(fig, "eda_class_distribution")
print(f"Finding: chi-square = {chi2:.0f}, p = {p:.1e}; imbalance ratio {counts.max() / counts.min():.1f}.")
DECISIONS.append((f"classes imbalanced ({counts.max() / counts.min():.1f}x)", "report macro-F1 / MCC, stratify folds by class"))

# %% [markdown]
# ## 4. What the images look like (with lesion boxes)
# Four random images per class. Red rectangles are the dataset's lesion boxes.

# %%
fig, axes = plt.subplots(len(CLASSES), 4, figsize=(10, 15))
for i, c in enumerate(CLASSES):
    for j, r in enumerate(df[df.cls == c].sample(4, random_state=1).itertuples()):
        im = ImageOps.exif_transpose(Image.open(r.img)).convert("RGB").resize((512, 512))
        d = ImageDraw.Draw(im)
        for b in boxes[(boxes.cls == c) & (boxes.stem == r.stem)].itertuples():
            d.rectangle([(b.xc - b.w / 2) * 512, (b.yc - b.h / 2) * 512, (b.xc + b.w / 2) * 512, (b.yc + b.h / 2) * 512],
                        outline="red", width=2)
        axes[i, j].imshow(im); axes[i, j].axis("off")
        axes[i, j].set_title(f"{c} ({r.n_boxes} boxes)" if j == 0 else f"{r.n_boxes} boxes", fontsize=9)
save(fig, "eda_sample_grid")
print("Finding: one leaf fills most of the frame, with a cluttered field background; lesions are small spots.")

# %% [markdown]
# ## 5. Annotation integrity: do the box class IDs match the class folders?
# Each YOLO box carries a class ID. In a clean release the ID would always agree with the folder the image is in.
# Left: original ID vs folder. Right: images per class with no box (Healthy should have none; diseased images
# should have at least one).

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
ct = pd.crosstab(boxes.orig_class_id, boxes.cls).reindex(columns=CLASSES[1:] + ["Healthy"], fill_value=0)
ct = ct.loc[:, (ct.sum() > 0)]
sns.heatmap(ct, annot=True, fmt="d", cmap="Reds", cbar=False, ax=axes[0], annot_kws=dict(size=8))
axes[0].set(title="Box class ID in the label file vs class folder", xlabel="class folder", ylabel="class ID in .txt")
axes[0].tick_params(axis="x", rotation=25)
purity = (ct.max(1).sum() / ct.values.sum())
no_box = df.assign(no_box=df.n_boxes == 0).groupby("cls").no_box.mean().reindex(CLASSES)
axes[1].bar(CLASSES, no_box, color=[PALETTE[c] for c in CLASSES])
for i, v in enumerate(no_box): axes[1].text(i, v + 0.01, f"{v:.1%}", ha="center", fontsize=8)
axes[1].set(title="Images without any lesion box", ylabel="share of images", ylim=(0, 1.1)); axes[1].tick_params(axis="x", rotation=25)
save(fig, "eda_annotation_integrity")
shared = [int(i) for i in ct.index if (ct.loc[i] > 0).sum() > 1]
print(f"Finding: {purity:.1%} of boxes carry the majority ID of their row; IDs used for more than one folder: {shared} "
      f"-> the IDs in v2 are not usable; the folder is the label.")
print("Diseased images without boxes:", int(((df.cls != 'Healthy') & (df.n_boxes == 0)).sum()),
      "| Healthy images with boxes:", int(((df.cls == 'Healthy') & (df.n_boxes > 0)).sum()))
DECISIONS.append(("box class IDs permuted in v2", "take the box class from the image folder (remap)"))

# %% [markdown]
# ## 6. Lesion boxes: how many and how small?

# %%
dis = df[df.cls != "Healthy"]
g = dis.groupby(["group_id", "cls"]).n_boxes.mean().reset_index()     # one value per group (independence)
H, p, eps2 = kruskal_eps2([g[g.cls == c].n_boxes for c in CLASSES[1:]])
TESTS.append(dict(test="boxes per image by class (Kruskal-Wallis, group means)", stat=H, p=p, effect=f"eps2={eps2:.3f}"))
gs_ = boxes.groupby("cls").side_px.median()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.boxplot(data=dis, x="cls", y="n_boxes", order=CLASSES[1:], palette=PALETTE, ax=axes[0], showfliers=False)
axes[0].set(title=f"Boxes per image (Kruskal p={p:.1e}, eps2={eps2:.2f})", xlabel="", ylabel="boxes")
axes[0].tick_params(axis="x", rotation=25)
sns.violinplot(data=boxes, x="cls", y="side_px", order=CLASSES[1:], palette=PALETTE, ax=axes[1], cut=0, log_scale=True)
for px, lab in [(1024 / 224 * 8, "8 px at 224"), (1024 / 384 * 8, "8 px at 384")]:
    axes[1].axhline(px, ls="--", c="k", lw=1); axes[1].text(4.6, px, lab, fontsize=8, va="bottom", ha="right")
axes[1].set(title="Lesion box side (px in 1024 image, log scale)", xlabel="", ylabel="box side (px)")
axes[1].tick_params(axis="x", rotation=25)
h = axes[2].hist2d(boxes.xc, boxes.yc, bins=32, cmap="magma"); axes[2].invert_yaxis()
axes[2].set(title="Where lesions are (box centres)", xlabel="x (relative)", ylabel="y (relative)")
plt.colorbar(h[3], ax=axes[2]); save(fig, "eda_boxes")

small = {s: (boxes.side_px * s / 1024 < 8).mean() for s in (224, 384, 512)}
print("median box side per class (px at 1024):", gs_.round(1).to_dict())
print("share of boxes smaller than 8 px after resizing:", {k: f"{v:.1%}" for k, v in small.items()})
print("Finding: lesions are small and concentrated near the image centre; many shrink below 8 px at 224 px.")
DECISIONS.append((f"{small[224]:.0%} of boxes < 8 px at 224 px", "test input resolution in the ablation (128 / 224 / 320)"))

# %% [markdown]
# ## 7. Image statistics per class
# Simple, lesion-independent statistics on a 256 px copy of every image: brightness, contrast, saturation,
# greenness, sharpness (log variance of the Laplacian) and grey-level entropy. If classes differ strongly here, a
# model can partly classify **without looking at lesions**. A 64 px thumbnail is kept for the mean images.

# %%
def image_stats(path):
    im = Image.open(path); im.draft("RGB", (256, 256))
    im = ImageOps.exif_transpose(im).convert("RGB").resize((256, 256))
    rgb = np.asarray(im, np.float32) / 255
    hsv = np.asarray(im.convert("HSV"), np.float32) / 255
    gray = rgb.mean(2)
    hue_hist = np.histogram(hsv[..., 0], bins=8, range=(0, 1))[0] / gray.size
    thumb = np.asarray(im.resize((64, 64)), np.uint8)
    return thumb, dict(brightness=gray.mean(), contrast=gray.std(), saturation=hsv[..., 1].mean(),
                       greenness=(rgb[..., 1] - (rgb[..., 0] + rgb[..., 2]) / 2).mean(),
                       sharpness=np.log10(ndimage.laplace(gray).var() + 1e-8),
                       entropy=stats.entropy(np.histogram(gray, 64, (0, 1))[0] + 1e-9),
                       **{f"hue{i}": v for i, v in enumerate(hue_hist)})

with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(image_stats, df.img))
THUMB = np.stack([r[0] for r in res])
S = pd.DataFrame([r[1] for r in res])
STAT_COLS = ["brightness", "contrast", "saturation", "greenness", "sharpness", "entropy"]
df = pd.concat([df, S], axis=1)
df[["cls", "stem", "group_id", "n_boxes"] + list(S.columns)].to_csv(f"{OUT}/image_stats.csv", index=False)

gm = df.groupby(["group_id", "cls"])[STAT_COLS].mean().reset_index()   # one value per group
EPS = {}
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.flat, STAT_COLS):
    H, p, eps2 = kruskal_eps2([gm[gm.cls == c][col] for c in CLASSES]); EPS[col] = eps2
    TESTS.append(dict(test=f"{col} by class (Kruskal-Wallis, group means)", stat=H, p=p, effect=f"eps2={eps2:.3f}"))
    sns.boxplot(data=gm, x="cls", y=col, order=CLASSES, palette=PALETTE, ax=ax, showfliers=False)
    ax.set(title=f"{col}: eps2 = {eps2:.2f} (p={p:.0e})", xlabel=""); ax.tick_params(axis="x", rotation=30)
save(fig, "eda_image_stats")
print("Finding: largest class differences (eps2):", {k: round(v, 2) for k, v in sorted(EPS.items(), key=lambda kv: -kv[1])})

# %% [markdown]
# ### 7b. Post-hoc: which pairs of classes differ? (Mann-Whitney, Holm-corrected, Cliff's delta)
# Kruskal-Wallis only says "some class differs". Each cell below is Cliff's delta for row class vs column class
# (positive = row class has higher values); `*` marks pairs significant after Holm correction over all 90 tests.

# %%
pairs = list(itertools.combinations(CLASSES, 2))
rows = []
for col in STAT_COLS:
    for a, b in pairs:
        xa, xb = gm[gm.cls == a][col].values, gm[gm.cls == b][col].values
        rows.append(dict(stat=col, a=a, b=b, p=stats.mannwhitneyu(xa, xb).pvalue, delta=cliffs_delta(xa, xb)))
PH = pd.DataFrame(rows); PH["p_holm"] = holm(PH.p)
PH.to_csv(f"{OUT}/eda_posthoc.csv", index=False)

fig, axes = plt.subplots(2, 3, figsize=(17, 10))
for ax, col in zip(axes.flat, STAT_COLS):
    M = pd.DataFrame(0.0, CLASSES, CLASSES); A = pd.DataFrame("", CLASSES, CLASSES)
    for r in PH[PH.stat == col].itertuples():
        M.loc[r.a, r.b], M.loc[r.b, r.a] = r.delta, -r.delta
        star = "*" if r.p_holm < 0.05 else ""
        A.loc[r.a, r.b] = f"{r.delta:.2f}{star}"; A.loc[r.b, r.a] = f"{-r.delta:.2f}{star}"
    sns.heatmap(M, annot=A, fmt="", cmap="RdBu_r", vmin=-1, vmax=1, cbar=False, ax=ax, annot_kws=dict(size=8))
    ax.set_title(f"{col} (Cliff's delta, * Holm p<0.05)"); ax.tick_params(axis="x", rotation=35)
save(fig, "eda_posthoc")
big = PH[(PH.p_holm < 0.05) & (PH.delta.abs() >= 0.47)]
print(f"Finding: {len(big)} of {len(PH)} class pairs differ with a LARGE effect (|delta| >= 0.47) on a simple statistic.")
DECISIONS.append((f"{len(big)} class pairs differ strongly in colour/brightness", "colour jitter in augmentation; check shortcut baselines"))

# %% [markdown]
# ### 7c. How related are the statistics? (Spearman correlation)

# %%
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(df[STAT_COLS].corr("spearman"), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
ax.set_title("Spearman correlation of image statistics"); save(fig, "eda_stat_correlation")

# %% [markdown]
# ## 8. Mean image and colour signature per class
# The mean image of each class (64 px) shows where the leaf usually is and the average colour. The hue histogram
# shows the colour mix (8 hue bins of 45 degrees; leaf green falls in the 45-90 and 90-135 degree bins).

# %%
fig, axes = plt.subplots(2, 6, figsize=(17, 6), gridspec_kw=dict(height_ratios=[1.2, 1]))
hue_cols = [f"hue{i}" for i in range(8)]
HUE_NAMES = ["0-45 red/orange", "45-90 yellow-green", "90-135 green", "135-180 green-cyan", "180-225 cyan", "225-270 blue", "270-315 purple", "315-360 magenta"]
import matplotlib.colors as mcolors
HUE_COLORS = [mcolors.hsv_to_rgb((h, 0.7, 0.85)) for h in (np.arange(8) + 0.5) / 8]
for i, c in enumerate(CLASSES):
    m = THUMB[(df.cls == c).values].mean(0) / 255
    axes[0, i].imshow(m); axes[0, i].axis("off"); axes[0, i].set_title(c, fontsize=10)
    axes[1, i].bar(range(8), df.loc[df.cls == c, hue_cols].mean(), color=HUE_COLORS)
    axes[1, i].set_xticks(range(8)); axes[1, i].set_xticklabels(HUE_NAMES, rotation=90, fontsize=7)
    axes[1, i].set_ylim(0, df[hue_cols].mean().max() * 1.6)
axes[1, 0].set_ylabel("share of pixels")
save(fig, "eda_mean_images")
ct = df.groupby("cls")[hue_cols].mean().reindex(CLASSES)
print("Finding: dominant hue per class:", {c: HUE_NAMES[int(np.argmax(v))] for c, v in zip(CLASSES, ct.values)})

# %% [markdown]
# ## 9. Outliers: dark, blurry or unusual images
# An image is an outlier on a statistic if it is beyond 1.5 x IQR from the quartiles. We show the most extreme images
# and test whether outliers are spread evenly across classes (chi-square).

# %%
def iqr_outlier(x):
    q1, q3 = np.percentile(x, [25, 75]); return (x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))
df["outlier"] = np.any([iqr_outlier(df[c].values) for c in ["brightness", "sharpness", "saturation"]], axis=0)
ct = pd.crosstab(df.cls, df.outlier).reindex(CLASSES)
chi2, p, _, _ = stats.chi2_contingency(ct)
v = np.sqrt(chi2 / ct.values.sum())
TESTS.append(dict(test="outlier rate vs class (chi-square)", stat=chi2, p=p, effect=f"Cramer V={v:.3f}"))

show = [("darkest", df.nsmallest(4, "brightness")), ("brightest", df.nlargest(4, "brightness")),
        ("blurriest", df.nsmallest(4, "sharpness")), ("least saturated", df.nsmallest(4, "saturation"))]
fig, axes = plt.subplots(4, 4, figsize=(11, 11))
for r, (lab, sub) in enumerate(show):
    for j, row in enumerate(sub.itertuples()):
        axes[r, j].imshow(THUMB[row.Index]); axes[r, j].axis("off")
        axes[r, j].set_title(f"{lab}: {row.cls}", fontsize=8)
save(fig, "eda_outliers")
print(f"Finding: {df.outlier.mean():.1%} of images are outliers; rate per class",
      (ct[True] / ct.sum(1)).round(3).to_dict(), f"(Cramer V = {v:.2f}). They are real field photos, not corrupt -> keep.")
DECISIONS.append((f"{df.outlier.mean():.0%} outliers (dark/blurry), not corrupt", "keep them; brightness/contrast jitter"))

# %% [markdown]
# ## 10. Class separability of simple features (PCA, t-SNE, silhouette)
# If the 14 simple statistics already separate classes, that is a warning sign of shortcuts. Silhouette score:
# 1 = perfectly separated clusters, 0 = overlapping, < 0 = mixed.

# %%
FEATS = STAT_COLS + hue_cols
Z = StandardScaler().fit_transform(df[FEATS])
pc = PCA(2, random_state=0).fit(Z); P2 = pc.transform(Z)
TS = TSNE(2, perplexity=40, init="pca", random_state=0).fit_transform(Z)
sub = np.random.default_rng(0).choice(len(df), min(4000, len(df)), replace=False)
sil = silhouette_score(Z[sub], df.cls.values[sub])
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, E, t in [(axes[0], P2, f"PCA ({pc.explained_variance_ratio_.sum():.0%} variance)"), (axes[1], TS, "t-SNE")]:
    for c in CLASSES:
        m = (df.cls == c).values; ax.scatter(E[m, 0], E[m, 1], s=3, alpha=0.5, color=PALETTE[c], label=c)
    ax.set(title=f"Simple image statistics: {t}", xticks=[], yticks=[])
axes[1].legend(markerscale=4, fontsize=8)
fig.suptitle(f"Silhouette score by class = {sil:.3f}", y=1.0); save(fig, "eda_separability")
print(f"Finding: silhouette = {sil:.3f} "
      f"({'well separated' if sil > 0.5 else 'partly separated' if sil > 0.25 else 'mostly overlapping'}) in simple-feature space.")

# %% [markdown]
# ## 11. Capture confounds: date, device and orientation
# Each class should ideally be photographed on many dates, with every phone and in both orientations.
# Cramér's V measures how strongly the class is tied to each factor (0 = independent, 1 = fully determined).

# %%
def cramers_v(ct):
    chi2, p, _, _ = stats.chi2_contingency(ct)
    return chi2, p, np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))

CV = {}
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5), gridspec_kw=dict(width_ratios=[2.2, 1, 1]))
for ax, col in zip(axes, ["date", "device", "orient"]):
    ct = pd.crosstab(df[col], df.cls)[CLASSES]
    chi2, p, v = cramers_v(ct); CV[col] = v
    TESTS.append(dict(test=f"class vs {col} (chi-square)", stat=chi2, p=p, effect=f"Cramer V={v:.3f}"))
    sns.heatmap((ct.T / ct.sum(1)).round(2), annot=True, fmt=".2f", cmap="Blues", cbar=False, ax=ax, annot_kws=dict(size=7))
    ax.set(title=f"{col}: Cramer V = {v:.2f}", xlabel=col, ylabel="")
    ax.tick_params(axis="x", rotation=60)
save(fig, "eda_confounds")

t = pd.to_datetime(df.dt, errors="coerce")
fig, ax = plt.subplots(figsize=(8, 3.5))
sns.boxplot(x=df.cls, y=t.dt.hour + t.dt.minute / 60, order=CLASSES, palette=PALETTE, ax=ax, showfliers=False)
gh = df.assign(hour=t.dt.hour + t.dt.minute / 60).groupby(["group_id", "cls"]).hour.mean().reset_index().dropna()
H, p, eps2_h = kruskal_eps2([gh[gh.cls == c].hour for c in CLASSES])
TESTS.append(dict(test="time of day by class (Kruskal-Wallis, group means)", stat=H, p=p, effect=f"eps2={eps2_h:.3f}"))
ax.set(title=f"Time of day per class (eps2 = {eps2_h:.2f})", xlabel="", ylabel="hour"); ax.tick_params(axis="x", rotation=20)
save(fig, "eda_time_of_day")
print("Finding: class is tied to capture conditions, Cramer V =", {k: round(v, 2) for k, v in CV.items()},
      f"; time of day eps2 = {eps2_h:.2f}.")
DECISIONS.append((f"class tied to date/device (V up to {max(CV.values()):.2f})", "also report temporal (P2) and device (P3) hold-outs"))

# %% [markdown]
# ## 12. Near-duplicates and burst photography
# Groups = images linked by a near-identical perceptual hash or taken < 10 s apart (built in kernel 01).
# **Leak rate** = share of test images whose group also has an image in the training folds.

# %%
def leak_rate(fold_col):
    rates = []
    for f in sorted(df[fold_col].unique()):
        test_groups = df[df[fold_col] == f].group_id
        train_groups = set(df[df[fold_col] != f].group_id)
        rates.append(test_groups.isin(train_groups).mean())
    return np.mean(rates)

gap = df.sort_values("dt").assign(t=lambda d: pd.to_datetime(d.dt, errors="coerce")).t.diff().dt.total_seconds().dropna()
sizes = df.group_id.value_counts()
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].hist(sizes, bins=np.arange(1, 60), color="steelblue"); axes[0].set_yscale("log")
axes[0].set(title=f"{len(sizes)} groups (mean size {sizes.mean():.1f})", xlabel="images per group", ylabel="groups (log)")
axes[1].hist(np.clip(gap, 0, 60), bins=60, color="darkorange")
axes[1].set(title=f"Time to previous photo ({(gap <= 1).mean():.0%} within 1 s)", xlabel="seconds (clipped at 60)", ylabel="images")
lr = {"P0 random": leak_rate("fold_P0"), "P1 grouped": leak_rate("fold_P1")}
axes[2].bar(lr.keys(), lr.values(), color=["firebrick", "seagreen"])
for i, v in enumerate(lr.values()): axes[2].text(i, v + 0.01, f"{v:.1%}", ha="center")
axes[2].set(title="Test images with a near-copy in training", ylabel="leak rate", ylim=(0, 1))
save(fig, "eda_duplicates")

# example bursts: first two images of the four largest groups
fig, axes = plt.subplots(2, 4, figsize=(12, 6.5))
for j, gid in enumerate(sizes.index[:4]):
    m = df[df.group_id == gid].sort_values("dt").head(2)
    for r, row in enumerate(m.itertuples()):
        axes[r, j].imshow(THUMB[row.Index]); axes[r, j].axis("off")
        axes[r, j].set_title(f"{row.cls}, group of {sizes[gid]}" if r == 0 else row.dt[11:19], fontsize=8)
save(fig, "eda_duplicate_examples")
print(f"Finding: {(sizes > 1).mean():.0%} of groups have several images; a random split leaks "
      f"{lr['P0 random']:.0%} of test images vs {lr['P1 grouped']:.0%} for the grouped split.")
DECISIONS.append((f"random split leaks {lr['P0 random']:.0%} of test images", "use StratifiedGroupKFold on near-duplicate groups (P1)"))

# %% [markdown]
# ### 12b. Cross-class near-duplicates (possible label noise)
# Near-identical images (pHash distance <= 8) that sit in **different** class folders. They cannot both be right.

# %%
try:
    xc = pd.read_csv(find("cross_class_near_duplicates.csv"))
except AssertionError:
    xc = pd.DataFrame()
print("cross-class near-duplicate pairs:", len(xc))
if len(xc):
    k = min(4, len(xc))
    fig, axes = plt.subplots(2, k, figsize=(3 * k, 6.5), squeeze=False)
    for j, r in enumerate(xc.sort_values("dist").head(k).itertuples()):
        for i, (idx, c) in enumerate([(r.a, r.a_cls), (r.b, r.b_cls)]):
            axes[i, j].imshow(THUMB[int(idx)]); axes[i, j].axis("off"); axes[i, j].set_title(f"{c} (d={r.dist})", fontsize=8)
    save(fig, "eda_cross_class_duplicates")
    DECISIONS.append((f"{len(xc)} cross-class near-duplicate pairs", "flag as label-noise candidates; keep, analyse errors"))

# %% [markdown]
# ## 13. Shortcut baselines: can the class be guessed without lesions?
# A random forest is trained on **(a)** capture metadata only (date, hour, device, orientation) and **(b)** the simple
# image statistics of section 7. Both are run with the random split (P0) and the grouped split (P1).
# The gap between P0 and P1 shows leakage even for a trivial model; any score above chance shows a shortcut
# that a deep network can also exploit.

# %%
META = pd.DataFrame(dict(day=(t - t.min()).dt.days.fillna(-1), hour=(t.dt.hour + t.dt.minute / 60).fillna(-1),
                         device=df.device.astype("category").cat.codes, portrait=(df.orient == "portrait").astype(int)))
IMG = df[list(S.columns)]
y, groups = df.label.values, df.group_id.values

def oof_predict(X, fold_col, model):
    pred = np.zeros(len(y), int)
    for f in sorted(df[fold_col].unique()):
        tr, te = df[fold_col] != f, df[fold_col] == f
        pred[te] = model.fit(X[tr], y[tr]).predict(X[te])
    return pred

def group_bootstrap_f1(pred, n=1000, seed=0):
    """95% CI of macro-F1, resampling whole near-duplicate groups."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups); idx_of = pd.Series(np.arange(len(y))).groupby(groups).apply(np.array)
    vals = []
    for _ in range(n):
        idx = np.concatenate(idx_of.loc[rng.choice(ug, len(ug))].values)
        vals.append(f1_score(y[idx], pred[idx], average="macro"))
    return np.percentile(vals, [2.5, 97.5])

rows = []
for feat_name, X in [("metadata only", META), ("image statistics", IMG)]:
    for split in ["fold_P0", "fold_P1"]:
        pred = oof_predict(X.values, split, RandomForestClassifier(300, min_samples_leaf=3, n_jobs=-1, random_state=0))
        lo, hi = group_bootstrap_f1(pred)
        rows.append(dict(features=feat_name, split=split[-2:], macro_f1=f1_score(y, pred, average="macro"), ci_lo=lo, ci_hi=hi))
chance = f1_score(y, oof_predict(IMG.values, "fold_P1", DummyClassifier(strategy="stratified", random_state=0)), average="macro")
SB = pd.DataFrame(rows); SB.to_csv(f"{OUT}/shortcut_baselines.csv", index=False)
print(SB.round(3).to_string(index=False)); print(f"chance (stratified guess): {chance:.3f}")

fig, ax = plt.subplots(figsize=(7, 4))
xs = np.arange(2); w = 0.35
for k, (split, col) in enumerate([("P0", "firebrick"), ("P1", "seagreen")]):
    d = SB[SB.split == split]
    ax.bar(xs + (k - 0.5) * w, d.macro_f1, w, yerr=[d.macro_f1 - d.ci_lo, d.ci_hi - d.macro_f1], capsize=4, color=col,
           label=f"{split} {'random' if split == 'P0' else 'grouped'}")
ax.axhline(chance, ls="--", c="k", label=f"chance ({chance:.2f})")
ax.set_xticks(xs); ax.set_xticklabels(SB.features.unique()); ax.set_ylabel("macro-F1 (95% group-bootstrap CI)")
ax.set_title("Shortcut baselines (random forest, no lesion information)"); ax.legend(fontsize=8); ax.set_ylim(0, 1)
save(fig, "eda_shortcut_baselines")
d0 = SB.set_index(["features", "split"]).macro_f1
print(f"Finding: image statistics alone reach macro-F1 {d0['image statistics', 'P1']:.2f} under the grouped split "
      f"(chance {chance:.2f}) and {d0['image statistics', 'P0']:.2f} under the random split.")
DECISIONS.append(("trivial features score far above chance, more under P0", "never report random-split results as the main number"))

# %% [markdown]
# ## 14. Summary: all statistical tests and the decisions they lead to

# %%
T = pd.DataFrame(TESTS); T["p_holm"] = holm(T.p); T.to_csv(f"{OUT}/eda_tests.csv", index=False)
pd.set_option("display.max_colwidth", 90, "display.width", 200)
print(T.assign(stat=T.stat.round(1), p=T.p.map(lambda v: f"{v:.1e}"), p_holm=T.p_holm.map(lambda v: f"{v:.1e}")).to_string(index=False))
D = pd.DataFrame(DECISIONS, columns=["finding", "decision"]); D.to_csv(f"{OUT}/eda_decisions.csv", index=False)
print("\nFINDINGS -> DECISIONS"); print(D.to_string(index=False))
summary = dict(n_images=len(df), n_groups=int(df.group_id.nunique()), n_boxes=len(boxes), unreadable=int((~df.readable).sum()),
               leak_rate=lr, small_box_share=small, shortcut=SB.to_dict("records"), chance_f1=chance,
               silhouette=sil, cramers_v=CV, outlier_rate=float(df.outlier.mean()))
json.dump(summary, open(f"{OUT}/eda_summary.json", "w"), indent=1, default=float)

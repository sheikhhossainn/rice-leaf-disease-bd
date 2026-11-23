# %% [markdown]
# # RLD 10: Preprocessing of RiceLeafDiseaseBD (v2)
#
# Every step here answers a problem found in the EDA (kernel 07):
#
# | EDA finding | Preprocessing step | Check (statistic / figure) |
# |---|---|---|
# | box class IDs permuted in v2 | 1. remap box classes from the image folder | ID x folder table |
# | images 1024 px, small lesions, file size differs by class | 2. resize once to 384 px, re-encode all images identically | resize comparison, lesion size after resizing |
# | burst photos / near-duplicates | 3. group images by perceptual hash + capture time | threshold curve, nearest-neighbour distances, agreement with kernel 01 |
# | random split leaks | 4. stratified **group** 5-fold split (P1) + temporal (P2) and device (P3) hold-outs | zero group overlap, class / image-statistic / device balance across folds |
# | pretrained networks | 5. normalisation statistics | dataset vs ImageNet mean/std |
# | colour / brightness differ by class, field variation | 6. augmentation (crop, flip, rotation, colour jitter) | augmentation gallery, share of lesions kept by the random crop |
#
# **Outputs** (used by the model notebooks 11 and 12): `folds.csv`, `boxes_v2_remapped.csv`, `cache384/<class>/*.jpg`,
# `norm_stats.json`, `preprocess_summary.json`, figures in `figs/`.
#
# **Folds.** The folds used by every earlier kernel come from kernel 01. To keep all results comparable we
# **adopt kernel 01's groups and folds**, recompute the grouping here from scratch, and report how well the two agree.

# %%
import os, re, glob, json, time, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, ndimage
from scipy.fftpack import dct
from PIL import Image, ImageOps, ImageDraw
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import adjusted_rand_score

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
T0 = time.time()
OUT = "/kaggle/working"; FIG = f"{OUT}/figs"; os.makedirs(FIG, exist_ok=True)
CACHE_SIZE = 384
PHASH_THR, SESSION_GAP_S = 8, 10      # same values as kernel 01
CLASSES = ["Healthy", "Blast", "Brown Spot", "Leaf Smut", "Rice Tungro", "Sheath Blight"]
README_ID = {"Brown Spot": 0, "Blast": 1, "Healthy": 2, "Leaf Smut": 3, "Rice Tungro": 4, "Sheath Blight": 5}
PALETTE = dict(zip(CLASSES, sns.color_palette("tab10", 6)))
SUMMARY = {}

def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{FIG}/{name}.png", dpi=150); fig.savefig(f"{FIG}/{name}.pdf"); plt.show()

def norm_class(s):
    s = s.lower().replace("_", " ").strip()
    return next((c for c in CLASSES if s == c.lower()), None)

def stem_of(p): return os.path.splitext(os.path.basename(p))[0].lower().replace(" ", "_")

def cramers_v(ct):
    chi2, p, _, _ = stats.chi2_contingency(ct)
    return chi2, p, np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))

# %% [markdown]
# ## 0. Find the raw images, label files and metadata
# Rows are sorted by (class, file name) so that every later step is deterministic.

# %%
imgs, label_files = {}, []
for p in glob.glob("/kaggle/input/**/*", recursive=True):
    if "rld-" in p or not os.path.isfile(p): continue
    low = p.lower()
    if low.endswith((".jpg", ".jpeg", ".png")):
        if any("visual" in q.lower() or q.lower().startswith("annotated images") for q in p.split(os.sep)): continue
        c = norm_class(os.path.basename(os.path.dirname(p)))
        if c: imgs[(c, stem_of(p))] = p
    elif low.endswith(".txt") and "labels" in low.replace("\\", "/").split("/"):
        label_files.append(p)
raw = pd.DataFrame([(c, s, p) for (c, s), p in imgs.items()], columns=["cls", "stem", "path"]).sort_values(["cls", "stem"]).reset_index(drop=True)
print(f"raw images {len(raw)}, label files {len(label_files)}")
raw.cls.value_counts().reindex(CLASSES)

# %% [markdown]
# ## 1. Remap lesion-box classes
# The class ID written in each YOLO `.txt` does not match the class folder in v2. The image folder is the reliable
# label, so each box takes the class of the folder its image is in. The table shows the permutation.

# %%
stem2cls = raw.groupby("stem").cls.apply(set).to_dict()
rows, unmatched = [], 0
for lf in label_files:
    s = stem_of(lf); cs = stem2cls.get(s)
    if not cs: unmatched += 1; continue
    folder = norm_class(os.path.basename(os.path.dirname(lf)))
    c = folder if folder in cs else (next(iter(cs)) if len(cs) == 1 else None)
    if c is None: unmatched += 1; continue
    for line in open(lf):
        v = line.split()
        if len(v) == 5:
            rows.append((s, c, README_ID[c], int(float(v[0])), *map(float, v[1:])))
boxes = pd.DataFrame(rows, columns=["stem", "cls", "class_id", "orig_class_id", "xc", "yc", "w", "h"])
boxes.to_csv(f"{OUT}/boxes_v2_remapped.csv", index=False)
ct = pd.crosstab(boxes.orig_class_id, boxes.cls)
fig, ax = plt.subplots(figsize=(7, 3.5))
sns.heatmap(ct, annot=True, fmt="d", cmap="Reds", cbar=False, ax=ax); ax.set(xlabel="class folder (used)", ylabel="class ID in .txt (ignored)")
ax.set_title("Box class remapping"); ax.tick_params(axis="x", rotation=25); save(fig, "pre_box_remap")
SUMMARY.update(n_boxes=len(boxes), unmatched_label_files=unmatched)
print(f"{len(boxes)} boxes remapped; unmatched label files: {unmatched}")

# %% [markdown]
# ## 2. Resize to 384 px and re-encode every image the same way
# One cache size for all models: 384 px keeps enough detail for a 320 px model and is cheap to load. EXIF rotation is
# applied, then the image is resized with an anti-aliased bicubic filter and saved as JPEG quality 95, so every class has
# the same compression. Three simple statistics are measured on the way (used to check fold balance in step 4).

# %%
def phash(im):
    a = np.asarray(im.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32)
    d = dct(dct(a, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8].flatten()
    bits = np.concatenate([[d[0] > 0], d[1:] > np.median(d[1:])])
    return np.packbits(bits).view(">u8")[0]

def process(i):
    r = raw.iloc[i]
    im = ImageOps.exif_transpose(Image.open(r.path)).convert("RGB")
    h = phash(im)
    small = im.resize((CACHE_SIZE, CACHE_SIZE), Image.BICUBIC)
    rel = f"cache384/{r.cls.replace(' ', '_')}/{r.stem}.jpg"
    os.makedirs(os.path.dirname(f"{OUT}/{rel}"), exist_ok=True); small.save(f"{OUT}/{rel}", quality=95)
    g = np.asarray(small.resize((128, 128)), np.float32) / 255
    hsv = np.asarray(small.resize((128, 128)).convert("HSV"), np.float32) / 255
    return h, rel, g.mean(), hsv[..., 1].mean(), np.log10(ndimage.laplace(g.mean(2)).var() + 1e-8), g.reshape(-1, 3).mean(0), (g.reshape(-1, 3) ** 2).mean(0)

with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(process, range(len(raw))))
raw["phash"] = np.array([r[0] for r in res], dtype=np.uint64)
raw["cache_path"] = [r[1] for r in res]
raw["brightness"], raw["saturation"], raw["sharpness"] = zip(*[(r[2], r[3], r[4]) for r in res])
CH_MEAN = np.array([r[5] for r in res]); CH_SQ = np.array([r[6] for r in res])
print(f"cache written ({time.time() - T0:.0f} s)")

# %% [markdown]
# ### 2b. What resizing does to a lesion
# A diseased image at 1024 px and at the model input sizes tested later (320, 224, 128 px), zoomed on its largest box.
# The right panel shows how many lesion boxes stay larger than 8 px (roughly one feature-map cell of a CNN stem).

# %%
r = boxes.assign(a=boxes.w * boxes.h).sort_values("a").iloc[len(boxes) // 2]           # a median-sized lesion
full = ImageOps.exif_transpose(Image.open(imgs[(r.cls, r.stem)])).convert("RGB")
x0, y0 = (r.xc - 2 * r.w) * full.width, (r.yc - 2 * r.h) * full.height
x1, y1 = (r.xc + 2 * r.w) * full.width, (r.yc + 2 * r.h) * full.height
fig, axes = plt.subplots(1, 5, figsize=(18, 3.8), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1.6]))
for ax, s in zip(axes, [1024, 320, 224, 128]):
    im = full.resize((s, s), Image.BICUBIC).crop((x0 * s / full.width, y0 * s / full.height, x1 * s / full.width, y1 * s / full.height))
    ax.imshow(im.resize((256, 256), Image.NEAREST)); ax.axis("off"); ax.set_title(f"{s} px input ({r.cls})")
side = boxes[["w", "h"]].max(1) * 1024
ss = np.array([96, 128, 160, 224, 288, 320, 384, 512])
axes[4].plot(ss, [(side * s / 1024 >= 8).mean() for s in ss], "o-")
axes[4].set(xlabel="model input size (px)", ylabel="share of boxes >= 8 px", title="Lesions that survive resizing", ylim=(0, 1.05))
save(fig, "pre_resize_effect")
SUMMARY["boxes_ge8px"] = {int(s): float((side * s / 1024 >= 8).mean()) for s in ss}

# %% [markdown]
# ## 3. Near-duplicate groups (perceptual hash + capture session)
# Two images are linked if (a) their 64-bit perceptual hashes differ in at most 8 bits and they are in the same class, or
# (b) they are in the same class and were taken at most 10 s apart. Linked images form a group (union-find); a group is
# never split across train and test.
#
# **Why 8 bits?** Left: nearest-neighbour hash distance of every image to another image of the same class vs of a
# different class. Right: number of linked same-class pairs and of cross-class pairs (which can only be look-alikes or
# label noise) as the threshold grows.

# %%
xl = [p for p in glob.glob("/kaggle/input/**/*.xlsx", recursive=True) if "rld-" not in p]
if xl:
    meta = pd.read_excel(xl[0]); meta["stem"] = meta.New_Filename.astype(str).map(stem_of)
    raw = raw.merge(meta.drop_duplicates("stem")[["stem", "Original_Filename"]], on="stem", how="left")

def parse_dt(f):
    if not isinstance(f, str): return pd.NaT
    m = re.search(r"(20\d{6})_?(\d{6})", f)
    if m: return pd.to_datetime(m.group(1) + m.group(2), format="%Y%m%d%H%M%S", errors="coerce")
    m = re.match(r"(\d{13})", f)
    return pd.to_datetime(int(m.group(1)), unit="ms") if m else pd.NaT
raw["dt"] = raw.Original_Filename.map(parse_dt) if "Original_Filename" in raw else pd.NaT

H = raw.phash.values.astype(np.uint64); cls = raw.cls.to_numpy(dtype=object); n = len(raw)
def popcount(x): return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1).astype(np.int64)
nn_same, nn_cross = np.full(n, 64), np.full(n, 64)
pair_hist_same, pair_hist_cross = np.zeros(65, int), np.zeros(65, int)
parent = np.arange(n)
def find(i):
    while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
    return i
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb: parent[rb] = ra
for s in range(0, n, 512):
    d = popcount((H[s:s + 512, None] ^ H[None, :]).reshape(-1)).reshape(-1, n)
    same = cls[s:s + 512, None] == cls[None, :]
    d_self = d.copy(); d_self[np.arange(len(d)), np.arange(s, s + len(d))] = 99
    nn_same[s:s + 512] = np.where(same, d_self, 99).min(1); nn_cross[s:s + 512] = np.where(~same, d, 99).min(1)
    upper = np.arange(s, s + len(d))[:, None] < np.arange(n)[None, :]
    pair_hist_same += np.bincount(d[upper & same], minlength=65)[:65]
    pair_hist_cross += np.bincount(d[upper & ~same], minlength=65)[:65]
    for a, b in zip(*np.where((d <= PHASH_THR) & same & upper)): union(a + s, b)
for c, sub in raw[raw.dt.notna()].groupby("cls"):
    sub = sub.sort_values("dt"); idx = sub.index.values
    gaps = np.diff(sub.dt.values).astype("timedelta64[s]").astype(float)
    for k in np.where(gaps <= SESSION_GAP_S)[0]: union(idx[k], idx[k + 1])
raw["group_new"] = pd.factorize(np.array([find(i) for i in range(n)]))[0]

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
bins = np.arange(0, 33)
axes[0].hist(np.clip(nn_same, 0, 32), bins, alpha=0.6, label="nearest same-class image")
axes[0].hist(np.clip(nn_cross, 0, 32), bins, alpha=0.6, label="nearest other-class image")
axes[0].axvline(PHASH_THR + 0.5, c="k", ls="--"); axes[0].text(PHASH_THR + 1, axes[0].get_ylim()[1] * 0.9, f"threshold {PHASH_THR}")
axes[0].set(xlabel="hash distance (bits of 64)", ylabel="images", title="Nearest-neighbour hash distance"); axes[0].legend()
thr = np.arange(0, 17)
axes[1].plot(thr, np.cumsum(pair_hist_same)[thr], "o-", label="same-class pairs linked")
axes[1].plot(thr, np.cumsum(pair_hist_cross)[thr], "s-", label="cross-class pairs (look-alikes / noise)")
axes[1].axvline(PHASH_THR, c="k", ls="--"); axes[1].set_yscale("log")
axes[1].set(xlabel="threshold (bits)", ylabel="pairs (log)", title="Pairs linked vs threshold"); axes[1].legend()
save(fig, "pre_phash_threshold")
print(f"at threshold {PHASH_THR}: {np.cumsum(pair_hist_same)[PHASH_THR]} same-class pairs, "
      f"{np.cumsum(pair_hist_cross)[PHASH_THR]} cross-class pairs")
SUMMARY.update(pairs_same_at_thr=int(np.cumsum(pair_hist_same)[PHASH_THR]), pairs_cross_at_thr=int(np.cumsum(pair_hist_cross)[PHASH_THR]))

# %% [markdown]
# ### 3b. Adopt kernel 01's groups and folds, and check agreement
# Adjusted Rand index (ARI): 1 = identical grouping, 0 = random agreement.

# %%
f01 = pd.read_csv(glob.glob("/kaggle/input/**/rld-01*/**/folds.csv", recursive=True)[0] if glob.glob("/kaggle/input/**/rld-01*/**/folds.csv", recursive=True)
                  else glob.glob("/kaggle/input/**/folds.csv", recursive=True)[0])
f01 = f01.drop(columns=[c for c in ["cache_path"] if c in f01])
df = f01.merge(raw[["cls", "stem", "cache_path", "group_new", "brightness", "saturation", "sharpness"]], on=["cls", "stem"], how="left",
               validate="one_to_one")
assert df.cache_path.notna().all(), "some kernel-01 images were not found in the raw data"
ari = adjusted_rand_score(df.group_id, df.group_new)
same_pair = (df.groupby("group_id").group_new.nunique() == 1).mean()
SUMMARY.update(ari_groups_vs_kernel01=ari, share_k01_groups_unsplit=float(same_pair))
print(f"ARI(recomputed groups, kernel 01 groups) = {ari:.4f}; {same_pair:.1%} of kernel-01 groups are one group here")

# %% [markdown]
# ## 4. Check the splits
# **P0** random stratified 5-fold (for the leakage comparison only), **P1** stratified group 5-fold (main protocol),
# **P2** temporal hold-out (last capture day = test), **P3** device hold-out (one file-name convention = test).
# A good grouped split has (a) no group in two folds, (b) the same class mix in every fold, (c) the same image
# statistics and devices in every fold.

# %%
overlap = sum(df[df.fold_P1 == f].group_id.isin(df[df.fold_P1 != f].group_id).sum() for f in range(5))
assert overlap == 0, "a group appears in more than one P1 fold"
def leak_rate(col):
    return np.mean([df[df[col] == f].group_id.isin(set(df[df[col] != f].group_id)).mean() for f in range(5)])
LEAK = {"P0 random": leak_rate("fold_P0"), "P1 grouped": leak_rate("fold_P1")}

BAL = []
for col in ["fold_P0", "fold_P1"]:
    chi2, p, v = cramers_v(pd.crosstab(df[col], df.cls)); BAL.append(dict(split=col, check="class mix", stat=chi2, p=p, effect=f"V={v:.3f}"))
    chi2, p, v = cramers_v(pd.crosstab(df[col], df.device)); BAL.append(dict(split=col, check="device mix", stat=chi2, p=p, effect=f"V={v:.3f}"))
    for s in ["brightness", "saturation", "sharpness"]:
        Hs, p = stats.kruskal(*[df[df[col] == f][s] for f in range(5)])
        BAL.append(dict(split=col, check=s, stat=Hs, p=p, effect=f"eps2={(Hs - 4) / (len(df) - 5):.4f}"))
BAL = pd.DataFrame(BAL); BAL.to_csv(f"{OUT}/fold_balance_tests.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
ct = pd.crosstab(df.fold_P1, df.cls)[CLASSES]
sns.heatmap(ct.div(ct.sum(1), axis=0), annot=ct.values, fmt="d", cmap="Greens", cbar=False, ax=axes[0])
v1 = BAL[(BAL.split == "fold_P1") & (BAL.check == "class mix")].effect.iat[0]
axes[0].set(title=f"P1 images per fold and class ({v1})", xlabel="", ylabel="fold"); axes[0].tick_params(axis="x", rotation=25)
sns.boxplot(data=df, x="fold_P1", y="brightness", ax=axes[1], color="lightsteelblue", showfliers=False)
e1 = BAL[(BAL.split == "fold_P1") & (BAL.check == "brightness")].effect.iat[0]
axes[1].set(title=f"Brightness per P1 fold ({e1})", xlabel="fold")
axes[2].bar(LEAK.keys(), LEAK.values(), color=["firebrick", "seagreen"])
for i, v in enumerate(LEAK.values()): axes[2].text(i, v + 0.01, f"{v:.1%}", ha="center")
axes[2].set(title="Test images with a same-group image in training", ylim=(0, 1), ylabel="leak rate")
save(fig, "pre_fold_checks")

split_sizes = pd.DataFrame({p: df[p].value_counts() for p in ["P2_split", "P3_split"]}).fillna(0).astype(int)
print("group overlap between P1 folds:", overlap); print("leak rate:", {k: f"{v:.1%}" for k, v in LEAK.items()})
print(BAL.assign(p=BAL.p.map(lambda v: f"{v:.2g}")).to_string(index=False)); print("\nhold-out splits:\n", split_sizes)
SUMMARY.update(leak_rate=LEAK, p1_group_overlap=int(overlap), holdout_sizes=split_sizes.to_dict())

# %% [markdown]
# ## 5. Normalisation statistics
# Pretrained networks expect inputs normalised with the ImageNet mean/std. We compute the dataset's own per-channel
# statistics (95% CI over images) to see how far the field photos are from ImageNet.

# %%
mean = CH_MEAN.mean(0); std = np.sqrt(CH_SQ.mean(0) - mean ** 2)
ci = 1.96 * CH_MEAN.std(0) / np.sqrt(len(CH_MEAN))
IMNET_MEAN, IMNET_STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
x = np.arange(3)
for ax, (d, im_, t) in zip(axes, [(mean, IMNET_MEAN, "mean"), (std, IMNET_STD, "std")]):
    ax.bar(x - 0.2, d, 0.4, yerr=ci if t == "mean" else None, capsize=4, label="RiceLeafDiseaseBD", color=["#d62728", "#2ca02c", "#1f77b4"])
    ax.bar(x + 0.2, im_, 0.4, label="ImageNet", color="lightgray")
    ax.set_xticks(x); ax.set_xticklabels(["R", "G", "B"]); ax.set_title(f"Per-channel {t}"); ax.legend(fontsize=8)
save(fig, "pre_normalisation")
json.dump(dict(dataset_mean=mean.tolist(), dataset_std=std.tolist(), imagenet_mean=IMNET_MEAN.tolist(), imagenet_std=IMNET_STD.tolist(),
               used="each model's own pretrained mean/std (timm data config)"), open(f"{OUT}/norm_stats.json", "w"), indent=1)
print("dataset mean", mean.round(3), "std", std.round(3), "| ImageNet mean", IMNET_MEAN, "std", IMNET_STD)
print("Decision: keep each model's pretrained normalisation (the backbone was trained with it); the difference is small.")

# %% [markdown]
# ## 6. Data augmentation (training only)
# Exactly the function used by the model notebooks: a random resized crop (60-100% of the area, aspect 3/4-4/3),
# horizontal and vertical flips, rotation up to 20 degrees and brightness / contrast / saturation jitter of 20%.
# It runs on the GPU on a whole batch at once (one affine warp per image), which is simple and fast.
#
# **Does the crop throw lesions away?** We simulate 200 random crops for every diseased image and count the share of its
# lesion box centres that stay inside the crop.

# %%
import torch, torch.nn.functional as F

def augment(x, out_size, scale=(0.6, 1.0), ratio=(3 / 4, 4 / 3), max_rot=20, jitter=0.2):
    """x: float tensor (B, 3, H, W) in [0, 1]. Returns augmented (B, 3, out_size, out_size)."""
    B, dev = x.shape[0], x.device
    U = lambda lo, hi: torch.empty(B, device=dev).uniform_(lo, hi)
    area, logr = U(*scale), U(np.log(ratio[0]), np.log(ratio[1]))
    w = torch.sqrt(area * torch.exp(logr)).clamp(max=1); h = torch.sqrt(area / torch.exp(logr)).clamp(max=1)
    cx, cy = U(-1, 1) * (1 - w), U(-1, 1) * (1 - h)                          # crop centre (normalised coordinates)
    a = U(-max_rot, max_rot) * np.pi / 180
    fx = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0); fy = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    theta = torch.stack([torch.stack([w * fx * torch.cos(a), -h * fy * torch.sin(a), cx], 1),
                         torch.stack([w * fx * torch.sin(a), h * fy * torch.cos(a), cy], 1)], 1)
    grid = F.affine_grid(theta, (B, 3, out_size, out_size), align_corners=False)
    y = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    y = y * U(1 - jitter, 1 + jitter)[:, None, None, None]                                   # brightness
    m = y.mean((1, 2, 3), keepdim=True); y = (y - m) * U(1 - jitter, 1 + jitter)[:, None, None, None] + m   # contrast
    g = y.mean(1, keepdim=True); y = (y - g) * U(1 - jitter, 1 + jitter)[:, None, None, None] + g           # saturation
    return y.clamp(0, 1)

torch.manual_seed(0)
ex = df[df.cls != "Healthy"].sample(3, random_state=3)
fig, axes = plt.subplots(3, 7, figsize=(17, 7.5))
for r, row in enumerate(ex.itertuples()):
    im = np.asarray(Image.open(f"{OUT}/{row.cache_path}").resize((256, 256)))
    axes[r, 0].imshow(im); axes[r, 0].set_title(f"original ({row.cls})", fontsize=9)
    x = torch.from_numpy(im).permute(2, 0, 1)[None].float().div(255).repeat(6, 1, 1, 1)
    for j, a in enumerate(augment(x, 224)):
        axes[r, j + 1].imshow(a.permute(1, 2, 0).numpy()); axes[r, j + 1].set_title(f"augmented {j + 1}", fontsize=9)
for ax in axes.flat: ax.axis("off")
save(fig, "pre_augmentation")

# share of lesion centres kept by the random crop (rotation ignored; flips do not remove anything)
rng = np.random.default_rng(0); kept = []
for (c, s), g in boxes.groupby(["cls", "stem"]):
    xs, ys = g.xc.values * 2 - 1, g.yc.values * 2 - 1                        # to [-1, 1]
    area = rng.uniform(0.6, 1, 200); r_ = np.exp(rng.uniform(np.log(3 / 4), np.log(4 / 3), 200))
    w = np.minimum(np.sqrt(area * r_), 1); h = np.minimum(np.sqrt(area / r_), 1)
    cx, cy = rng.uniform(-1, 1, 200) * (1 - w), rng.uniform(-1, 1, 200) * (1 - h)
    inside = (np.abs(xs[None] - cx[:, None]) <= w[:, None]) & (np.abs(ys[None] - cy[:, None]) <= h[:, None])
    kept.append((c, inside.mean(), (inside.sum(1) == 0).mean()))
K = pd.DataFrame(kept, columns=["cls", "share_kept", "all_lost"])
fig, ax = plt.subplots(figsize=(8, 3.5))
sns.boxplot(data=K, x="cls", y="share_kept", order=CLASSES[1:], palette=PALETTE, ax=ax, showfliers=False)
ax.set(title=f"Lesion centres kept by the random crop (mean {K.share_kept.mean():.1%}; "
             f"crops that lose every lesion {K.all_lost.mean():.1%})", xlabel="", ylabel="share kept", ylim=(0, 1.05))
save(fig, "pre_crop_keeps_lesions")
SUMMARY.update(crop_lesions_kept=float(K.share_kept.mean()), crop_all_lesions_lost=float(K.all_lost.mean()))
print(f"Finding: the crop keeps {K.share_kept.mean():.1%} of lesion centres on average; only {K.all_lost.mean():.1%} "
      "of crops lose all lesions of an image -> the augmentation rarely removes the evidence for the label.")

# %% [markdown]
# ## 7. Save the outputs

# %%
keep = [c for c in df.columns if c not in ("group_new",)]
df[keep].to_csv(f"{OUT}/folds.csv", index=False)
SUMMARY.update(n_images=len(df), n_groups=int(df.group_id.nunique()), cache_size=CACHE_SIZE, minutes=(time.time() - T0) / 60)
json.dump(SUMMARY, open(f"{OUT}/preprocess_summary.json", "w"), indent=1, default=float)
print(json.dumps(SUMMARY, indent=1, default=float)[:2000])
print("folds.csv columns:", keep)

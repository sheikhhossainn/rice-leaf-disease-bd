# %% [markdown]
# # RiceLeafDiseaseBD v2 - 01. Data audit, near-duplicate groups, frozen folds
#
# Builds the evaluation protocols every later notebook uses.
#
# | Output | Content |
# |---|---|
# | `folds.csv` | one row per image: class, label, group_id, date, device, fold_P0, fold_P1, P2_split, P3_split |
# | `cross_class_near_duplicates.csv` | near-identical image pairs stored under different classes (used in notebook 13) |
# | `audit_stats.json` | key numbers for the paper |
# | `cache448/<class>/*.jpg` | 448 px copies for fast loading |
# | `fig_*.png/pdf` | audit figures |
#
# **Protocols.** P0 random 5-fold; P1 StratifiedGroupKFold on near-duplicate / capture-session groups;
# P2 temporal hold-out (last capture date); P3 device hold-out (one phone naming convention). Train images that share a
# group with a test image are purged.

# %%
import os, re, json, glob, time, math, collections
import numpy as np, pandas as pd
from PIL import Image, ImageOps
from scipy.fftpack import dct
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
import matplotlib.pyplot as plt

T0 = time.time()
IN = "/kaggle/input"
OUT = "/kaggle/working"
CACHE = os.path.join(OUT, "cache448")
SEED = 42
PHASH_THR = 8          # Hamming distance (of 64 bits) for near-duplicates
SESSION_GAP_S = 10     # same-class shots closer than this are one capture session
CLASSES = ["Healthy", "Blast", "Brown Spot", "Leaf Smut", "Rice Tungro", "Sheath Blight"]
stats = {}

def norm_class(s):
    s = s.lower().replace("_", " ").strip()
    for c in CLASSES:
        if s == c.lower():
            return c
    return None

def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

# %% [markdown]
# ## 1. Discover image and label files

# %%
# ---------------------------------------------------------------- 1. discover files
all_files = [p for p in glob.glob(os.path.join(IN, "**", "*"), recursive=True) if os.path.isfile(p)]
log("files under input:", len(all_files))
for d, c in collections.Counter(os.path.dirname(p) for p in all_files).most_common(30):
    log(f"  dir {c:5d}  {d}")
img_ext = (".jpg", ".jpeg", ".png")
imgs, labels_txt = [], []
for p in all_files:
    low = p.lower()
    if low.endswith(img_ext):
        parts = [q.lower() for q in p.split(os.sep)]
        if any("visual" in q or q.startswith("annotated images") for q in parts):   # skip box-overlay images
            continue
        cls = norm_class(os.path.basename(os.path.dirname(p)))
        if cls:
            imgs.append((p, cls))
    elif low.endswith(".txt") and "/labels/" in low:
        labels_txt.append(p)
dirs = collections.Counter(os.path.dirname(p) for p, _ in imgs)
for d, c in sorted(dirs.items()):
    log(f"  {c:5d}  {d}")
df = pd.DataFrame(imgs, columns=["path", "cls"])
df["stem"] = df.path.map(lambda p: os.path.splitext(os.path.basename(p))[0].lower().replace(" ", "_"))
assert len(df) > 0, "no original images found"
log("original images:", len(df)); stats["n_images"] = len(df)
stats["class_counts"] = df.cls.value_counts().to_dict()

# %% [markdown]
# ## 2. Join capture metadata (time, device, size)

# %%
# ---------------------------------------------------------------- 2. metadata join (capture time, device, size)
xl = [p for p in all_files if p.lower().endswith(".xlsx")]
meta = pd.read_excel(xl[0]) if xl else pd.DataFrame()
log("metadata rows:", len(meta), "cols:", list(meta.columns))
if len(meta):
    meta["stem"] = meta.New_Filename.astype(str).map(lambda f: os.path.splitext(f)[0].lower().replace(" ", "_"))
    meta = meta.drop_duplicates("stem")
    df = df.merge(meta[["stem", "Original_Filename", "Original_Width_px", "Original_Height_px"]], on="stem", how="left")
stats["metadata_match_rate"] = float(df.Original_Filename.notna().mean()) if "Original_Filename" in df else 0.0
log("metadata match rate:", stats["metadata_match_rate"])

def parse_dt(f):
    if not isinstance(f, str):
        return pd.NaT
    m = re.search(r"(20\d{6})_?(\d{6})", f)
    if m:
        return pd.to_datetime(m.group(1) + m.group(2), format="%Y%m%d%H%M%S", errors="coerce")
    m = re.match(r"(\d{13})", f)
    return pd.to_datetime(int(m.group(1)), unit="ms") if m else pd.NaT

def device(f):
    if not isinstance(f, str): return "unknown"
    if re.match(r"\d{8}_\d{6}", f): return "conv_DATE"      # YYYYMMDD_HHMMSS.jpg
    if re.match(r"IMG_?\d{8}", f): return "conv_IMG"        # IMG2025...jpg / IMG_2025...
    return "other"

df["dt"] = df.Original_Filename.map(parse_dt)
df["date"] = df.dt.dt.strftime("%Y-%m-%d")
df["device"] = df.Original_Filename.map(device)
df["orient"] = np.where(df.Original_Width_px > df.Original_Height_px, "landscape", "portrait")
stats["device_by_class"] = pd.crosstab(df.cls, df.device).to_dict()

# %% [markdown]
# ## 3. Perceptual hash + 448 px cache

# %%
# ---------------------------------------------------------------- 3. perceptual hash
def phash(path):
    im = Image.open(path); im = ImageOps.exif_transpose(im).convert("L").resize((32, 32), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32)
    d = dct(dct(a, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8].flatten()
    bits = d[1:] > np.median(d[1:])
    bits = np.concatenate([[d[0] > 0], bits])
    return np.packbits(bits).view(">u8")[0]

def cache_and_hash(i_path):
    i, path = i_path
    h = phash(path)
    cdir = os.path.join(CACHE, df.cls.iat[i].replace(" ", "_"))
    os.makedirs(cdir, exist_ok=True)
    cp = os.path.join(cdir, os.path.basename(path).rsplit(".", 1)[0] + ".jpg")
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB").resize((448, 448), Image.BICUBIC)
    im.save(cp, quality=95)
    return h, cp

from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(cache_and_hash, enumerate(df.path)))
df["phash"] = [r[0] for r in res]
df["cache_path"] = [os.path.relpath(r[1], OUT) for r in res]
log("hashed + cached")

H = df.phash.values.astype(np.uint64)
def popcount64(x):
    return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)

# %% [markdown]
# ## 4. Near-duplicate and capture-session groups (union-find)

# %%
# ---------------------------------------------------------------- 4. union-find groups
parent = np.arange(len(df))
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]; i = parent[i]
    return i
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb: parent[rb] = ra

# 4a near-duplicate pairs (all pairs, chunked)
near_pairs, cross_class_pairs = 0, []
cls_arr = df.cls.values
for s in range(0, len(H), 512):
    blk = H[s:s+512]
    x = blk[:, None] ^ H[None, :]
    dist = popcount64(x.reshape(-1)).reshape(x.shape)
    ii, jj = np.where(dist <= PHASH_THR)
    for a, b in zip(ii + s, jj):
        if a < b:
            near_pairs += 1
            if cls_arr[a] == cls_arr[b]:
                union(a, b)
            else:
                cross_class_pairs.append((int(a), int(b), int(dist[a - s, b])))
stats["near_duplicate_pairs_same_class"] = near_pairs - len(cross_class_pairs)
stats["near_duplicate_pairs_cross_class"] = len(cross_class_pairs)
stats["phash_exact_duplicates"] = int(pd.Series(H).duplicated().sum())
log("near-dup pairs:", near_pairs, "cross-class:", len(cross_class_pairs))

# 4b capture sessions (same class, consecutive shots < SESSION_GAP_S)
sess_links = 0
for c, sub in df[df.dt.notna()].groupby("cls"):
    sub = sub.sort_values("dt"); idx = sub.index.values; t = sub.dt.values
    gaps = np.diff(t).astype("timedelta64[s]").astype(float)
    for k, g in enumerate(gaps):
        if g <= SESSION_GAP_S:
            union(idx[k], idx[k + 1]); sess_links += 1
roots = np.array([find(i) for i in range(len(df))])
df["group_id"] = pd.factorize(roots)[0]
gs = df.group_id.value_counts()
stats["n_groups"] = int(gs.size); stats["group_size_max"] = int(gs.max())
stats["group_size_mean"] = float(gs.mean()); stats["singletons"] = int((gs == 1).sum())
log("groups:", gs.size, "max size:", gs.max())

# %% [markdown]
# ## 5. Splits P0-P3 and leakage rate

# %%
# ---------------------------------------------------------------- 5. splits
CLS2ID = {c: i for i, c in enumerate(CLASSES)}
df["label"] = df.cls.map(CLS2ID)
y, g = df.label.values, df.group_id.values
df["fold_P0"] = -1; df["fold_P1"] = -1
for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, y)):
    df.loc[df.index[te], "fold_P0"] = f
for f, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(df, y, g)):
    df.loc[df.index[te], "fold_P1"] = f

def purge(test_mask):
    """train = not test, minus any image sharing a group with a test image"""
    test_groups = set(df.group_id[test_mask])
    split = np.where(test_mask, "test", "train").astype(object)
    split[(~test_mask) & df.group_id.isin(test_groups).values] = "purged"
    return split
df["P2_split"] = purge((df.date == "2025-05-03").values)                 # temporal hold-out
df["P3_split"] = purge((df.device == "conv_DATE").values)                # device/convention hold-out
for p in ["P2_split", "P3_split"]:
    stats[p] = pd.crosstab(df.cls, df[p]).to_dict()

# leakage measure: share of test images with a same-group image in train
def leak_rate(fold_col):
    rates = []
    for f in range(5):
        te = df[fold_col] == f
        tr_groups = set(df.group_id[~te])
        rates.append(float(df.group_id[te].isin(tr_groups).mean()))
    return float(np.mean(rates))
stats["leak_rate_P0_random"] = leak_rate("fold_P0")
stats["leak_rate_P1_grouped"] = leak_rate("fold_P1")
stats["P1_fold_sizes"] = df.fold_P1.value_counts().sort_index().tolist()
stats["P1_fold_class_dist"] = pd.crosstab(df.fold_P1, df.cls).to_dict()
log("leak P0:", stats["leak_rate_P0_random"], "leak P1:", stats["leak_rate_P1_grouped"])

# %% [markdown]
# ## 6. Box annotations: version check and lesion size

# %%
# ---------------------------------------------------------------- 6. box annotations (version check + lesion size)
box_rows = []
for p in labels_txt:
    with open(p) as fh:
        for line in fh:
            v = line.split()
            if len(v) == 5:
                box_rows.append((os.path.basename(os.path.dirname(os.path.dirname(p))), int(float(v[0])), *map(float, v[1:])))
bx = pd.DataFrame(box_rows, columns=["folder", "cid", "cx", "cy", "w", "h"])
stats["n_label_files"] = len(labels_txt); stats["n_boxes"] = len(bx)
stats["dataset_version_guess"] = "v3 (21,460 boxes)" if abs(len(bx) - 21460) < 500 else ("v1/v2 (76,150 boxes)" if abs(len(bx) - 76150) < 2000 else "unknown")
if len(bx):
    bx["w_px"] = bx.w * 1024; bx["h_px"] = bx.h * 1024; bx["side_px"] = np.sqrt(bx.w_px * bx.h_px)
    stats["box_classid_by_folder"] = pd.crosstab(bx.folder, bx.cid).to_dict()
    stats["box_side_px_quantiles_by_folder"] = bx.groupby("folder").side_px.quantile([.1, .5, .9]).unstack().round(1).to_dict()
    stats["share_boxes_below_8px_at_224"] = float((bx.side_px * 224 / 1024 < 8).mean())
    stats["share_boxes_below_8px_at_384"] = float((bx.side_px * 384 / 1024 < 8).mean())
log("boxes:", len(bx), stats["dataset_version_guess"])

# %% [markdown]
# ## 7. Figures

# %%
# ---------------------------------------------------------------- 7. figures
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png", dpi=300); fig.savefig(f"{OUT}/{name}.pdf"); plt.show()

cc = df.cls.value_counts().reindex(CLASSES)
fig, ax = plt.subplots(figsize=(5, 3)); ax.bar(range(6), cc.values, color="#0072B2")
ax.set_xticks(range(6)); ax.set_xticklabels(CLASSES, rotation=30, ha="right"); ax.set_ylabel("Images")
for i, v in enumerate(cc.values): ax.text(i, v + 20, str(v), ha="center", fontsize=8)
save(fig, "fig_class_distribution")

ct = pd.crosstab(df.date, df.cls).reindex(columns=CLASSES).fillna(0)
fig, ax = plt.subplots(figsize=(6, 4)); im = ax.imshow(ct.values, cmap="Blues", aspect="auto")
ax.set_xticks(range(6)); ax.set_xticklabels(CLASSES, rotation=30, ha="right")
ax.set_yticks(range(len(ct))); ax.set_yticklabels(ct.index)
for (r, c), v in np.ndenumerate(ct.values): ax.text(c, r, int(v), ha="center", va="center", fontsize=6, color="white" if v > ct.values.max()/2 else "black")
fig.colorbar(im, ax=ax, label="Images"); ax.set_title("Capture date x class (confound)")
save(fig, "fig_date_class_heatmap")

fig, ax = plt.subplots(figsize=(5, 3)); ax.hist(gs.values, bins=np.logspace(0, math.log10(gs.max() + 1), 30), color="#D55E00")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Group size (images)"); ax.set_ylabel("Groups")
save(fig, "fig_group_sizes")

# near-duplicate example pairs (same class, from big groups)
pairs = []
for gid in gs.index[:6]:
    m = df[df.group_id == gid].sort_values("dt").head(2)
    if len(m) == 2: pairs.append(m.cache_path.tolist() + [m.cls.iat[0]])
if pairs:
    fig, axs = plt.subplots(len(pairs), 2, figsize=(4, 2 * len(pairs)))
    axs = np.atleast_2d(axs)
    for r, (a, b, c) in enumerate(pairs):
        for k, p in enumerate((a, b)):
            axs[r, k].imshow(Image.open(os.path.join(OUT, p))); axs[r, k].axis("off")
        axs[r, 0].set_title(c, fontsize=8, loc="left")
    save(fig, "fig_near_duplicate_examples")

if len(bx):
    fig, ax = plt.subplots(figsize=(5, 3))
    for fname, sub in bx.groupby("folder"):
        ax.hist(sub.side_px, bins=np.logspace(0, 3, 40), histtype="step", label=fname)
    ax.axvline(1024 / 224 * 8, ls="--", c="k", lw=0.8); ax.text(1024/224*8, ax.get_ylim()[1]*0.8, " 8 px @224", fontsize=7)
    ax.set_xscale("log"); ax.set_xlabel("Lesion box side at 1024 px (sqrt(w*h))"); ax.set_ylabel("Boxes"); ax.legend(fontsize=7)
    save(fig, "fig_lesion_box_sizes")

# %% [markdown]
# ## 8. Save outputs

# %%
# ---------------------------------------------------------------- 8. save
df["phash"] = df.phash.map(lambda v: f"{int(v):016x}")
df["dt"] = df.dt.astype(str)
df.drop(columns=["path"]).to_csv(f"{OUT}/folds.csv", index=False)
df[["path"]].to_csv(f"{OUT}/source_paths.csv", index=False)
pd.DataFrame(cross_class_pairs, columns=["a", "b", "dist"]).assign(
    a_path=lambda d: df.cache_path.values[d.a], b_path=lambda d: df.cache_path.values[d.b],
    a_cls=lambda d: df.cls.values[d.a], b_cls=lambda d: df.cls.values[d.b]).to_csv(f"{OUT}/cross_class_near_duplicates.csv", index=False)

def jsonable(o):
    if isinstance(o, dict): return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    return o
json.dump(jsonable(stats), open(f"{OUT}/audit_stats.json", "w"), indent=1)
print(json.dumps(jsonable({k: v for k, v in stats.items() if not isinstance(v, dict)}), indent=1))
log("done")

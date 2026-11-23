# %% [markdown]
# # RLD 09: Explainable AI (Grad-CAM) and leakage test
#
# Three questions, each answered with a statistic, not only a picture:
# 1. **Is the random split wrong?** Train ConvNeXtV2-T on a random split (P0) and on the grouped split (P1).
#    Inside the P0 test set, compare images that have a near-copy in training with images that do not.
# 2. **Why is ConvNeXtV2-T better than a small model?** Train ConvNeXtV2-T (best), Swin-T (statistically tied) and
#    EfficientNet-B0 (weakest) on the same grouped fold, and explain their decisions with Grad-CAM.
# 3. **Do the explanations mean anything?**
#    * *Alignment*: share of Grad-CAM energy inside the expert lesion boxes, against the chance level
#      (the share of the image the boxes cover).
#    * *Faithfulness*: deleting the 5 most important Grad-CAM cells should hurt the prediction more than
#      deleting 5 random cells.
#    * *Shortcut*: share of energy on the image border (background), against the chance level.
#
# All CIs and p-values use a **group bootstrap** (near-duplicate groups are resampled, never single images).
# Part A (GPU) writes one CSV row per image and model; Part B (analysis) only reads those files.

# %%
import os, glob, json, time, random, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch, torch.nn as nn, torch.nn.functional as F, timm
import torchvision.transforms as T
from PIL import Image, ImageOps
from concurrent.futures import ThreadPoolExecutor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
T0 = time.time()
OUT = "/kaggle/working"; FIG = f"{OUT}/figs"; os.makedirs(FIG, exist_ok=True)
CLASSES = ["Healthy", "Blast", "Brown Spot", "Leaf Smut", "Rice Tungro", "Sheath Blight"]
SHORT = ["Healthy", "Blast", "BrownSpot", "LeafSmut", "Tungro", "ShBlight"]
dev = torch.device("cuda")
EPOCHS, BS, LR, WD, SIZE, CACHE = 12, 32, 1e-4, 0.05, 224, 256
TIME_BUDGET_H = 9                       # no new training run starts after 9 h (Kaggle limit is 12 h)
RUNS = [  # (run name, timm model, split column)
    ("convnext_P1", "convnextv2_tiny.fcmae_ft_in22k_in1k", "fold_P1"),
    ("swin_P1", "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k", "fold_P1"),
    ("effb0_P1", "efficientnet_b0.ra_in1k", "fold_P1"),
    ("convnext_P0", "convnextv2_tiny.fcmae_ft_in22k_in1k", "fold_P0"),
]
TEST_FOLD = 0

def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{FIG}/{name}.png", dpi=150); fig.savefig(f"{FIG}/{name}.pdf"); plt.show()

def find(pattern):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    assert hits, f"input file not found: {pattern}"
    return hits[0]

print(torch.cuda.get_device_name(0), "| timm", timm.__version__)

# %% [markdown]
# ## Part A1. Data: image list, lesion boxes and a 256 px image cache in RAM
# Decoding the 1024 px JPEGs once (with threads, no worker processes) keeps training simple and fast.

# %%
df = pd.read_csv(find("folds.csv"))
boxes = pd.read_csv(find("boxes_v2_remapped.csv"))

def norm_class(s):
    s = s.lower().replace("_", " ").strip()
    return next((c for c in CLASSES if s == c.lower()), None)

paths = {}
for p in glob.glob("/kaggle/input/**/*.*", recursive=True):
    if "rld-0" in p or not p.lower().endswith((".jpg", ".jpeg", ".png")): continue
    if any("visual" in q.lower() or q.lower().startswith("annotated images") for q in p.split(os.sep)): continue
    c = norm_class(os.path.basename(os.path.dirname(p)))
    if c: paths[(c, os.path.splitext(os.path.basename(p))[0].lower().replace(" ", "_"))] = p
df["img"] = [paths.get((c, s)) for c, s in zip(df.cls, df.stem)]
assert df.img.notna().all(), "some images not found"
BOX = {k: g[["xc", "yc", "w", "h"]].values for k, g in boxes.groupby(["cls", "stem"])}

def load(path):
    im = Image.open(path); im.draft("RGB", (CACHE, CACHE))
    return np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((CACHE, CACHE), Image.BICUBIC))

t = time.time()
with ThreadPoolExecutor(8) as ex:
    IMGS = np.stack(list(ex.map(load, df.img)))
print(f"cache {IMGS.shape}, {IMGS.nbytes / 1e9:.1f} GB, {time.time() - t:.0f} s")

def box_mask(i, size=SIZE, grow=1.5, min_px=8):
    """Binary mask of the (enlarged) lesion boxes of image i at `size` px; None if the image has no boxes."""
    bx = BOX.get((df.cls[i], df.stem[i]))
    if bx is None: return None
    m = np.zeros((size, size), bool)
    for xc, yc, w, h in bx:
        hw, hh = max(grow * w * size, min_px) / 2, max(grow * h * size, min_px) / 2
        m[int(max(0, yc * size - hh)):int(np.ceil(yc * size + hh)), int(max(0, xc * size - hw)):int(np.ceil(xc * size + hw))] = True
    return m

# %% [markdown]
# ## Part A2. Training (identical recipe for every model)
# AdamW (lr 1e-4, weight decay 0.05), one-cycle cosine schedule, 12 epochs, batch 32, mixed precision, label
# smoothing 0.1. Augmentation: random resized crop, flips, rotation, colour jitter. 10% of the training groups are
# held out to pick the best epoch; the test fold is never used for any choice.

# %%
class DS(torch.utils.data.Dataset):
    def __init__(self, idx, train, mean, std):
        self.idx, self.y = idx, df.label.values[idx]
        aug = [T.RandomResizedCrop(SIZE, scale=(0.6, 1.0), antialias=True), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
               T.RandomRotation(20), T.ColorJitter(0.2, 0.2, 0.2, 0.03)] if train else [T.Resize((SIZE, SIZE), antialias=True)]
        self.tf = T.Compose(aug + [T.ConvertImageDtype(torch.float32), T.Normalize(mean, std)])
    def __len__(self): return len(self.idx)
    def __getitem__(self, k):
        return self.tf(torch.from_numpy(IMGS[self.idx[k]]).permute(2, 0, 1)), int(self.y[k])

def loader(idx, train, model):
    cfg = timm.data.resolve_data_config({}, model=model)
    return torch.utils.data.DataLoader(DS(idx, train, cfg["mean"], cfg["std"]), BS, shuffle=train, drop_last=train, num_workers=0)

@torch.no_grad()
def predict(model, dl):
    model.eval()
    with torch.autocast("cuda", dtype=torch.float16):
        return torch.cat([model(x.to(dev)).float().softmax(1).cpu() for x, _ in dl]).numpy()

def train_run(name, arch, split, smoke=False):
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    tr_all = np.where(df[split] != TEST_FOLD)[0]; te = np.where(df[split] == TEST_FOLD)[0]
    a, b = next(GroupShuffleSplit(1, test_size=0.1, random_state=42).split(tr_all, groups=df.group_id.values[tr_all]))
    tr, va = tr_all[a], tr_all[b]
    epochs = EPOCHS
    if smoke: tr, va, te, epochs = tr[:256], va[:64], te[:64], 1
    model = timm.create_model(arch, pretrained=True, num_classes=6, drop_path_rate=0.1).to(dev)
    dl_tr, dl_va, dl_te = loader(tr, True, model), loader(va, False, model), loader(te, False, model)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=epochs * len(dl_tr), pct_start=0.1)
    scaler, crit = torch.amp.GradScaler(), nn.CrossEntropyLoss(label_smoothing=0.1)
    best, hist = -1, []
    for ep in range(epochs):
        model.train(); t, tl = time.time(), 0
        for x, yb in dl_tr:
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(x.to(dev)), yb.to(dev))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tl += loss.item()
        vf1 = f1_score(df.label.values[va], predict(model, dl_va).argmax(1), average="macro")
        hist.append(dict(run=name, epoch=ep + 1, train_loss=tl / len(dl_tr), val_f1=vf1))
        print(f"{name} epoch {ep + 1:2d}  loss {tl / len(dl_tr):.3f}  val macro-F1 {vf1:.3f}  ({time.time() - t:.0f} s)", flush=True)
        if vf1 > best: best = vf1; torch.save(model.state_dict(), f"{OUT}/{name}.pt")
    model.load_state_dict(torch.load(f"{OUT}/{name}.pt"))
    prob = predict(model, dl_te)
    print(f"{name}: TEST macro-F1 {f1_score(df.label.values[te], prob.argmax(1), average='macro'):.4f}")
    return model, te, prob, hist

# %% [markdown]
# ## Part A3. Grad-CAM and the three explanation metrics
# Grad-CAM = ReLU(sum over channels of (mean gradient of the predicted-class score) x (feature map)) on the last
# feature map of each network (7 x 7 cells of 32 px for all three models). It is computed in eval mode, in float32.

# %%
def features_nchw(model, x):
    f = model.forward_features(x)
    model.nhwc = f.shape[1] != model.num_features   # Swin returns (B, H, W, C): channels last
    if model.nhwc:
        assert f.shape[-1] == model.num_features, f.shape
        f = f.permute(0, 3, 1, 2)
    return f

def head(model, f):                                 # forward_head expects the model's own layout
    return model.forward_head(f.permute(0, 2, 3, 1) if model.nhwc else f)

def gradcam(model, x, target=None):
    """Returns (probabilities, CAM normalised to sum 1 on its native grid, pooled embedding)."""
    model.eval()
    f = features_nchw(model, x).detach().requires_grad_(True)
    logits = head(model, f)
    tgt = logits.argmax(1) if target is None else target
    grad, = torch.autograd.grad(logits.gather(1, tgt[:, None]).sum(), f)
    cam = F.relu((grad.mean((2, 3), keepdim=True) * f).sum(1))
    cam = cam / cam.flatten(1).sum(1).clamp_min(1e-8)[:, None, None]
    return logits.softmax(1).detach(), cam.detach(), f.mean((2, 3)).detach()

@torch.no_grad()
def deletion_drop(model, x, cam, pred, k=5, seed=0):
    """Drop in p(predicted class) after blanking the top-k CAM cells vs k random cells (same area)."""
    B, g = cam.shape[0], cam.shape[-1]
    cell = SIZE // g
    def blank(cells):
        m = torch.ones(B, 1, g, g, device=dev)
        m.view(B, -1).scatter_(1, cells, 0.0)
        return x * F.interpolate(m, size=(SIZE, SIZE), mode="nearest")   # 0 = dataset-mean colour after Normalize
    gen = torch.Generator(device=dev).manual_seed(seed)
    top = cam.flatten(1).topk(k, 1).indices
    rnd = torch.rand(B, g * g, generator=gen, device=dev).topk(k, 1).indices
    p0 = model(x).softmax(1).gather(1, pred[:, None])[:, 0]
    pt = model(blank(top)).softmax(1).gather(1, pred[:, None])[:, 0]
    pr = model(blank(rnd)).softmax(1).gather(1, pred[:, None])[:, 0]
    return (p0 - pt).cpu().numpy(), (p0 - pr).cpu().numpy()

def explain(name, model, te):
    rows, cams, embs = [], [], []
    for xb, yb in loader(te, False, model):
        x = xb.to(dev)
        prob, cam, emb = gradcam(model, x)
        pred = prob.argmax(1)
        d_top, d_rnd = deletion_drop(model, x, cam, pred)
        cams.append(cam.cpu().numpy()); embs.append(emb.cpu().numpy())
        for j in range(len(x)):
            rows.append(dict(p_pred=prob[j, pred[j]].item(), pred=pred[j].item(), del_top=d_top[j], del_rnd=d_rnd[j]))
    cams, embs = np.concatenate(cams), np.concatenate(embs)
    g = cams.shape[-1]
    up = F.interpolate(torch.from_numpy(cams)[:, None], size=(SIZE, SIZE), mode="bilinear", align_corners=False)[:, 0].numpy()
    up = up / up.sum((1, 2), keepdims=True)
    ring = np.ones((g, g), bool); ring[1:-1, 1:-1] = False                  # outer ring of CAM cells = image border
    R = pd.DataFrame(rows)
    R.insert(0, "run", name); R.insert(1, "row", te)
    R["stem"], R["cls"], R["label"], R["group_id"] = df.stem.values[te], df.cls.values[te], df.label.values[te], df.group_id.values[te]
    R["correct"] = R.pred == R.label
    R["border_energy"], R["border_chance"] = cams[:, ring].sum(1), ring.mean()
    area, energy, hit = [], [], []
    for j, i in enumerate(te):
        m = box_mask(i)
        if m is None: area.append(np.nan); energy.append(np.nan); hit.append(np.nan); continue
        area.append(m.mean()); energy.append(up[j][m].sum())
        hit.append(float(m.flat[up[j].argmax()]))
    R["box_area"], R["box_energy"], R["pointing_hit"] = area, energy, hit
    np.save(f"{OUT}/cam_{name}.npy", cams.astype(np.float16)); np.save(f"{OUT}/emb_{name}.npy", embs.astype(np.float16))
    return R

# %% [markdown]
# ## Part A4. Smoke test (about 2 minutes): the whole pipeline on a few images, so a bug cannot waste GPU hours

# %%
m_, te_, p_, h_ = train_run("smoke", RUNS[2][1], "fold_P1", smoke=True)
R_ = explain("smoke", m_, te_)
assert len(R_) == len(te_) and R_.box_energy.notna().any() and np.isfinite(R_.del_top).all()
for arch in [RUNS[0][1], RUNS[1][1]]:                 # check the Grad-CAM shapes of the other two architectures
    mm = timm.create_model(arch, pretrained=False, num_classes=6).to(dev)
    _, c_, _ = gradcam(mm, torch.randn(2, 3, SIZE, SIZE, device=dev)); assert c_.shape == (2, 7, 7), (arch, c_.shape)
del m_, mm; torch.cuda.empty_cache()
print("SMOKE OK", R_.head(3).to_string())

# %% [markdown]
# ## Part A5. Full runs (about 15-20 minutes per model on one T4)

# %%
HIST, RES, PROBS = [], [], {}
for name, arch, split in RUNS:
    if (time.time() - T0) / 3600 > TIME_BUDGET_H:
        print("time budget reached, skipping", name); continue
    model, te, prob, hist = train_run(name, arch, split)
    HIST += hist; PROBS[name] = prob
    np.save(f"{OUT}/probs_{name}.npy", prob)
    if split == "fold_P1": RES.append(explain(name, model, te))
    else:                                                    # P0 run: only predictions are needed
        RES.append(pd.DataFrame(dict(run=name, row=te, stem=df.stem.values[te], cls=df.cls.values[te], label=df.label.values[te],
                                     group_id=df.group_id.values[te], pred=prob.argmax(1), p_pred=prob.max(1),
                                     correct=prob.argmax(1) == df.label.values[te])))
    del model; torch.cuda.empty_cache()
    pd.concat(RES).to_csv(f"{OUT}/xai_per_image.csv", index=False); pd.DataFrame(HIST).to_csv(f"{OUT}/train_history.csv", index=False)
print(f"Part A done in {(time.time() - T0) / 60:.0f} min")

# %% [markdown]
# ---
# # Part B. Analysis (reads only `xai_per_image.csv`, `train_history.csv` and the saved CAMs)

# %%
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
R = pd.read_csv(f"{OUT}/xai_per_image.csv"); H = pd.read_csv(f"{OUT}/train_history.csv")
NAMES = {"convnext_P1": "ConvNeXtV2-T", "swin_P1": "Swin-T", "effb0_P1": "EfficientNet-B0", "convnext_P0": "ConvNeXtV2-T (random split)"}
XAI_RUNS = [r for r in ["convnext_P1", "swin_P1", "effb0_P1"] if r in set(R.run)]
rng = np.random.default_rng(42)
NB = 2000

def macro_f1(yt, yp):
    cm = np.bincount(yt * 6 + yp, minlength=36).reshape(6, 6); tp = np.diag(cm); d = cm.sum(0) + cm.sum(1)
    return np.mean(np.where(d > 0, 2 * tp / np.maximum(d, 1), 0))

def gboot(d, stat, n=NB):
    """Group bootstrap of stat(sub-dataframe): resample near-duplicate groups with replacement."""
    rows = d.groupby("group_id").indices; keys = list(rows)
    out = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys))
        out.append(stat(d.iloc[np.concatenate([rows[keys[k]] for k in pick])]))
    return np.array(out)

def summarise(v, point):
    lo, hi = np.percentile(v, [2.5, 97.5]); p = min(1, 2 * min((v <= 0).mean(), (v >= 0).mean()))
    return dict(value=point, ci_lo=lo, ci_hi=hi, p_boot=max(p, 1 / len(v)))

TESTS = []

# %% [markdown]
# ## B1. Training curves

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for r, d in H.groupby("run"):
    axes[0].plot(d.epoch, d.train_loss, "o-", label=NAMES[r]); axes[1].plot(d.epoch, d.val_f1, "o-", label=NAMES[r])
axes[0].set(xlabel="epoch", ylabel="training loss"); axes[1].set(xlabel="epoch", ylabel="inner-validation macro-F1")
axes[1].legend(fontsize=8); save(fig, "xai_training_curves")

# %% [markdown]
# ## B2. Is the random split wrong? (leakage test)
# Left: macro-F1 of the same model trained and tested on a random vs a grouped split.
# Right: inside the **random-split test set**, accuracy on images whose near-duplicate group also appears in training
# ("has a near-copy") vs images without one. If the model generalised, the two would be equal.

# %%
P0 = R[R.run == "convnext_P0"].copy()
train_groups_P0 = set(df.group_id[df.fold_P0 != TEST_FOLD])
P0["has_copy"] = P0.group_id.isin(train_groups_P0)
P1 = R[R.run == "convnext_P1"]
f1p = {k: d for k, d in [("random split (P0)", P0), ("grouped split (P1)", P1)]}
LEAK = {k: summarise(gboot(d, lambda s: macro_f1(s.label.values, s.pred.values), 1000), macro_f1(d.label.values, d.pred.values))
        for k, d in f1p.items()}
acc_diff = gboot(P0, lambda s: s[s.has_copy].correct.mean() - s[~s.has_copy].correct.mean())
LEAK_DIFF = summarise(acc_diff, P0[P0.has_copy].correct.mean() - P0[~P0.has_copy].correct.mean())
# class-adjusted: same comparison with the true class as a covariate (some classes have more bursts)
Xc = np.column_stack([P0.has_copy.astype(float), pd.get_dummies(P0.cls).iloc[:, 1:].values.astype(float)])
lr = LogisticRegression(C=1e3, max_iter=2000).fit(Xc, P0.correct)
OR_copy = float(np.exp(lr.coef_[0][0]))
TESTS.append(dict(question="random split inflates?", test="accuracy(has near-copy) - accuracy(no near-copy), P0 test set",
                  **LEAK_DIFF, extra=f"class-adjusted odds ratio {OR_copy:.2f}; n copy/no copy = {P0.has_copy.sum()}/{(~P0.has_copy).sum()}"))
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for i, (k, v) in enumerate(LEAK.items()):
    axes[0].bar(i, v["value"], yerr=[[v["value"] - v["ci_lo"]], [v["ci_hi"] - v["value"]]], capsize=6, color=["firebrick", "seagreen"][i])
    axes[0].text(i, v["ci_hi"] + 0.01, f"{v['value']:.3f}", ha="center")
axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(LEAK.keys()); axes[0].set(ylim=(0, 1), ylabel="macro-F1 (95% CI)", title="Same model, two splits")
accs = [P0[P0.has_copy].correct.mean(), P0[~P0.has_copy].correct.mean()]
axes[1].bar(["has a near-copy\nin training", "no near-copy\nin training"], accs, color=["firebrick", "grey"])
for i, a in enumerate(accs): axes[1].text(i, a + 0.01, f"{a:.3f}\n(n={[P0.has_copy.sum(), (~P0.has_copy).sum()][i]})", ha="center", fontsize=9)
axes[1].set(ylim=(0, 1.1), ylabel="accuracy", title=f"Random-split test images\ndifference {LEAK_DIFF['value']:+.3f} "
            f"[{LEAK_DIFF['ci_lo']:+.3f}, {LEAK_DIFF['ci_hi']:+.3f}]")
save(fig, "xai_leakage_test")
print(LEAK, LEAK_DIFF, "class-adjusted OR", OR_copy)

# %% [markdown]
# ## B3. The three retrained models on the same grouped test fold (paired comparison)

# %%
M = {r: R[R.run == r].reset_index(drop=True) for r in XAI_RUNS}
base = M["convnext_P1"]
for r in XAI_RUNS[1:]:
    both = base[["group_id", "label"]].assign(pa=base.pred, pb=M[r].pred)
    d = gboot(both, lambda s: macro_f1(s.label.values, s.pa.values) - macro_f1(s.label.values, s.pb.values))
    TESTS.append(dict(question="which model is better?", test=f"macro-F1 ConvNeXtV2-T - {NAMES[r]} (fold 0, paired)",
                      **summarise(d, macro_f1(base.label.values, base.pred.values) - macro_f1(base.label.values, M[r].pred.values)), extra=""))
print(pd.DataFrame({NAMES[r]: dict(macro_f1=macro_f1(M[r].label.values, M[r].pred.values), acc=M[r].correct.mean()) for r in XAI_RUNS}).T.round(4))

# %% [markdown]
# ## B4. Grad-CAM gallery
# Rows: classes. For each class one correctly and one wrongly classified test image (ConvNeXtV2-T), each shown with the
# Grad-CAM of the three models. Green rectangles = expert lesion boxes.

# %%
CAM = {r: np.load(f"{OUT}/cam_{r}.npy").astype(np.float32) for r in XAI_RUNS}

def overlay(ax, row_pos, run, title):
    i = int(M[run].row[row_pos])
    ax.imshow(IMGS[i]); c = CAM[run][row_pos]
    ax.imshow(c / c.max(), cmap="jet", alpha=0.45, extent=(0, CACHE, CACHE, 0), interpolation="bicubic")
    for xc, yc, w, h in BOX.get((df.cls[i], df.stem[i]), []):
        ax.add_patch(plt.Rectangle(((xc - w / 2) * CACHE, (yc - h / 2) * CACHE), w * CACHE, h * CACHE, fill=False, ec="lime", lw=1))
    ax.set_title(title, fontsize=8); ax.axis("off")

picks = []
for c in range(6):
    for ok in (True, False):
        cand = np.where((base.label == c) & (base.correct == ok))[0]
        if len(cand): picks.append((c, ok, rng.choice(cand)))
fig, axes = plt.subplots(len(picks), len(XAI_RUNS) + 1, figsize=(2.6 * (len(XAI_RUNS) + 1), 2.6 * len(picks)))
for a, (c, ok, pos) in enumerate(picks):
    i = int(base.row[pos]); axes[a, 0].imshow(IMGS[i]); axes[a, 0].axis("off")
    axes[a, 0].set_title(f"{SHORT[c]} ({'correct' if ok else 'wrong'})", fontsize=8)
    for b, r in enumerate(XAI_RUNS):
        overlay(axes[a, b + 1], pos, r, f"{NAMES[r]}: {SHORT[int(M[r].pred[pos])]} ({M[r].p_pred[pos]:.2f})")
save(fig, "xai_gradcam_gallery")

# %% [markdown]
# ## B5. Do the models look at the lesions? (alignment with expert boxes, diseased images only)
# * **Energy in boxes** = share of Grad-CAM inside the (enlarged) boxes; **chance** = share of the image the boxes cover.
#   A model that ignores lesions would score at chance. We report the mean difference (energy - chance).
# * **Pointing game** = the hottest pixel falls inside a box; chance = box area.

# %%
rows = []
for r in XAI_RUNS:
    d = M[r][M[r].box_energy.notna()]
    for metric, a, b in [("energy in boxes", "box_energy", "box_area"), ("pointing game", "pointing_hit", "box_area")]:
        v = gboot(d, lambda s: (s[a] - s[b]).mean(), 1000)
        rows.append(dict(model=NAMES[r], metric=metric, observed=d[a].mean(), chance=d[b].mean(), **summarise(v, (d[a] - d[b]).mean())))
AL = pd.DataFrame(rows); print(AL.round(4).to_string(index=False))
for _, x in AL.iterrows():
    TESTS.append(dict(question="does the model look at lesions?", test=f"{x.metric} - chance, {x.model}",
                      **{k: x[k] for k in ["value", "ci_lo", "ci_hi", "p_boot"]}, extra=f"observed {x.observed:.3f} vs chance {x.chance:.3f}"))
for r in XAI_RUNS[1:]:                              # paired: ConvNeXtV2-T vs the others on the same images
    d = base[base.box_energy.notna()][["group_id"]].assign(a=base.box_energy, b=M[r].box_energy)
    TESTS.append(dict(question="does the better model look at lesions more?", test=f"energy in boxes ConvNeXtV2-T - {NAMES[r]}",
                      **summarise(gboot(d, lambda s: (s.a - s.b).mean(), 1000), (d.a - d.b).mean()), extra=""))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, metric in zip(axes, ["energy in boxes", "pointing game"]):
    d = AL[AL.metric == metric]; x = np.arange(len(d))
    ax.bar(x - 0.2, d.observed, 0.4, label="model", color="steelblue")
    ax.bar(x + 0.2, d.chance, 0.4, label="chance (box area)", color="lightgrey")
    for k, (_, q) in enumerate(d.iterrows()):
        ax.text(k - 0.2, q.observed + 0.01, f"+{q['value']:.3f}\n[{q.ci_lo:.3f}, {q.ci_hi:.3f}]", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(d.model); ax.set(title=metric, ylim=(0, max(d.observed.max(), d.chance.max()) * 1.35)); ax.legend(fontsize=8)
save(fig, "xai_alignment")

# %% [markdown]
# ## B6. Are wrong predictions explained by not looking at the lesions?
# Per class, energy-in-box lift (energy / chance) for correct vs wrong predictions of ConvNeXtV2-T. A class-adjusted
# logistic regression (error ~ log lift + class) gives one odds ratio with a group-bootstrap CI.

# %%
d = base[base.box_energy.notna()].copy()
d["log_lift"] = np.log((d.box_energy + 1e-4) / d.box_area)
fig, ax = plt.subplots(figsize=(9, 4))
sns.boxplot(data=d, x="cls", y="log_lift", hue="correct", order=CLASSES[1:], showfliers=False, ax=ax, palette={True: "seagreen", False: "firebrick"})
ax.axhline(0, c="k", ls="--", lw=1); ax.set(xlabel="", ylabel="log(energy in boxes / chance)", title="ConvNeXtV2-T: correct vs wrong")
save(fig, "xai_correct_vs_wrong")

def or_lift(s):
    X = np.column_stack([(s.log_lift - d.log_lift.mean()) / d.log_lift.std(), pd.get_dummies(s.cls).reindex(columns=CLASSES[2:], fill_value=0).values.astype(float)])
    return LogisticRegression(C=1e3, max_iter=2000).fit(X, ~s.correct.values).coef_[0][0]
b_or = gboot(d, or_lift, 300)
TESTS.append(dict(question="are errors explained by looking away from lesions?", test="odds ratio of an error per +1 SD log lift (class-adjusted)",
                  value=float(np.exp(or_lift(d))), ci_lo=float(np.exp(np.percentile(b_or, 2.5))), ci_hi=float(np.exp(np.percentile(b_or, 97.5))),
                  p_boot=max(1 / len(b_or), min(1, 2 * min((b_or <= 0).mean(), (b_or >= 0).mean()))), extra="OR < 1: looking at lesions lowers the error risk"))

# %% [markdown]
# ## B7. Is Grad-CAM faithful? (deletion test)
# Blank the 5 hottest Grad-CAM cells (of 49) or 5 random cells and measure the drop in the predicted-class probability.
# A faithful explanation causes a larger drop than random. Paired per image, group bootstrap.

# %%
rows = []
for r in XAI_RUNS:
    v = gboot(M[r], lambda s: (s.del_top - s.del_rnd).mean(), 1000)
    rows.append(dict(model=NAMES[r], drop_top=M[r].del_top.mean(), drop_random=M[r].del_rnd.mean(), **summarise(v, (M[r].del_top - M[r].del_rnd).mean())))
FA = pd.DataFrame(rows); print(FA.round(4).to_string(index=False))
for _, x in FA.iterrows():
    TESTS.append(dict(question="is Grad-CAM faithful?", test=f"drop(top-5 cells) - drop(5 random cells), {x.model}",
                      **{k: x[k] for k in ["value", "ci_lo", "ci_hi", "p_boot"]}, extra=f"{x.drop_top:.3f} vs {x.drop_random:.3f}"))
fig, ax = plt.subplots(figsize=(7, 4)); x = np.arange(len(FA))
ax.bar(x - 0.2, FA.drop_top, 0.4, label="blank top-5 Grad-CAM cells", color="darkorange")
ax.bar(x + 0.2, FA.drop_random, 0.4, label="blank 5 random cells", color="lightgrey")
ax.set_xticks(x); ax.set_xticklabels(FA.model); ax.set(ylabel="drop in predicted-class probability", title="Deletion test (higher = more faithful)")
ax.legend(fontsize=8); save(fig, "xai_deletion")

# %% [markdown]
# ## B8. Shortcut check: how much attention goes to the image border (background)?
# The outer ring of the 7 x 7 grid is 24 of 49 cells (49%). Energy well above that means the model relies on background.

# %%
rows = []
for r in XAI_RUNS:
    v = gboot(M[r], lambda s: (s.border_energy - s.border_chance).mean(), 1000)
    rows.append(dict(model=NAMES[r], border=M[r].border_energy.mean(), chance=M[r].border_chance.mean(),
                     border_correct=M[r][M[r].correct].border_energy.mean(), border_wrong=M[r][~M[r].correct].border_energy.mean(),
                     **summarise(v, (M[r].border_energy - M[r].border_chance).mean())))
BO = pd.DataFrame(rows); print(BO.round(4).to_string(index=False))
for _, x in BO.iterrows():
    TESTS.append(dict(question="does the model use the background?", test=f"border energy - chance, {x.model}",
                      **{k: x[k] for k in ["value", "ci_lo", "ci_hi", "p_boot"]}, extra=f"correct {x.border_correct:.3f} / wrong {x.border_wrong:.3f}"))
fig, ax = plt.subplots(figsize=(7, 4)); x = np.arange(len(BO))
ax.bar(x - 0.27, BO.border_correct, 0.27, label="correct predictions", color="seagreen")
ax.bar(x, BO.border_wrong, 0.27, label="wrong predictions", color="firebrick")
ax.axhline(BO.chance.iloc[0], c="k", ls="--", label="chance (uniform map)")
ax.set_xticks(x); ax.set_xticklabels(BO.model); ax.set(ylabel="share of Grad-CAM on the border", title="Attention on the background")
ax.legend(fontsize=8); save(fig, "xai_border")

# %% [markdown]
# ## B9. What has the network learned? (t-SNE of ConvNeXtV2-T embeddings, grouped test fold)

# %%
E = np.load(f"{OUT}/emb_convnext_P1.npy").astype(np.float32)
Z = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(E)
dev_ = df.device.values[base.row]
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
for c in range(6):
    s = base.label == c; axes[0].scatter(Z[s, 0], Z[s, 1], s=4, label=SHORT[c])
axes[0].legend(markerscale=3, fontsize=8); axes[0].set_title("coloured by true class")
axes[1].scatter(Z[base.correct, 0], Z[base.correct, 1], s=4, c="lightgrey", label="correct")
axes[1].scatter(Z[~base.correct, 0], Z[~base.correct, 1], s=6, c="firebrick", label="wrong"); axes[1].legend(markerscale=3)
axes[1].set_title("errors lie between the spot-disease clusters")
for k in np.unique(dev_):
    s = dev_ == k; axes[2].scatter(Z[s, 0], Z[s, 1], s=4, label=k)
axes[2].legend(markerscale=3, fontsize=8); axes[2].set_title("coloured by file-name convention (device)")
for ax in axes: ax.set_xticks([]); ax.set_yticks([])
save(fig, "xai_tsne")

# %% [markdown]
# ## B10. Summary of all tests

# %%
TT = pd.DataFrame(TESTS); TT.to_csv(f"{OUT}/xai_tests.csv", index=False)
pd.set_option("display.max_colwidth", 90); pd.set_option("display.width", 250)
print(TT.round(4).to_string(index=False))
json.dump(dict(leak=LEAK, leak_diff=LEAK_DIFF, or_copy=OR_copy, alignment=AL.to_dict("records"), faithfulness=FA.to_dict("records"),
               border=BO.to_dict("records")), open(f"{OUT}/xai_summary.json", "w"), indent=1, default=float)
for f in glob.glob(f"{OUT}/*.pt"): os.remove(f)      # checkpoints are large; keep them only if needed
print(f"total {(time.time() - T0) / 60:.0f} min")

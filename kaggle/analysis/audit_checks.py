"""Model-free and P1-OOF checks added in the 2026-11-22 review (run: python analysis/audit_checks.py).
Reads 01_audit_folds/output/{folds.csv,cross_class_near_duplicates.csv} and 11_models/output/runs/*.npz."""
import json, numpy as np, pandas as pd
R = "01_audit_folds/output"
f = pd.read_csv(f"{R}/folds.csv"); c = pd.read_csv(f"{R}/cross_class_near_duplicates.csv"); n = len(f)
out = {}
H = np.array([int(x, 16) for x in f.phash], dtype=np.uint64)
def pc(x): return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
D = np.zeros((n, n), dtype=np.uint8)
for s in range(0, n, 500): D[s:s+500] = pc((H[s:s+500, None] ^ H[None, :]).reshape(-1)).reshape(-1, n)
cls = np.asarray(f.cls.astype(object)); p0, p1 = f.fold_P0.values, f.fold_P1.values
dt = pd.to_datetime(f.dt); tv = dt.values

# (A) sensitivity of the group definition (hash threshold, session gap)
def groups(thr, gap):
    par = np.arange(n)
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for a in range(n):
        for b in np.where((D[a] <= thr) & (cls == cls[a]) & (np.arange(n) > a))[0]:
            ra, rb = find(a), find(b)
            if ra != rb: par[rb] = ra
    if gap is not None:
        for k_ in np.unique(cls):
            idx = np.where((cls == k_) & dt.notna().values)[0]; idx = idx[np.argsort(tv[idx])]
            g = np.diff(tv[idx]).astype("timedelta64[s]").astype(float)
            for k in np.where(g <= gap)[0]:
                ra, rb = find(idx[k]), find(idx[k+1])
                if ra != rb: par[rb] = ra
    return pd.factorize(np.array([find(i) for i in range(n)]))[0]
rows = []
for thr, gap in [(8, None), (8, 2), (4, 10), (8, 10), (12, 10), (8, 60)]:
    gid = groups(thr, gap); sz = pd.Series(gid).value_counts()
    leak = sum(pd.Series(gid[p0 == k]).isin(set(gid[p0 != k])).sum() for k in range(5)) / n
    rows.append(dict(hash_thr=thr, gap_s=gap, groups=len(sz), singletons=int((sz == 1).sum()), largest=int(sz.max()), P0_leak=round(leak, 3)))
pd.DataFrame(rows).to_csv("analysis/group_sensitivity.csv", index=False); print(pd.DataFrame(rows))

# (B) residual similarity of P1 test images to training images
def nn(fold, thr, same):
    o = []
    for k in range(5):
        te, tr = np.where(fold == k)[0], np.where(fold != k)[0]
        d = D[np.ix_(te, tr)].astype(int)
        if same: d = np.where(cls[te][:, None] == cls[tr][None, :], d, 99)
        o.append(d.min(1) <= thr)
    return float(np.concatenate(o).mean())
out["hash_neighbour_share"] = {str(t): dict(P0_any=nn(p0, t, False), P1_any=nn(p1, t, False), P1_same=nn(p1, t, True)) for t in (4, 8, 12, 16)}
# same-class training image captured within W seconds (P1)
cls_i = pd.factorize(cls)[0]
for W in (10, 60):
    hit = np.zeros(n, bool)
    for k in range(5):
        te, tr = np.where(p1 == k)[0], np.where(p1 != k)[0]
        for c_ in range(6):
            a = te[cls_i[te] == c_ & np.isfinite(tv[te].astype("datetime64[s]").astype(float))] if False else te[cls_i[te] == c_]
            b = tr[cls_i[tr] == c_]
            ta = tv[a].astype("datetime64[s]").astype(float); tb = np.sort(tv[b].astype("datetime64[s]").astype(float))
            ok = ~np.isnan(ta)
            j = np.searchsorted(tb, ta[ok]); lo = np.abs(ta[ok] - tb[np.clip(j-1, 0, len(tb)-1)]); hi = np.abs(ta[ok] - tb[np.clip(j, 0, len(tb)-1)])
            hit[a[ok]] = np.minimum(lo, hi) <= W
    out[f"P1_same_class_train_within_{W}s"] = float(hit.mean())

# (C) cross-class pairs: placement across P1 folds
part = {}
for a, b in zip(c.a, c.b): part.setdefault(a, []).append(b); part.setdefault(b, []).append(a)
imgs = np.array(sorted(part)); other = np.array([any(p1[q] != p1[i] for q in part[i]) for i in imgs])
out["cross_class"] = dict(images=len(imgs), partner_in_other_fold=int(other.sum()), partner_same_fold=int((~other).sum()))

# (D) folder vs partner agreement, split by partner placement (ConvNeXtV2-T, P1 OOF)
y = f.label.values
pred = np.full(n, -1)
for k in range(5):
    z = np.load(f"11_models/output/runs/ConvNeXtV2-T_f{k}.npz"); pred[z["te"]] = z["prob"].argmax(1)
def agree(mask):
    ii = imgs[mask]; fol = np.mean([pred[i] == y[i] for i in ii]); par = np.mean([any(pred[i] == y[q] for q in part[i]) for i in ii])
    return dict(n=int(len(ii)), folder=float(fol), partner=float(par))
out["agreement_ConvNeXtV2-T"] = dict(partner_in_training=agree(other), partner_in_same_test_fold=agree(~other))

# (E) device vs resolution vs date
f["res"] = f.Original_Width_px.astype(str) + "x" + f.Original_Height_px.astype(str)
ct = pd.crosstab(f.device, f.res); out["device_by_resolution_top"] = ct.loc[:, ct.sum().sort_values(ascending=False).index[:4]].to_dict()
out["device_by_date"] = pd.crosstab(f.date.astype(str), f.device).to_dict()
p3 = f.P3_split.values
out["P3_purged_by_class"] = pd.Series(cls[p3 == "purged"]).value_counts().to_dict()
json.dump(out, open("analysis/audit_checks.json", "w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str)[:4500])

# ---------------------------------------------------------------- review additions (2026-11-22, part 2)
import networkx as nx
Gx = nx.Graph(); Gx.add_edges_from(zip(c.a, c.b))
mm = nx.max_weight_matching(Gx, maxcardinality=True)
out2 = dict(pair_graph_components=nx.number_connected_components(Gx), pair_graph_max_matching=len(mm), pairs=len(c))
# agreement for all seven models; fold membership taken from the npz 'te' field
MODELS = ["ConvNeXtV2-T", "Swin-T", "DINOv2_ViT-S", "ResNet-50", "EfficientNetV2-S", "EfficientNet-B0", "MobileNetV3-L"]
import glob, os
fold_of = np.full(n, -1)
for k in range(5):
    fold_of[np.load(f"11_models/output/runs/ConvNeXtV2-T_f{k}.npz")["te"]] = k
other2 = np.array([any(fold_of[q] != fold_of[i] for q in part[i]) for i in imgs])
rows = []
for m in MODELS:
    fs = sorted(glob.glob(f"11_models/output/runs/{m}_f[0-9].npz"))
    if len(fs) != 5:
        alt = [x for x in glob.glob(f"11_models/output/runs/*_f[0-9].npz") if os.path.basename(x).lower().startswith(m.lower().replace("_", "")[:6])]
        fs = sorted(alt) if len(alt) == 5 else fs
    if len(fs) != 5: rows.append(dict(model=m, note="npz missing")); continue
    pr = np.full(n, -1)
    for fpath in fs:
        z = np.load(fpath); pr[z["te"]] = z["prob"].argmax(1)
    def cnt(mask):
        ii = imgs[mask]
        return dict(n=int(len(ii)), folder=int(sum(pr[i] == y[i] for i in ii)), partner=int(sum(any(pr[i] == y[q] for q in part[i]) for i in ii)))
    rows.append(dict(model=m, partner_in_training=cnt(other2), partner_in_same_test_fold=cnt(~other2)))
out2["agreement_counts"] = rows
# P3 purge: were the 596 purged images linked to test images by hash (<=8 bits, same class) or only by time?
te3 = np.where(p3 == "test")[0]; pu = np.where(p3 == "purged")[0]
gid8 = f.group_id.values
hash_link = [bool(((D[i, te3] <= 8) & (cls[te3] == cls[i])).any()) for i in pu]
same_group = [bool(np.isin(gid8[i], gid8[te3])) for i in pu]
out2["P3_purged"] = dict(n=int(len(pu)), with_hash_link_to_test=int(sum(hash_link)), in_group_with_test=int(sum(same_group)))
json.dump(out2, open("analysis/audit_checks_part2.json", "w"), indent=1, default=str)
print(json.dumps(out2, indent=1, default=str))

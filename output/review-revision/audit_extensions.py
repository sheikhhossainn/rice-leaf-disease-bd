"""Audit completed extension runs and summarize only complete three-seed contrasts."""
from pathlib import Path
import importlib.util
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "output/kaggle-extension"
CHECKER_PATH = HERE / "verify_extensions.py"
spec = importlib.util.spec_from_file_location("verify_extensions", CHECKER_PATH)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)

manifest = checker.d
state_path = OUT / "state.json"
snapshot_path = OUT / "state_snapshot.json"
if state_path.exists():
    state = json.loads(state_path.read_text())
elif snapshot_path.exists():
    state = json.loads(snapshot_path.read_text())
else:
    raise FileNotFoundError("Neither state.json nor state_snapshot.json exists")
if "done" not in state:
    state["done"] = state.get("completed_classification_jobs", state.get("completed_runs", []))
if "active" not in state:
    state["active"] = state.get("running", [])
if "queue" not in state:
    state["queue"] = state.get("pending", [])
if "errors" not in state:
    state["errors"] = state.get("failed", [])
hashes = np.array([int(str(value), 16) for value in manifest.phash], dtype=np.uint64)
labels = manifest.label.to_numpy()
cross_label = []
for i in range(len(manifest) - 1):
    js = np.arange(i + 1, len(manifest))
    keep = (labels[js] != labels[i]) & (np.bitwise_count(hashes[js] ^ hashes[i]) <= 8)
    cross_label.extend((i, int(j)) for j in js[keep])
assert len(cross_label) == 139, len(cross_label)

expected = {
    f"rld-review-{protocol}-s{seed}"
    for protocol in ("crossclass", "group2")
    for seed in range(3)
} | {
    f"rld-review-{model}-random-s{seed}"
    for model in ("resnet", "swin")
    for seed in range(3)
}
done = state["done"]
assert len(done) == len(set(done)), "state has duplicate completed jobs"
assert set(done) <= expected, sorted(set(done) - expected)
active, queue = state["active"], state["queue"]
assert len(active) == len(set(active)) and len(queue) == len(set(queue))
assert not (set(done) & set(active) or set(done) & set(queue) or set(active) & set(queue))
assert set(done) | set(active) | set(queue) <= expected

rows, fold_maps, group_maps, role_maps, model_roles = [], {}, {}, {}, {}
for job in state["done"]:
    tag = job.removeprefix("rld-review-")
    if tag.startswith(("crossclass-", "group2-")):
        model, protocol, seed = "ConvNeXtV2-T", tag.rsplit("-", 1)[0], int(tag[-1])
    elif tag.startswith(("resnet-random-", "swin-random-")):
        model = "ResNet-50" if tag.startswith("resnet") else "Swin-T"
        protocol, seed = "random", int(tag[-1])
    else:
        continue
    run = OUT / job
    row = checker.check(run, model, protocol, seed)
    m = pd.read_csv(run / "review_manifest.csv")
    folds = m.fold_review.to_numpy()
    fold_key = (model, protocol)
    if fold_key in fold_maps:
        assert np.array_equal(fold_maps[fold_key], folds), (job, "fold assignment changed across seeds")
        assert np.array_equal(group_maps[fold_key], m.review_group.to_numpy()), (
            job, "group membership changed across seeds")
    else:
        fold_maps[fold_key] = folds.copy()
        group_maps[fold_key] = m.review_group.to_numpy().copy()
    if protocol == "crossclass":
        assert m.groupby("group_id").review_group.nunique().max() == 1, (
            job, "10-second/hash groups split across cross-label groups")
        for i, j in cross_label:
            assert m.review_group.iloc[i] == m.review_group.iloc[j], (job, "cross-label pair not grouped")
            assert folds[i] == folds[j], (job, "cross-label pair crosses test folds")
    if protocol == "group2":
        assert m.groupby("review_group").group_id.nunique().max() == 1, (
            job, "2-second groups are not nested in primary 10-second/hash groups")
    # Every hash edge and consecutive temporal edge required by each protocol
    # must be contained within its assigned connected component.
    dt = pd.to_datetime(m.dt, format="mixed")
    h = np.array([int(str(value), 16) for value in m.phash], dtype=np.uint64)
    if protocol in ("group2", "crossclass"):
        gap = 2 if protocol == "group2" else 10
        ordered = m.assign(_time=dt).sort_values(["cls", "_time"], kind="stable")
        for _, part in ordered.groupby("cls", sort=False):
            ix = part.index.to_numpy()
            times = dt.iloc[ix].to_numpy()
            for a, b, ta, tb in zip(ix[:-1], ix[1:], times[:-1], times[1:]):
                if (tb - ta) / np.timedelta64(1, "s") <= gap:
                    assert m.review_group.iloc[a] == m.review_group.iloc[b], (
                        job, "consecutive same-class temporal edge split")
        for i in range(len(m) - 1):
            js = np.arange(i + 1, len(m))
            same = labels[js] == labels[i]
            near = np.bitwise_count(h[js] ^ h[i]) <= 8
            if protocol == "crossclass":
                same[:] = True
            for j in js[same & near]:
                assert m.review_group.iloc[i] == m.review_group.iloc[j], (
                    job, "required hash edge split")
    if protocol in ("group2", "crossclass"):
        role_groups = []
        for f in range(5):
            z = np.load(run / f"runs/roles_f{f}.npz")
            parts = [set(m.review_group.iloc[z[k]].tolist()) for k in ("train", "validation", "test")]
            assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]), (
                job, f, "group crosses fitting, validation or test")
            assert set.union(*parts) == set(m.review_group), (job, f, "incomplete grouped roles")
            role_groups.append(tuple(frozenset(x) for x in parts))
        rk = (model, protocol)
        if rk in role_maps:
            assert role_maps[rk] == role_groups, (job, "inner group roles changed across seeds")
        else:
            role_maps[rk] = role_groups
    if protocol == "random":
        roles = []
        for f in range(5):
            z = np.load(run / f"runs/roles_f{f}.npz")
            roles.append(tuple(z[k].copy() for k in ("train", "validation", "test")))
        if model in model_roles:
            for old, new in zip(model_roles[model], roles):
                assert all(np.array_equal(x, y) for x, y in zip(old, new)), (job, "random roles differ by seed")
        model_roles.setdefault(model, roles)
    rows.append(row)

detail = pd.DataFrame(rows).sort_values(["protocol", "model", "seed"])
summary = []
for (model, protocol), group in detail.groupby(["model", "protocol"]):
    if set(group.seed) != {0, 1, 2} or len(group) != 3:
        continue
    summary.append({
        "model": model,
        "protocol": protocol,
        "seeds": 3,
        "macro_f1_mean": group.macro_f1.mean(),
        "equal_group_macro_f1_mean": group.group_weighted.mean(),
        "matched_p1_macro_f1_mean": group.p1.mean(),
        "mean_difference_vs_p1": group.difference.mean(),
    })
# P0 assignments must match across architectures and seeds.
if len(model_roles) > 1:
    first = next(iter(model_roles.values()))
    for name, roles in model_roles.items():
        for old, new in zip(first, roles):
            assert all(np.array_equal(x, y) for x, y in zip(old, new)), (
                name, "P0 roles differ across models")
summary_columns = ["model", "protocol", "seeds", "macro_f1_mean",
                   "equal_group_macro_f1_mean", "matched_p1_macro_f1_mean",
                   "mean_difference_vs_p1"]
summary_frame = pd.DataFrame(summary, columns=summary_columns)
expected_contrasts = {
    ("ConvNeXtV2-T", "crossclass"),
    ("ConvNeXtV2-T", "group2"),
    ("ResNet-50", "random"),
    ("Swin-T", "random"),
}
actual_contrasts = set(zip(summary_frame.model, summary_frame.protocol))
checks = {
    "cross_class_hash_pairs": len(cross_label),
    "completed_runs_audited": len(detail),
    "three_seed_contrasts": len(summary_frame),
    "expected_jobs": len(expected),
    "completed_expected_jobs": len(done),
    "complete": (
        set(done) == expected and len(done) == len(expected)
        and set(done) | set(active) | set(queue) == expected
        and not active and not queue and not state["errors"]
        and actual_contrasts == expected_contrasts
        and all(len(detail[(detail.model == model) & (detail.protocol == protocol)]) == 3
                and set(detail[(detail.model == model) & (detail.protocol == protocol)].seed) == {0, 1, 2}
                for model, protocol in expected_contrasts)
    ),
}
# Write outputs only after every run and cross-run invariant has passed.
detail.to_csv(OUT / "audit_verified_scores.csv", index=False)
summary_frame.to_csv(OUT / "audit_three_seed_contrasts.csv", index=False)
(OUT / "audit_checks.json").write_text(json.dumps(checks, indent=2))
print(json.dumps(checks, indent=2))
print(detail.to_string(index=False))
print(pd.DataFrame(summary).to_string(index=False))

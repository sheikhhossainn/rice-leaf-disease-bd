"""Cross the time windows used for splitting and scoring.

Run from any directory with Python, NumPy, pandas and scikit-learn. The
random arm is fixed. The split window selects the archived grouped fits.
Both arms use weights from the scoring window's same-label components.
Gaps are random minus grouped macro-F1. D subtracts the equal-group gap
from the image gap. D_class_preserving uses the class-preserving gap.
Paired percentile intervals are conditional on the archived fits and folds.
The diagonal reproduces window_weighting.csv. The full grid is written to
crossed_windows.csv next to this file after all checks pass.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]
MODEL = "ConvNeXtV2-T"
WINDOWS = {2: (3799, 48), 10: (2198, 101), 60: (758, 736)}
SEEDS = range(3)
B, RNG_SEED = 2000, 20261211
RULES = ("image", "equal_group", "class_preserving")


def load_arm(protocol, base):
    """Verify row alignment, fold roles and pooled predictions for each seed."""
    root = OUT / ("kaggle-extension" if protocol == "group2" else "kaggle-review-runs")
    roles, predictions = {}, []
    for seed in SEEDS:
        folder = root / f"rld-review-{protocol}-s{seed}"
        config = json.loads((folder / "configuration.json").read_text())
        assert config["seed"] == seed and config["protocol"] == protocol
        assert config["folds"] == list(range(5)) and not config["smoke"]
        m = pd.read_csv(folder / "review_manifest.csv")
        pd.testing.assert_frame_equal(m[base.columns], base)
        if seed == 0:
            groups, folds = m.review_group.to_numpy(), m.fold_review.to_numpy()
            assert set(folds) == set(range(5))
            if protocol == "random":
                np.testing.assert_array_equal(folds, base.fold_P0)
            if protocol == "group10":
                np.testing.assert_array_equal(groups, base.group_id)
                np.testing.assert_array_equal(folds, base.fold_P1)
        np.testing.assert_array_equal(m.review_group, groups)
        np.testing.assert_array_equal(m.fold_review, folds)
        with np.load(folder / "pooled_predictions.npz") as data:
            np.testing.assert_array_equal(data["groups"], groups)
            np.testing.assert_array_equal(data["y"], base.label)
            prob = data["prob"]
        assert prob.shape == (len(base), 6) and np.isfinite(prob).all() and prob.min() >= 0
        np.testing.assert_allclose(prob.sum(1), 1, rtol=0, atol=1e-5)
        for fold in range(5):
            runs = folder / "runs"
            stem = f"{protocol}_s{seed}_f{fold}"
            info = json.loads((runs / f"{stem}_info.json").read_text())
            assert info["model"] == MODEL and info["fold"] == fold
            with np.load(runs / f"roles_f{fold}.npz") as r:
                tr, va, te = (r[key] for key in ("train", "validation", "test"))
            np.testing.assert_array_equal(np.sort(np.r_[tr, va, te]), np.arange(len(base)))
            np.testing.assert_array_equal(np.sort(te), np.flatnonzero(folds == fold))
            for k, idx in enumerate((tr, va, te)):
                np.testing.assert_array_equal(roles.setdefault((fold, k), idx), idx)
            if protocol != "random":
                a, b, c = (set(groups[idx]) for idx in (tr, va, te))
                assert a.isdisjoint(b) and (a | b).isdisjoint(c)
            with np.load(runs / f"{stem}.npz") as data:
                idx = data["te"]
                np.testing.assert_array_equal(np.sort(idx), np.sort(te))
                np.testing.assert_allclose(prob[idx], data["prob"], rtol=0, atol=1e-7)
        predictions.append(prob.argmax(1))
    return groups, np.array(predictions)


def score_window(split, seconds, groups, paired, y, units, draws):
    _, gid, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    assert (len(sizes), sizes.max()) == WINDOWS[seconds]
    assert pd.Series(y).groupby(gid).nunique().max() == 1
    assert pd.Series(units).groupby(gid).nunique().max() == 1
    n_class = np.bincount(y)
    g_class = np.bincount(y[np.unique(gid, return_index=True)[1]])
    equal = 1.0 / sizes[gid]
    fixed = equal * n_class[y] / g_class[y]
    np.testing.assert_allclose(np.bincount(gid, weights=equal), 1)
    np.testing.assert_allclose(np.bincount(y, weights=fixed), n_class)
    scores = np.empty((len(draws), len(SEEDS), 2, len(RULES)))
    for arm, predictions in enumerate(paired):
        for seed, pred in enumerate(predictions):
            for j, w in enumerate((np.ones(len(y)), equal, fixed)):
                counts = np.zeros((draws.shape[1], 36))
                np.add.at(counts, (units, 6 * y + pred), w)
                cm = (draws @ counts).reshape(-1, 6, 6)
                denom = cm.sum(1) + cm.sum(2)
                assert (denom > 0).all()
                f1 = (2 * np.diagonal(cm, axis1=1, axis2=2) / denom).mean(1)
                ref = f1_score(y, pred, average="macro", sample_weight=w)
                np.testing.assert_allclose(f1[0], ref, rtol=0, atol=1e-12)
                scores[:, seed, arm, j] = f1
    gaps = scores[:, :, 0] - scores[:, :, 1]
    # D is paired within every draw before taking its percentiles.
    contrasts = dict(zip(RULES, gaps.transpose(2, 0, 1)))
    contrasts["D"] = contrasts["image"] - contrasts["equal_group"]
    contrasts["D_class_preserving"] = contrasts["image"] - contrasts["class_preserving"]
    row = dict(model=MODEL, split_seconds=split, score_seconds=seconds,
               split_groups=WINDOWS[split][0], score_groups=len(sizes), seeds=len(SEEDS),
               units=draws.shape[1], draws=B, rng_seed=RNG_SEED)
    for name, values in contrasts.items():
        mean = values.mean(1)
        row[name] = mean[0]
        row[name + "_lo"], row[name + "_hi"] = np.quantile(mean[1:], [.025, .975])
        for seed in SEEDS:
            row[f"{name}_s{seed}"] = values[0, seed]
    return row


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so all checks are active")
    columns = ["stem", "cls", "label", "group_id", "fold_P0", "fold_P1"]
    path = OUT.parent / "kaggle/01_audit_folds/output/folds.csv"
    base = pd.read_csv(path)[columns]
    assert len(base) == 9769 and base.stem.is_unique and set(base.label) == set(range(6))
    _, random = load_arm("random", base)
    grouped = {s: load_arm(f"group{s}", base) for s in WINDOWS}
    units, names = pd.factorize(grouped[60][0], sort=True)
    n = len(names)
    assert n == 758
    # Row zero represents the observed collection. All other rows use shared draws.
    boot = np.random.default_rng(RNG_SEED).multinomial(n, np.full(n, 1/n), size=B)
    draws = np.vstack((np.ones(n), boot))
    grid = pd.DataFrame([
        score_window(split, score, groups, (random, pred), base.label.to_numpy(), units, draws)
        for split, (_, pred) in grouped.items()
        for score, (groups, _) in grouped.items()
    ])
    assert len(grid) == len(WINDOWS)**2 and not grid.duplicated(["split_seconds", "score_seconds"]).any()
    # Changing only the scoring components cannot affect the image gap or its interval.
    image = grid.filter(regex=r"^image")
    for _, rows in image.groupby(grid.split_seconds):
        np.testing.assert_allclose(rows, np.tile(rows.iloc[0], (len(rows), 1)), rtol=0, atol=1e-12)
    for name in (*RULES, "D", "D_class_preserving"):
        per_seed = grid[[f"{name}_s{i}" for i in SEEDS]]
        np.testing.assert_allclose(grid[name], per_seed.mean(axis=1), rtol=0, atol=1e-12)
    table = (grid.loc[grid.split_seconds == grid.score_seconds]
             .drop(columns=["split_seconds", "split_groups", *grid.filter(regex=r"^D_class_preserving")])
             .rename(columns={"score_seconds": "seconds", "score_groups": "groups"})
             .reset_index(drop=True))
    prior = pd.read_csv(HERE / "weighting_summary.csv")
    prior = prior[prior.model == MODEL].set_index("weighting")
    observed = table.set_index("seconds").loc[10]
    for name in (*RULES, "D"):
        rule, field = ("equal_group", "D") if name == "D" else (name, "gap")
        for suffix in ("", "_lo", "_hi"):
            np.testing.assert_allclose(observed[name + suffix], prior.loc[rule, field + suffix],
                                       rtol=0, atol=1e-12)
    diagonal = HERE / "window_weighting.csv"
    if diagonal.exists():
        pd.testing.assert_frame_equal(table, pd.read_csv(diagonal), rtol=0, atol=1e-12)
    else:
        table.to_csv(diagonal, index=False)
    grid.to_csv(HERE / "crossed_windows.csv", index=False)
    print(grid.to_string(index=False))


if __name__ == "__main__":
    main()

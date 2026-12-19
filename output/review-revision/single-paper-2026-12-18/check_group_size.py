"""Recompute the descriptive 10-second group-size analysis from saved predictions.

Run with Python, NumPy, pandas, and scikit-learn. Keep check_weighting.py
alongside this script and preserve the input paths in the replication archive.
P0 uses image-random folds and P1 keeps each group in one fold. A fitting
neighbour is a member of the same group in the fitting set for the image's P0
test fold. Scores are image accuracies, paired by image and training seed.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from check_weighting import EXT, HERE, MODELS, OLD, ROOT, SEEDS, archived_p1, review_run


def fitting_exposure(groups, roles):
    """Flag each P0 test image with another group member in the fitting set."""
    exposed = np.zeros(len(groups), dtype=bool)
    checked = np.zeros(len(groups), dtype=bool)
    for fold_role in roles:
        fold = fold_role["fold"]
        path = OLD / f"rld-review-random-s0/runs/roles_f{fold}.npz"
        with np.load(path) as fold_indices:
            train, test = fold_indices["train"], fold_indices["test"]
        assert not checked[test].any()
        exposed[test] = np.isin(groups[test], groups[train])
        checked[test] = True
        assert exposed[test].sum() == fold_role["exposed_fit_10s"]
    assert checked.all() and exposed.sum() == 8565
    return exposed


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so all checks are active")
    folds = pd.read_csv(ROOT / "kaggle/01_audit_folds/output/folds.csv")
    p1_baseline = pd.read_csv(ROOT / "kaggle/13_robustness/output/seed_runs.csv")
    p1_baseline = p1_baseline.set_index(["model", "seed"])
    prior = pd.read_csv(EXT / "paired_extensions.csv").set_index(["model", "protocol"])
    groups = folds.group_id.to_numpy()
    sizes = folds.groupby("group_id").group_id.transform("size")
    assert len(folds) == 9769 and folds.stem.is_unique and len(set(groups)) == 2198
    assert folds.groupby("group_id").label.nunique().max() == 1
    assert folds.groupby("group_id").fold_P1.nunique().max() == 1
    bins = pd.cut(sizes, [0, 1, 2, 5, 10, np.inf], labels=["1", "2", "3-5", "6-10", "11+"])
    strata = [(label, bins == label) for label in bins.cat.categories]
    np.testing.assert_array_equal(np.sum([mask for _, mask in strata], axis=0), 1)
    y = folds.label.to_numpy()
    roles, reference = [], {}
    archives = {}

    for model in MODELS:
        correct = []
        for seed in SEEDS:
            p0 = review_run(folds, model, "random", seed, roles, reference)
            p1 = archived_p1(folds, model, seed)
            p1_f1 = f1_score(y, p1, average="macro")
            p0_f1 = f1_score(y, p0, average="macro")
            baseline = p1_baseline.loc[(model, seed)]
            np.testing.assert_allclose(
                [p1_f1, (p1 == y).mean(), p0_f1 - p1_f1],
                [baseline.macro_f1, baseline.accuracy, prior.loc[(model, "random"), f"seed{seed}"]],
                atol=1e-12,
                rtol=0,
            )
            correct.append((p0 == y, p1 == y))
        archives[model] = np.asarray(correct)

    exposed = fitting_exposure(groups, roles)
    assert not exposed[sizes == 1].any()
    rows = []
    for model, correct in archives.items():
        by_bin = []
        for label, mask in [*strata, ("All", np.ones(len(folds), dtype=bool))]:
            images = mask.sum()
            with_neighbour = exposed[mask].sum()
            counts = correct[:, :, mask].sum(axis=2)
            accuracies = counts / images
            p0, p1 = accuracies.mean(axis=0)
            gap = (accuracies[:, 0] - accuracies[:, 1]).mean()
            np.testing.assert_allclose(gap, p0 - p1, atol=1e-12, rtol=0)
            by_bin.append(counts)
            rows.append({
                "model": model,
                "group_size": label,
                "groups": len(set(groups[mask])),
                "images": images,
                "p0_with_fit_neighbour": with_neighbour,
                "p0_fit_neighbour_fraction": with_neighbour / images,
                "seeds": len(SEEDS),
                "p0_accuracy": p0,
                "p1_accuracy": p1,
                "p0_minus_p1_accuracy": gap,
            })
        np.testing.assert_array_equal(np.sum(by_bin[:-1], axis=0), by_bin[-1])
        for field in ("groups", "images", "p0_with_fit_neighbour"):
            assert sum(row[field] for row in rows[-len(by_bin):-1]) == rows[-1][field]

    table = pd.DataFrame(rows)
    table.to_csv(HERE / "group_size_accuracy.csv", index=False)
    print(table.to_string(index=False))
    print("All checks passed.")


if __name__ == "__main__":
    main()

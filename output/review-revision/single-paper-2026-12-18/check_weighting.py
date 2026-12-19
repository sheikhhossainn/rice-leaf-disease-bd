"""Rescore saved five-fold predictions, without refitting or reassigning images.

Run with Python, numpy, pandas and scikit-learn from any working directory.
All CSVs are written beside this script after checks pass. D = image gap
minus the indicated gap. Bootstrap and leave-one-component-out calculations
use fixed observation weights. Intervals are conditional percentile summaries,
not estimates of variation from retraining or repartitioning.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / "output/kaggle-review-runs"
EXT = ROOT / "output/kaggle-extension"
MODELS = {"ConvNeXtV2-T": "", "Swin-T": "swin-", "ResNet-50": "resnet-"}
RULES = ("image", "equal_group", "class_preserving")
SEEDS = range(3)
B = 2000
RNG_SEED = 20261211


def manifest(folder, df):
    m = pd.read_csv(folder / "review_manifest.csv")
    cols = ["stem", "cls", "label", "group_id", "fold_P0", "fold_P1"]
    pd.testing.assert_frame_equal(df[cols], m[cols])
    return m


def validate(prob, n):
    assert prob.shape == (n, 6) and np.isfinite(prob).all() and prob.min() >= 0
    np.testing.assert_allclose(prob.sum(1), 1, rtol=0, atol=1e-5)


def archived_p1(df, model, seed):
    """Build grouped OOF array from explicit test indices, including recovered seeds."""
    pred = np.full(len(df), -1, dtype=int)
    for fold in range(5):
        path = (ROOT / f"kaggle/11_models/output/runs/{model}_f{fold}.npz" if seed == 0
                else HERE.parent / f"recovered-p1/runs/{model}_s{seed}_f{fold}.npz")
        with np.load(path) as z:
            ix, prob = z["te"], z["prob"]
        np.testing.assert_array_equal(np.sort(ix), np.flatnonzero(df.fold_P1 == fold))
        validate(prob, len(ix))
        assert (pred[ix] == -1).all()
        pred[ix] = prob.argmax(1)
    assert pred.min() >= 0
    return pred


def review_run(df, model, protocol, seed, roles, reference):
    prefix = MODELS[model]
    folder = (EXT if prefix else OLD) / f"rld-review-{prefix}{protocol.replace('_', '-')}-s{seed}"
    cfg = json.loads((folder / "configuration.json").read_text())
    assert cfg["seed"] == seed and cfg["protocol"] == protocol
    assert cfg["folds"] == list(range(5)) and not cfg["smoke"]
    m = manifest(folder, df)
    if protocol != "group60":
        np.testing.assert_array_equal(m.review_group, df.group_id)
        expected = df.fold_P0 if protocol.startswith("random") else df.fold_P1
        np.testing.assert_array_equal(m.fold_review, expected)
    with np.load(folder / "pooled_predictions.npz") as z:
        np.testing.assert_array_equal(z["y"], df.label)
        np.testing.assert_array_equal(z["groups"], m.review_group)
        prob = z["prob"]
    validate(prob, len(df))
    groups = df.group_id.to_numpy()
    for f in range(5):
        stem = folder / "runs" / f"{protocol}_s{seed}_f{f}"
        info = json.loads(stem.with_name(stem.name + "_info.json").read_text())
        assert info["model"] == model and info["fold"] == f
        with np.load(folder / f"runs/roles_f{f}.npz") as z:
            tr, va, te = (z[key] for key in ("train", "validation", "test"))
        np.testing.assert_array_equal(np.sort(np.r_[tr, va, te]), np.arange(len(df)))
        np.testing.assert_array_equal(np.sort(te), np.flatnonzero(m.fold_review == f))
        with np.load(stem.with_suffix(".npz")) as z:
            ix = z["te"]
            np.testing.assert_array_equal(np.sort(ix), np.sort(te))
            np.testing.assert_allclose(prob[ix], z["prob"], atol=1e-7, rtol=0)
        ids = [set(m.review_group.iloc[a]) for a in (tr, va, te)]
        if protocol != "random":
            assert ids[0].isdisjoint(ids[1])
        if protocol.startswith("group"):
            assert (ids[0] | ids[1]).isdisjoint(ids[2])
        for k, ix in enumerate((tr, va, te)):
            key = protocol, f, k
            np.testing.assert_array_equal(reference.setdefault(key, ix), ix)
        if not prefix and seed == 0:
            fit = np.isin(groups[te], groups[tr])
            val = np.isin(groups[te], groups[va])
            roles.append(dict(protocol=protocol, fold=f, fit_images=len(tr),
                              fit_groups_10s=len(set(groups[tr])), validation_images=len(va),
                              test_images=len(te), exposed_fit_10s=fit.sum(),
                              exposed_validation_only_10s=(val & ~fit).sum(),
                              unexposed_10s=(~val & ~fit).sum()))
    return prob.argmax(1)


def covariance_check(y, pred, gid, size, fixed):
    # Per true class c, the change in row-normalised confusion probabilities
    # is Cov_g(n_g,q_gj)/mean_g(n_g), using divisor G_c, not G_c-1.
    counts = np.zeros((len(size), 6))
    np.add.at(counts, (gid, pred), 1)
    group_class = np.empty(len(size), dtype=int)
    group_class[gid] = y
    residual = 0.
    for c in range(6):
        mask = group_class == c
        n = size[mask, None]
        q = counts[mask] / n
        rhs = ((n - n.mean()) * (q - q.mean(0))).mean(0) / n.mean()
        ix = y == c
        lhs = np.bincount(pred[ix], weights=1 - fixed[ix], minlength=6) / ix.sum()
        np.testing.assert_allclose(lhs, rhs, rtol=0, atol=1e-12)
        residual = max(residual, np.abs(lhs - rhs).max())
    return residual


def macro(cm):
    den = cm.sum(-1) + cm.sum(-2)
    assert (den > 0).all()
    return (2 * cm.diagonal(axis1=-2, axis2=-1) / den).mean(-1)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so all checks are active")
    df = pd.read_csv(ROOT / "kaggle/01_audit_folds/output/folds.csv")
    baseline = pd.read_csv(ROOT / "kaggle/13_robustness/output/seed_runs.csv").set_index(["model", "seed"])
    prior = pd.read_csv(EXT / "paired_extensions.csv").set_index(["model", "protocol"])
    assert len(df) == 9769 and df.stem.is_unique and set(df.label) == set(range(6))
    assert df.groupby("group_id").label.nunique().max() == 1
    assert df.groupby("group_id").fold_P1.nunique().max() == 1
    m = manifest(OLD / "rld-review-group60-s0", df)
    assert m.groupby("group_id").review_group.nunique().max() == 1
    gid, names = pd.factorize(df.group_id, sort=True)
    unit, units = pd.factorize(m.review_group, sort=True)
    n = len(units)
    assert len(names) == 2198 and n == 758
    y, size = df.label.to_numpy(), np.bincount(gid)
    equal = 1 / size[gid]
    nc = np.bincount(y)
    gc = np.bincount(df.drop_duplicates("group_id").label)
    fixed = equal * nc[y] / gc[y]
    np.testing.assert_allclose(np.bincount(gid, weights=equal), 1)
    np.testing.assert_allclose(np.bincount(y, weights=fixed), nc)
    np.testing.assert_allclose(np.bincount(gid, weights=fixed)[gid], nc[y] / gc[y])
    # Row 0 is the original sample. All seeds, models, designs and scoring
    # rules use identical draws. The last n rows omit one full 60 s unit.
    draws = np.random.default_rng(RNG_SEED).multinomial(n, np.full(n, 1/n), size=B)
    draws = np.vstack((np.ones(n), draws, 1 - np.eye(n)))
    summary, by_seed, roles, reference, checks = [], [], [], {}, []
    for model in MODELS:
        # Axes: resampling unit, seed, protocol, weighting, true class, prediction.
        counts = np.zeros((n, 3, 2, 3, 6, 6))
        for s in SEEDS:
            p0 = review_run(df, model, "random", s, roles, reference)
            p1 = archived_p1(df, model, s)
            if model == "ConvNeXtV2-T":
                np.testing.assert_array_equal(p1, review_run(df, model, "group10", s, roles, reference))
                for control in ("random_groupval", "group60"):
                    review_run(df, model, control, s, roles, reference)
            np.testing.assert_allclose(f1_score(y, p1, average="macro"),
                                       baseline.loc[(model, s), "macro_f1"], atol=1e-12, rtol=0)
            for p, pred in enumerate((p0, p1)):
                error = covariance_check(y, pred, gid, size, fixed)
                checks.append(dict(model=model, seed=s, protocol=f"P{p}", max_covariance_error=error))
                for j, w in enumerate((np.ones(len(df)), equal, fixed)):
                    np.add.at(counts[:, s, p, j], (unit, y, pred), w)
                    np.testing.assert_allclose(macro(counts[:, s, p, j].sum(0)),
                                               f1_score(y, pred, average="macro", sample_weight=w),
                                               atol=1e-12, rtol=0)
        scores = macro((draws @ counts.reshape(n, -1)).reshape(-1, 3, 2, 3, 6, 6))
        gaps = scores[:, :, 0] - scores[:, :, 1]
        metrics = dict(P0=scores[:, :, 0], P1=scores[:, :, 1], gap=gaps,
                       D=gaps[:, :, :1] - gaps, gap_minus_equal=gaps - gaps[:, :, 1:2])
        for j, rule in enumerate(RULES):
            row = dict(model=model, weighting=rule, seeds=3, units=n, draws=B, rng_seed=RNG_SEED)
            for name, values in metrics.items():
                result = values[:, :, j].mean(1)
                row[name] = result[0]
                row[name+"_lo"], row[name+"_hi"] = np.quantile(result[1:B+1], [.025, .975])
                row[name+"_omit_min"] = result[B+1:].min()
                row[name+"_omit_max"] = result[B+1:].max()
            if j == 0:
                target = prior.loc[(model, "random")]
                np.testing.assert_allclose([row["P0"], row["P1"], row["gap"], row["gap_lo"], row["gap_hi"]],
                                           target[["alternative_mean", "p1_mean", "alternative_minus_P1_mean",
                                                   "ci_lo", "ci_hi"]].to_numpy(float), atol=1e-12, rtol=0)
                np.testing.assert_allclose(gaps[0, :, j], target[["seed0", "seed1", "seed2"]].to_numpy(float),
                                           atol=1e-12, rtol=0)
            summary.append(row)
            for s in SEEDS:
                by_seed.append(dict(model=model, weighting=rule, seed=s,
                                    **{k: v[0, s, j] for k, v in metrics.items()}))
    table = pd.DataFrame(summary)
    role_df = pd.DataFrame(roles).sort_values(["protocol", "fold"])
    ranges = role_df.groupby("protocol")[["fit_images", "fit_groups_10s", "validation_images",
                                           "test_images"]].agg(["min", "max"])
    ranges.columns = ["_".join(c) for c in ranges.columns]
    for col in ["exposed_fit_10s", "exposed_validation_only_10s", "unexposed_10s"]:
        ranges[col] = role_df.groupby("protocol")[col].sum()
    for name, data in {"summary": table, "seeds": pd.DataFrame(by_seed),
                       "roles": role_df, "role_ranges": ranges.reset_index(),
                       "identities": pd.DataFrame(checks)}.items():
        data.to_csv(HERE / f"weighting_{name}.csv", index=False)
    print(table[["model", "weighting", "P0", "P1", "gap", "gap_lo", "gap_hi", "D", "D_lo", "D_hi"]].to_string(index=False))
    print(ranges.to_string())
    print("All checks passed.")


if __name__ == "__main__":
    main()

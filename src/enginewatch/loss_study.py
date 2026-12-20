"""Audit paired CNN loss exports on CPU, separately from the original FD001 benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np

from .compare import summarize, validate_rows
from .data import SHA256, histories, read_fd001
from .evaluation import penalties
from .model import MIN_CYCLE, SEED, conformal_radius, split_engines

SEEDS = (17, 29, 61)
RESAMPLES = 10_000
RUNTIME = ("gpu", "torch_version", "cuda_version", "numpy_version")


def read_csv(path):
    rows = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
    for key in rows.dtype.names:
        if not np.isfinite(rows[key]).all() or np.any(rows[key] < 0):
            raise ValueError(f"{path.name}: invalid {key}")
    return rows


def require_equal(actual, expected, label):
    if not np.array_equal(actual, expected):
        raise ValueError(f"inconsistent {label}")


def check_calibration(cal, cuts, train):
    require_equal(cal["engine_id"], list(cuts), "calibration IDs")
    require_equal(cal["cycle"], list(cuts.values()), "calibration cuts")
    targets = [len(train[i]) - cut for i, cut in cuts.items()]
    require_equal(cal["actual_rul"], targets, "calibration targets")
    # These columns were exported as full-precision Python floats.
    residuals = np.abs(cal["predicted_rul"] - targets)
    require_equal(cal["absolute_error"], residuals, "calibration errors")
    return conformal_radius(residuals)


def check_seeds(rows, predictions):
    require_equal(rows.dtype.names, ["engine_id", *[f"seed_{s}" for s in SEEDS]], "seed columns")
    require_equal(rows["engine_id"], np.arange(1, 101), "seed engine IDs")
    # NumPy scalar CSV strings encode the original float32 values. Recreate the
    # GPU script's unweighted float32 mean before computing errors in float64.
    values = np.stack([rows[f"seed_{s}"] for s in SEEDS]).astype(np.float32)
    mean = values.mean(axis=0)
    require_equal(mean, predictions["predicted_rul"].astype(np.float32), "seed ensemble")
    return values, mean


def point_metrics(error):
    return {
        **summarize(np.arange(1, len(error) + 1), error),
        "late_count": int((error > 0).sum()),
        "mean_error": float(error.mean()),
    }


def audit_arm(folder, weight, protocol, train, cuts, cycles, truth):
    meta = json.loads((folder / "cnn_metrics.json").read_text())
    for key, value in {**protocol, "late_weight": weight}.items():
        if meta[key] != value:
            raise ValueError(f"{folder.name}: inconsistent {key}")
    runtime = {k: meta[k] for k in RUNTIME}
    if not all(runtime.values()):
        raise ValueError("missing GPU runtime metadata")
    radius = check_calibration(read_csv(folder / "cnn_calibration.csv"), cuts, train)
    rows = read_csv(folder / "cnn_predictions.csv")
    validate_rows(rows, cycles, truth)
    seeds, mean = check_seeds(read_csv(folder / "seed_predictions.csv"), rows)
    lower, upper = np.maximum(0, mean - radius), mean + radius
    require_equal(rows["lower_90"].astype(np.float32), lower, "lower endpoints")
    require_equal(rows["upper_90"].astype(np.float32), upper, "upper endpoints")
    error = mean - truth
    covered = np.abs(error) <= radius
    require_equal(covered, (lower <= truth) & (truth <= upper), "interval membership")
    seed_scores = {str(s): point_metrics(y - truth) for s, y in zip(SEEDS, seeds, strict=True)}
    report = {
        **point_metrics(error),
        "late_weight": weight,
        "radius": radius,
        "coverage": float(covered.mean()),
        "mean_width": float((upper.astype(float) - lower).mean()),
        "seeds": seed_scores,
    }
    for k in ("mae", "rmse", "coverage", "radius"):
        if not np.isclose(report[k], meta[k], rtol=1e-12, atol=1e-12):
            raise ValueError(f"{folder.name}: inconsistent {k}")
    expected_mae = [seed_scores[str(s)]["mae"] for s in SEEDS]
    if len(meta["seed_mae"]) != len(SEEDS) or not np.allclose(meta["seed_mae"], expected_mae, rtol=1e-12, atol=1e-12):
        raise ValueError(f"{folder.name}: inconsistent seed MAEs")
    contributions = {
        "mae": np.abs(error), "late_count": (error > 0).astype(int),
        "nasa_score": penalties(error), "coverage": covered.astype(int),
    }
    return report, contributions, runtime


def paired_changes(reference, asymmetric):
    """Resample complete engine pairs, using the same indices for all statistics."""
    n = len(reference["mae"])
    indices = np.random.default_rng(SEED).integers(n, size=(RESAMPLES, n))
    paired = {}
    for key, baseline in reference.items():
        delta = asymmetric[key] - baseline
        aggregate = np.sum if key in ("late_count", "nasa_score") else np.mean
        samples = aggregate(delta[indices], axis=1)
        paired[key] = {
            "difference": float(aggregate(delta)),
            "bootstrap_95": np.quantile(samples, [.025, .975]).tolist(),
        }
    return paired


def audit(data: Path, results: Path):
    train = histories(read_fd001(data, "train"))
    test = histories(read_fd001(data, "test"))
    truth = read_fd001(data, "RUL")
    cycles = [len(test[i]) for i in range(1, 101)]
    fit_ids, cuts = split_engines(train)
    protocol = {
        "fit_ids": fit_ids, "seeds": list(SEEDS), "epochs": 32,
        "n_train_engines": len(fit_ids), "n_calibration": len(cuts), "n_test": len(cycles),
        "train_windows": sum(len(train[i]) - MIN_CYCLE + 1 for i in fit_ids),
        "hashes": {name.split("_")[0]: digest for name, digest in SHA256.items()},
    }
    reference, base, runtime = audit_arm(results / "reference", 1., protocol, train, cuts, cycles, truth)
    asymmetric, changed, other_runtime = audit_arm(results / "asymmetric", 2., protocol, train, cuts, cycles, truth)
    if runtime != other_runtime:
        raise ValueError("GPU runtimes differ between arms")
    consistency = {}
    for key in ("mae", "late_count", "nasa_score"):
        delta = np.array([asymmetric["seeds"][str(s)][key] - reference["seeds"][str(s)][key] for s in SEEDS])
        consistency[key] = {"lower": int((delta < 0).sum()), "higher": int((delta > 0).sum()),
                            "tied": int((delta == 0).sum())}
    return {
        "protocol": {**protocol, **runtime, "calibration_cuts": {str(i): c for i, c in cuts.items()},
                     "split_seed": SEED, "window": MIN_CYCLE},
        "reference": reference, "asymmetric": asymmetric,
        "paired": paired_changes(base, changed),
        "bootstrap": {"resamples": RESAMPLES, "seed": SEED, "unit": "test engine",
                      "direction": "asymmetric minus reference"},
        "seed_consistency": consistency,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results/loss_study"))
    args = parser.parse_args()
    report = audit(args.data, args.results)
    path = args.results / "analysis.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified both arms and wrote {path}")
    print(json.dumps(report["paired"], indent=2))


if __name__ == "__main__":
    main()

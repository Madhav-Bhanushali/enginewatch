"""Score one prediction for each test engine, with paired engine-level resampling."""

import numpy as np

from .model import COVERAGE, SEED


def penalties(error):
    # Positive error predicts failure too late and incurs the steeper penalty.
    return np.expm1(np.where(error > 0, error / 10, -error / 13))


def scores(error):
    return dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error**2))),
                nasa_score=float(penalties(error).sum()))


def paired_mae_difference(error_a, error_b):
    """A minus B, resampling whole matched engines and keeping both models fixed."""
    delta = np.abs(error_a) - np.abs(error_b)
    boot = np.random.default_rng(SEED).choice(delta, (10_000, len(delta))).mean(axis=1)
    return {"cycles": float(delta.mean()), "paired_bootstrap_95": np.quantile(boot, [.025, .975]).tolist()}


def evaluate(predictions, truth, radius, fit_ids, n_calibration):
    ids = [p["engine_id"] for p in predictions]
    if ids != list(range(1, 101)) or truth.shape != (100,) or not np.isfinite(truth).all() or (truth < 0).any():
        raise ValueError("FD001 requires exactly one observation per engine, in order, and 100 valid labels")
    rows = [dict(engine_id=p["engine_id"], cycle=p["cycle"], actual_rul=int(y), **{
        k: v for k, v in p.items() if k not in ("engine_id", "cycle")
    }) for p, y in zip(predictions, truth, strict=True)]

    def values(key):
        return np.array([p[key] for p in predictions])

    sensor_error = values("predicted_rul") - truth
    baseline_error = values("age_baseline_rul") - truth
    lower, upper = values("lower_90"), values("upper_90")
    metrics = {
        "sensor": scores(sensor_error),
        "age_baseline": scores(baseline_error),
        "mae_gain": paired_mae_difference(baseline_error, sensor_error),
        "interval": {"target_coverage": COVERAGE, "coverage": float(((lower <= truth) & (truth <= upper)).mean()),
                     "mean_width": float((upper - lower).mean()), "radius": radius},
        "split": {"n_train": len(fit_ids), "n_calibration": n_calibration,
                  "n_test": len(truth), "seed": SEED, "fit_ids": fit_ids},
    }
    return rows, metrics

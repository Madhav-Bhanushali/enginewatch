"""Reconcile saved CPU and GPU results with the NASA files before pairing engines."""

import json
from pathlib import Path

import numpy as np

from .data import SHA256, histories, read_fd001
from .evaluation import paired_mae_difference, penalties, scores
from .model import SEED, split_engines


def validate_rows(rows, cycles, truth):
    if len(rows) != 100:
        raise ValueError("expected a single forecast per test engine")
    for key, expected in [("engine_id", np.arange(1, 101)), ("cycle", cycles), ("actual_rul", truth)]:
        if not np.array_equal(rows[key], expected):
            raise ValueError(f"{key} disagrees with the NASA test set")
    for key in rows.dtype.names:
        if not np.isfinite(rows[key]).all() or (rows[key] < 0).any():
            raise ValueError(f"invalid values in {key}")
    if np.any(rows["lower_90"] > rows["predicted_rul"]) or np.any(rows["upper_90"] < rows["predicted_rul"]):
        raise ValueError("prediction outside its own interval")


def summarize(ids, error):
    penalty = penalties(error)
    worst = int(np.argmax(penalty))
    total = penalty.sum()
    return {
        **scores(error),
        "worst_engine_id": int(ids[worst]),
        "worst_penalty": float(penalty[worst]),
        "worst_penalty_share": float(penalty[worst] / total) if total else 0.,
    }


def compare(data: Path, results: Path):
    cnn_meta = json.loads((results / "cnn_metrics.json").read_text())
    tree_meta = json.loads((results / "metrics.json").read_text())
    expected = {name.split("_")[0]: digest for name, digest in SHA256.items()}
    if cnn_meta["hashes"] != expected:
        raise ValueError("GPU file hashes disagree with FD001 digests")
    # read_fd001 verifies each local file against the same digest before parsing.
    train = histories(read_fd001(data, "train"))
    test = histories(read_fd001(data, "test"))
    truth = read_fd001(data, "RUL")
    fit_ids, cuts = split_engines(train)
    if tree_meta["split"]["fit_ids"] != fit_ids or tree_meta["split"]["seed"] != SEED:
        raise ValueError("CPU fitting split disagrees with the recorded protocol")
    if (cnn_meta["n_train_engines"], cnn_meta["n_calibration"], cnn_meta["n_test"]) != (len(fit_ids), len(cuts), len(test)):
        raise ValueError("GPU split counts disagree with the protocol")
    if cnn_meta["train_windows"] != sum(len(train[i]) - 29 for i in fit_ids):
        raise ValueError("GPU training window count does not match the 30-cycle protocol")

    def read(name):
        return np.genfromtxt(results / name, delimiter=",", names=True, ndmin=1)

    trees, cnn = read("predictions.csv"), read("cnn_predictions.csv")
    cycles = [len(test[i]) for i in range(1, 101)]
    for rows in (trees, cnn):
        validate_rows(rows, cycles, truth)

    # The GPU exporter writes NumPy float32 scalars as their round-trip decimal strings.
    # Recover the exact values before evaluating the exponential penalty in float64.
    errors = {
        "cnn": cnn["predicted_rul"].astype(np.float32).astype(np.float64) - truth,
        "trees": trees["predicted_rul"] - truth,
        "age_baseline": trees["age_baseline_rul"] - truth,
    }
    for method, meta in (("cnn", cnn_meta), ("trees", tree_meta["sensor"]),
                         ("age_baseline", tree_meta["age_baseline"])):
        computed = scores(errors[method])
        if any(not np.isclose(computed[k], meta[k], rtol=1e-8) for k in ("mae", "rmse")):
            raise ValueError(f"{method} predictions disagree with recorded metrics")

    def subset(mask):
        ids = trees["engine_id"][mask]
        return {"n": len(ids), **{model: summarize(ids, err[mask]) for model, err in errors.items()}}

    return {
        "cnn_minus_trees_mae": paired_mae_difference(errors["cnn"], errors["trees"]),
        "bootstrap": {"resamples": 10_000, "seed": SEED, "unit": "test engine"},
        "full_test": subset(np.ones(len(truth), dtype=bool)),
        "near_failure": {"max_actual_rul": 30, **subset(truth <= 30)},
        "verified_sha256": expected,
    }

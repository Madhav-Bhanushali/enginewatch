"""Independent invariants and corruption checks for the paired loss experiment."""

import json
from pathlib import Path

import numpy as np
import pytest

from enginewatch.loss_study import (
    SEEDS, audit, check_calibration, check_seeds, paired_changes, read_csv,
)

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results" / "loss_study"
DATA = ROOT / "data"


def test_paired_bootstrap_keeps_pairs_and_metric_units():
    # A constant within-pair difference yields a degenerate interval even with variable engines.
    ref = {"mae": np.array([1., 9., 33.]), "late_count": np.ones(3),
           "coverage": np.zeros(3), "nasa_score": np.array([10., 1., 50.])}
    alt = {"mae": ref["mae"] + 2, "late_count": np.zeros(3),
           "coverage": np.ones(3), "nasa_score": ref["nasa_score"] - 1}
    report = paired_changes(ref, alt)
    for metric, change in [("mae", 2), ("late_count", -3), ("coverage", 1), ("nasa_score", -3)]:
        assert report[metric] == {"difference": change, "bootstrap_95": [change, change]}


@pytest.mark.parametrize("tag", ["reference", "asymmetric"])
def test_seed_predictions_recreate_ensemble_and_reject_modified_forecast(tag):
    forecasts = read_csv(STUDY / tag / "cnn_predictions.csv")
    seeds = read_csv(STUDY / tag / "seed_predictions.csv")
    values, _ = check_seeds(seeds, forecasts)
    assert values.shape == (len(SEEDS), 100)
    seeds["seed_17"][0] += 1
    with pytest.raises(ValueError, match="ensemble"):
        check_seeds(seeds, forecasts)


@pytest.mark.parametrize("key", ["engine_id", "cycle", "actual_rul", "absolute_error"])
def test_calibration_rejects_changed_cut_target_or_error(key):
    cal = read_csv(STUDY / "reference" / "cnn_calibration.csv")
    cuts = {int(r["engine_id"]): int(r["cycle"]) for r in cal}
    train = {int(r["engine_id"]): range(int(r["actual_rul"] + r["cycle"])) for r in cal}
    expected = np.sort(np.abs(cal["predicted_rul"] - cal["actual_rul"]))[23]
    assert check_calibration(cal, cuts, train) == expected
    cal[key][3] += 1
    with pytest.raises(ValueError, match="calibration"):
        check_calibration(cal, cuts, train)


def test_saved_comparison_direction_and_seed_counts():
    saved = json.loads((STUDY / "analysis.json").read_text())
    for metric, estimate in saved["paired"].items():
        assert estimate["difference"] == pytest.approx(saved["asymmetric"][metric] - saved["reference"][metric])
    for metric, counts in saved["seed_consistency"].items():
        changes = [saved["asymmetric"]["seeds"][str(s)][metric] - saved["reference"]["seeds"][str(s)][metric]
                   for s in SEEDS]
        assert counts == {"lower": sum(x < 0 for x in changes), "higher": sum(x > 0 for x in changes),
                          "tied": sum(x == 0 for x in changes)}


@pytest.mark.skipif(not (DATA / "train_FD001.txt").exists(), reason="run enginewatch fetch first")
def test_repeat_audit_against_nasa_sources():
    report = audit(DATA, STUDY)
    saved = json.loads((STUDY / "analysis.json").read_text())
    assert report["protocol"] == saved["protocol"]
    assert len(report["protocol"]["calibration_cuts"]) == 25
    for tag in ("reference", "asymmetric"):
        for metric in ("mae", "rmse", "nasa_score", "coverage", "radius", "mean_width", "late_count"):
            assert report[tag][metric] == pytest.approx(saved[tag][metric])
    for metric in report["paired"]:
        np.testing.assert_allclose(report["paired"][metric]["bootstrap_95"],
                                   saved["paired"][metric]["bootstrap_95"])

"""Run without network access. The final test uses verified local data if fetched."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from enginewatch.cli import main
from enginewatch.data import fetch, histories, read_fd001
from enginewatch.evaluation import evaluate, scores
from enginewatch.model import age_baseline, conformal_radius, features, fit, split_engines

ROOT = Path(__file__).resolve().parents[1]


def trajectory(engine_id, n):
    rows = np.zeros((n, 26))
    rows[:, 0] = engine_id
    rows[:, 1] = np.arange(1, n + 1)
    rows[:, 6] = np.arange(1, n + 1)  # sensor 2
    return rows


def test_no_future_or_other_engine_features():
    first = trajectory(1, 60)
    second = trajectory(2, 10)
    second[:, 6] = 777
    fleet = histories(np.vstack((first, second)))
    original = features(fleet[1])
    np.testing.assert_array_equal(original[:37], features(first[:37]))
    fleet[1][37:, 5:] = 1e6
    np.testing.assert_array_equal(original[:37], features(fleet[1])[:37])
    assert original[36, [0, 1, 15, 29]].tolist() == [37, 35, 22.5, 12.5]
    assert features(fleet[2])[0, 1] == 777


def test_holdout_engines_are_disjoint_and_prefixes_are_deterministic():
    train = {i: trajectory(i, 40 + i) for i in range(1, 101)}
    ids, cuts = split_engines(train)
    assert len(ids) == 75 and len(cuts) == 25
    assert set(ids).isdisjoint(cuts) and set(ids).union(cuts) == set(train)
    assert all(30 <= cut < len(train[i]) for i, cut in cuts.items())
    assert (ids, cuts) == split_engines(dict(reversed(train.items())))


def test_hidden_calibration_suffix_cannot_change_model_or_intervals():
    train = {i: trajectory(i, 39 + i % 8) for i in range(1, 101)}
    _, cuts = split_engines(train)
    model, cal, _ = fit(train)
    for i, cut in cuts.items():
        train[i][cut:, 5:] += 100_000
    alternative, alt_cal, _ = fit(train)
    assert cal == alt_cal
    test = {7: trajectory(7, 35)}
    assert model.predict(test) == alternative.predict(test)


def test_finite_sample_calibration_order_statistic():
    assert conformal_radius(-np.arange(1, 26)) == 24
    with pytest.raises(ValueError, match="more calibration"):
        conformal_radius([1, 2, 3])


def test_baseline_conditions_on_reaching_age():
    got = age_baseline(np.array([3, 5, 7]), [1, 4, 5, 8])
    np.testing.assert_allclose(got, [4, 2, 1, 0])


def test_asymmetric_penalty_sign_and_magnitude():
    assert scores(np.array([-13, 0, 10]))["nasa_score"] == pytest.approx(2 * np.expm1(1))
    assert scores(np.array([10]))["nasa_score"] > scores(np.array([-10]))["nasa_score"]


def test_invalid_input_is_rejected(tmp_path):
    rows = trajectory(1, 5)
    with pytest.raises(ValueError, match="contiguous"):
        histories(rows[[0, 1, 3]])
    with pytest.raises(ValueError, match="26 columns"):
        histories(rows[:, :-1])
    broken = tmp_path / "broken.zip"
    broken.write_bytes(b"wrong content")
    with pytest.raises(ValueError, match="SHA-256"):
        fetch(tmp_path, broken)
    with pytest.raises(ValueError, match="one observation"):
        evaluate([{"engine_id": 1}] * 100, np.ones(100), 0., [], 25)


def test_published_metrics_recompute_from_predictions():
    with (ROOT / "results" / "predictions.csv").open() as stream:
        records = list(csv.DictReader(stream))
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    assert [int(r["engine_id"]) for r in records] == list(range(1, 101))
    assert all(0 <= float(r["lower_90"]) <= float(r["predicted_rul"]) <= float(r["upper_90"])
               for r in records)
    for method, field in [("sensor", "predicted_rul"), ("age_baseline", "age_baseline_rul")]:
        errors = np.array([float(r[field]) - float(r["actual_rul"]) for r in records])
        assert scores(errors) == pytest.approx(metrics[method])
    inside = [float(r["lower_90"]) <= float(r["actual_rul"]) <= float(r["upper_90"]) for r in records]
    assert np.mean(inside) == metrics["interval"]["coverage"]


@pytest.mark.skipif(not (ROOT / "data" / "train_FD001.txt").exists(), reason="run enginewatch fetch first")
def test_reproduce_from_nasa_archive(monkeypatch, tmp_path):
    data = ROOT / "data"
    monkeypatch.setattr(sys, "argv", ["enginewatch", "--data", str(data), "run", "--output", str(tmp_path)])
    main()
    for name in ["predictions.csv", "calibration.csv"]:
        actual = np.loadtxt(tmp_path / name, delimiter=",", skiprows=1)
        reference = np.loadtxt(ROOT / "results" / name, delimiter=",", skiprows=1)
        np.testing.assert_allclose(actual, reference, rtol=1e-8, atol=1e-8)
    test = histories(read_fd001(data, "test"))
    exported = np.loadtxt(tmp_path / "predictions.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(exported[:, 1], [len(test[i]) for i in sorted(test)])
    np.testing.assert_array_equal(exported[:, 2], read_fd001(data, "RUL"))

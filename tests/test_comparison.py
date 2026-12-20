"""Checks for input identity and paired, whole-engine comparisons."""

import json
from pathlib import Path

import numpy as np
import pytest

from enginewatch.compare import compare, summarize, validate_rows
from enginewatch.data import SHA256, read_fd001
from enginewatch.evaluation import paired_mae_difference

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data"
NEEDS_DATA = pytest.mark.skipif(not (DATA / "train_FD001.txt").exists(), reason="run enginewatch fetch first")


def load_rows(name):
    return np.genfromtxt(RESULTS / name, names=True, delimiter=",")


def test_saved_forecasts_are_paired_and_hashes_match():
    trees, cnn = load_rows("predictions.csv"), load_rows("cnn_predictions.csv")
    for rows in (trees, cnn):
        validate_rows(rows, trees["cycle"], trees["actual_rul"])
    metadata = json.loads((RESULTS / "cnn_metrics.json").read_text())
    comparison = json.loads((RESULTS / "comparison.json").read_text())
    expected = {k.split("_")[0]: v for k, v in SHA256.items()}
    assert metadata["hashes"] == comparison["verified_sha256"] == expected
    assert comparison["near_failure"]["n"] == np.count_nonzero(trees["actual_rul"] <= 30)
    assert comparison["cnn_minus_trees_mae"]["cycles"] == pytest.approx(
        metadata["mae"] - comparison["full_test"]["trees"]["mae"]
    )


@pytest.mark.parametrize("field", ["engine_id", "cycle", "actual_rul"])
def test_unpaired_exports_are_rejected(field):
    original = load_rows("cnn_predictions.csv")
    bad = original.copy()
    bad[field][0] += 1
    with pytest.raises(ValueError, match=field):
        validate_rows(bad, original["cycle"], original["actual_rul"])


def test_bootstrap_preserves_engine_pairs_and_sign():
    # Every within-engine difference is two. Independent resampling would inflate the interval.
    a = np.array([3., -102., 1002.])
    b = np.array([-1., 100., -1000.])
    assert paired_mae_difference(a, b) == {"cycles": 2., "paired_bootstrap_95": [2., 2.]}
    summary = summarize(np.array([30, 42]), np.array([-10., 10.]))
    assert summary["worst_engine_id"] == 42
    assert summary["worst_penalty"] == pytest.approx(np.expm1(1))
    assert summary["worst_penalty_share"] == pytest.approx(np.expm1(1) / summary["nasa_score"])


def test_modified_gpu_digest_is_rejected(tmp_path):
    metadata = json.loads((RESULTS / "cnn_metrics.json").read_text())
    metadata["hashes"]["test"] = "0" * 64
    (tmp_path / "cnn_metrics.json").write_text(json.dumps(metadata))
    (tmp_path / "metrics.json").write_bytes((RESULTS / "metrics.json").read_bytes())
    with pytest.raises(ValueError, match="hashes"):
        compare(DATA, tmp_path)


@NEEDS_DATA
def test_every_id_cycle_and_label_matches_nasa_and_reproduces_report():
    report = compare(DATA, RESULTS)
    saved = json.loads((RESULTS / "comparison.json").read_text())
    for subset in ("full_test", "near_failure"):
        assert saved[subset]["n"] == report[subset]["n"]
        for method in ("trees", "cnn", "age_baseline"):
            assert report[subset][method] == pytest.approx(saved[subset][method])
    np.testing.assert_allclose(report["cnn_minus_trees_mae"]["paired_bootstrap_95"],
                               saved["cnn_minus_trees_mae"]["paired_bootstrap_95"])


@NEEDS_DATA
@pytest.mark.parametrize("split", ["train", "test", "RUL"])
def test_each_local_source_file_is_verified(split, tmp_path):
    name = split + "_FD001.txt"
    (tmp_path / name).write_bytes((DATA / name).read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        read_fd001(tmp_path, split)

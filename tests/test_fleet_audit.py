"""Unit and saved-artifact tests for the independent CPU fleet audit."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from enginewatch.fleet_audit import PERIODS, STEP, audit, oracle_cents, policy, replay, scenarios

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results" / "fleet"
NEEDS_DATA = pytest.mark.skipif(not (DATA / "train_FD001.txt").exists(), reason="run enginewatch fetch first")


def brute_force(life):
    """Independent recursion over every available action on a small fleet."""
    @lru_cache(None)
    def value(remaining, turns):
        if not remaining or not turns:
            return 0
        candidates = []
        for choice in range(-1, len(remaining)):
            left = [x for j, x in enumerate(remaining) if j != choice]
            service = 0 if choice < 0 else 100 + 2 * min(100, remaining[choice])
            failure = 800 * sum(x <= STEP for x in left)
            next_life = tuple(x - STEP for x in left if x > STEP)
            candidates.append(service + failure + value(next_life, turns - 1))
        return min(candidates)

    return value(tuple(map(int, life)), PERIODS)


def test_assignment_bound_matches_enumeration():
    lives = np.array([[1, 1, 1], [6, 7, 12], [60, 61, 110], [11, 11, 11], [60, 60, 60]])
    np.testing.assert_array_equal(oracle_cents(lives), [brute_force(row) for row in lives])


def test_same_turn_service_prevents_failure_and_costs_are_capped():
    life = np.array([[6, 6, 107], [60, 61, 62]])
    actions = np.zeros((2, PERIODS), dtype=int)
    actions[0, :2] = [1, 3]
    cost, failed, serviced = replay(life, actions)
    np.testing.assert_array_equal(cost, [112 + 800 + 300, 800])
    np.testing.assert_array_equal(failed, [1, 1])
    np.testing.assert_array_equal(serviced, [2, 0])


@pytest.mark.parametrize("moves", [[1, 1], [0, 1], [0, 3], [-1, 0]])
def test_serviced_failed_and_unknown_slots_are_unavailable(moves):
    actions = np.zeros((1, PERIODS), dtype=int)
    actions[0, :2] = moves
    with pytest.raises(ValueError):
        replay(np.array([[6, 75]]), actions)


def test_policy_masks_inactive_slots_and_can_wait():
    weights = {}
    for key, size in (("wait.0", 33), ("delta.0", 65)):
        weights[key + ".weight"] = np.zeros((1, size), np.float32)
        weights[key + ".bias"] = np.zeros(1, np.float32)
    for key in ("wait.2", "delta.2"):
        weights[key + ".weight"] = np.zeros((1, 1), np.float32)
        weights[key + ".bias"] = np.zeros(1, np.float32)
    weights["delta.2.bias"][:] = -2
    z = np.zeros((2, 2, 32), dtype=np.float32)
    active = np.array([[False, True], [False, False]])
    np.testing.assert_array_equal(policy(weights, z, active, 9), [2, 0])


@NEEDS_DATA
def test_scenario_draws_detect_holdout_leakage_and_age_changes():
    result = json.loads((RESULTS / "benchmark.json").read_text())
    result["engine_ids"][0][1] = result["fit_ids"][0]
    with pytest.raises(ValueError, match="scenario IDs"):
        scenarios(DATA, result)
    result = json.loads((RESULTS / "benchmark.json").read_text())
    result["ages"][0][2] += 1
    with pytest.raises(ValueError, match="scenario ages"):
        scenarios(DATA, result)


@NEEDS_DATA
def test_replay_all_512_scenarios_and_five_policies():
    summary = audit(DATA, RESULTS)
    assert set(summary) == {"wait", "age", "myopic", "learned", "oracle"}
    assert summary["wait"]["services"] == 0
    assert summary["oracle"]["cost"] == min(v["cost"] for v in summary.values())

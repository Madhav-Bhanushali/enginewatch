"""Independent NumPy replay and exact scheduling bound for the saved fleet run."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import histories, read_fd001

SLOTS, PERIODS, STEP = 6, 10, 6
SENSORS = np.array([2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]) + 4
METHODS = ("wait", "age", "myopic", "learned", "oracle")


def check(actual, expected, name):
    if not np.array_equal(actual, expected):
        raise ValueError(f"{name} disagrees with the independent replay")


def scenarios(data, benchmark):
    """Regenerate the split and all evaluation draws without consulting saved costs."""
    fleet = histories(read_fd001(data, "train"))
    ids = np.random.default_rng(42).permutation(np.arange(1, 101))
    fit, holdout = np.sort(ids[:75]), np.sort(ids[75:])
    check(benchmark["fit_ids"], fit, "fit IDs")
    check(benchmark["test_ids"], holdout, "holdout IDs")
    rng = np.random.default_rng(121)
    engine = np.stack([rng.choice(holdout, SLOTS, replace=False) for _ in range(512)])
    lengths = np.array([len(fleet[i]) for i in range(1, 101)])
    ages = rng.integers(30, lengths[engine - 1])
    check(benchmark["engine_ids"], engine, "scenario IDs")
    check(benchmark["ages"], ages, "scenario ages")
    life = lengths[engine - 1] - ages
    training_sensors = np.vstack([fleet[i][:, SENSORS] for i in fit])
    mean, sd = training_sensors.mean(0), training_sensors.std(0)
    # Average only observed prefixes. Work in float64 until the policy input cast.
    table = np.zeros((101, lengths.max() + 1, 29), dtype=np.float32)
    for i in holdout:
        z = (fleet[i][:, SENSORS] - mean) / sd
        for end in range(30, len(z)):
            table[i, end, 0] = end / 200
            table[i, end, 1:15] = z[end - 5:end].mean(0)
            table[i, end, 15:] = z[end - 30:end].mean(0)
    elapsed = np.arange(PERIODS)[None, :, None] * STEP
    observed = np.where(life[:, None] > elapsed, ages[:, None] + elapsed, 0)
    return table[engine[:, None], observed], ages, life


def oracle_cents(life):
    """Assign each service to a deadline at most once, with at most one service per turn.

    Start by charging all in-horizon failures. Each valid service recovers its failure
    charge less its service cost. Servicing a survivor beyond the horizon can never help.
    """
    n, slots = life.shape
    mask = np.arange(1 << slots)
    best = np.full((n, len(mask)), 10**8, dtype=np.int64)
    best[:, 0] = 800 * (life <= PERIODS * STEP).sum(axis=1)
    for turn in range(PERIODS):
        new = best.copy()  # waiting
        for j in range(slots):
            bit = 1 << j
            source = mask[(mask & bit) == 0]
            r = life[:, j] - turn * STEP
            allowed = (r > 0) & (life[:, j] <= PERIODS * STEP)
            change = np.where(allowed, 100 + 2 * r - 800, 10**8)
            new[:, source | bit] = np.minimum(new[:, source | bit], best[:, source] + change[:, None])
        best = new
    return best.min(axis=1)


def linear(weights, name, x):
    return x @ weights[name + ".weight"].T + weights[name + ".bias"]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def encode(weights, features):
    z = silu(linear(weights, "encode.0", features))
    z = silu(linear(weights, "encode.2", z))
    risk = sigmoid(linear(weights, "risk", z).squeeze(-1))
    return z, risk


def policy(weights, encoded, active, turn):
    """Evaluate the wait and service cost heads, excluding unavailable slots."""
    remaining = np.full((len(active), 1), 1 - np.float32(turn) / np.float32(PERIODS), dtype=np.float32)
    context = np.column_stack(((encoded * active[..., None]).sum(axis=1), remaining))
    wait = linear(weights, "wait.2", silu(linear(weights, "wait.0", context)))
    fleet = np.broadcast_to(context[:, None], (*active.shape, context.shape[-1]))
    state = np.concatenate((encoded, fleet), axis=-1)
    delta = linear(weights, "delta.2", silu(linear(weights, "delta.0", state))).squeeze(-1)
    return np.column_stack((wait, np.where(active, wait + delta, np.inf))).argmin(axis=1)


def replay(life, actions, choose=None):
    """Check legality and optional policy choices. Return costs in integer cents and event counts."""
    n, slots = life.shape
    if actions.shape != (n, PERIODS) or not np.issubdtype(actions.dtype, np.integer):
        raise ValueError("invalid action history")
    left = np.ones_like(life, dtype=bool)
    cost = np.zeros(n, dtype=np.int64)
    failures = np.zeros(n, dtype=np.int64)
    for turn, action in enumerate(actions.T):
        if ((action < 0) | (action > slots)).any():
            raise ValueError("unknown service slot")
        service = action[:, None] == np.arange(1, slots + 1)
        if (service & ~left).any():
            raise ValueError("service of an inactive engine")
        if choose is not None:
            check(action, choose(turn, left), f"actions at turn {turn}")
        remaining = life - turn * STEP
        left &= ~service
        failed = left & (remaining <= STEP)
        left &= ~failed
        failures += failed.sum(axis=1)
        cost += (service * (100 + 2 * np.clip(remaining, 0, 100))).sum(axis=1)
        cost += 800 * failed.sum(axis=1)
    return cost, failures, (actions > 0).sum(axis=1)


def audit(data: Path, folder: Path):
    result = json.loads((folder / "benchmark.json").read_text())
    replays = json.loads((folder / "replays.json").read_text())
    features, ages, life = scenarios(data, result)
    with np.load(folder / "policy.npz", allow_pickle=False) as archive:
        weights = dict(archive)
    if not all(w.dtype == np.float32 and np.isfinite(w).all() for w in weights.values()):
        raise ValueError("invalid policy weights")
    z, risk = encode(weights, features)
    optimum = oracle_cents(life)
    check(len(replays), 12, "replay count")
    for i, example in enumerate(replays):
        check(example["ages"], ages[i], "replay ages")
        check(example["life"], life[i], "replay lifetimes")
        # GPU risk exports are rounded to five decimals before JSON serialization.
        np.testing.assert_allclose(example["risk"], risk[i], atol=1e-5, rtol=0)

    def priority(scores, threshold, active):
        scores = np.where(active, scores, -np.inf)
        return np.where(scores.max(axis=1) >= threshold, scores.argmax(axis=1) + 1, 0)

    rules = {
        "wait": lambda t, active: np.zeros(len(active), dtype=int),
        "age": lambda t, active: priority(features[:, t, :, 0] * 200, 150, active),
        "myopic": lambda t, active: priority(risk[:, t], .15, active),
        "learned": lambda t, active: policy(weights, z[:, t], active, t),
        "oracle": None,
    }
    summary = {}
    for name in METHODS:
        actions = np.asarray(result["actions"][name])
        cents, failures, services = replay(life, actions, rules[name])
        check(result["costs"][name], cents / 100, f"{name} costs")
        if name == "oracle":
            check(cents, optimum, "optimal assignment cost")
        elif (cents < optimum).any():
            raise ValueError(f"{name} beats the optimal assignment")
        if name != "myopic":
            for i, example in enumerate(replays):
                check(example["actions"][name], actions[i], f"{name} replay actions")
                check(example["costs"][name], cents[i] / 100, f"{name} replay cost")
        metrics = dict(cost=float(cents.mean() / 100), failures=float(failures.mean()),
                       services=float(services.mean()))
        for key, value in metrics.items():
            np.testing.assert_allclose(result["summary"][name][key], value, atol=5e-6, rtol=0)
        summary[name] = metrics
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results/fleet"))
    args = parser.parse_args()
    print(json.dumps(audit(args.data, args.results), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

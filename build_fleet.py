"""Validate the recorded strategies and build the standalone fleet replay."""
from functools import lru_cache
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POLICIES = ("learned", "age", "wait", "oracle")


def validate(replay):
    ages, life, risk = (replay[key] for key in ("ages", "life", "risk"))
    if len(ages) != 6 or len(life) != 6 or any(type(x) is not int or x < 0 for x in ages + life):
        raise ValueError("Expected six nonnegative integer ages and remaining lifetimes")
    if len(risk) != 10 or any(len(row) != 6 or any(not 0 <= p <= 1 for p in row) for row in risk):
        raise ValueError("Expected ten rounds of six forecast probabilities")

    # Use integer hundredths to independently verify the supplied hindsight schedule.
    def step(t, active, action):
        cost = 0
        for i, start in enumerate(life):
            bit = 1 << i
            if active & bit:
                remaining = start - 6 * t
                if action == i + 1:
                    active ^= bit
                    cost += 100 + 2 * min(remaining, 100)
                elif remaining <= 6:
                    active ^= bit
                    cost += 800
        return active, cost

    @lru_cache(None)
    def optimum(t, active):
        if t == 10 or not active:
            return 0
        choices = [0] + [i + 1 for i in range(6) if active & (1 << i)]
        return min(cost + optimum(t + 1, left) for left, cost in
                   (step(t, active, action) for action in choices))

    for name in POLICIES:
        actions = replay["actions"][name]
        if len(actions) != 10 or (name == "wait" and any(actions)):
            raise ValueError(f"Invalid {name} schedule")
        active, total = 63, 0
        for t, action in enumerate(actions):
            if type(action) is not int or not 0 <= action <= 6 or (action and not active & (1 << (action - 1))):
                raise ValueError(f"Invalid {name} service in round {t + 1}")
            active, cost = step(t, active, action)
            total += cost
        if not math.isclose(total / 100, replay["costs"][name], abs_tol=1e-8):
            raise ValueError(f"Incorrect {name} replay cost")
        if name == "oracle" and total != optimum(0, 63):
            raise ValueError("Hindsight schedule is not optimal")


def build():
    replays = json.loads((ROOT / "results/fleet/replays.json").read_text(encoding="utf-8"))
    if len(replays) != 12:
        raise ValueError("Expected 12 fleets")
    for replay in replays:
        validate(replay)
    source = (ROOT / "fleet.html.in").read_text(encoding="utf-8")
    payload = json.dumps(replays, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    (ROOT / "fleet.html").write_text(source.replace("__FLEETS__", payload), encoding="utf-8")


if __name__ == "__main__":
    build()

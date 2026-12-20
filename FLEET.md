# Fleet scheduling under a one-service limit

A six-engine fleet has one maintenance slot every six simulated cycles. Which engine should get it, and when is waiting cheaper? This experiment uses the complete training histories from [NASA C-MAPSS FD001](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) to construct scheduling scenarios. It is separate from the [remaining-life prediction benchmark](README.md).

[Play the fleet simulator](https://madhav-bhanushali.github.io/enginewatch/fleet.html) · [Open the offline version](fleet.html) · [Inspect all 512 scenarios](results/fleet/benchmark.json)

## What the extra service bought

The learned scheduler prevented more simulated breakdowns than the immediate-risk rule, but spent more on preventive service. These are totals over the same 512 scenarios. The final column reports mean cost per scenario.

| Policy | Failures | Preventive services | Mean cost |
| --- | ---: | ---: | ---: |
| Always wait | 1,057 | 0 | 16.52 |
| Age threshold | 157 | 1,644 | 8.39 |
| Immediate risk | 55 | 1,064 | **3.20** |
| Learned scheduler | **15** | 1,289 | 3.48 |
| Hindsight optimum | 12 | 1,045 | 2.39 |

The immediate-risk rule was cheapest among the four policies that could act without knowing the future. Compared with that rule, the learned scheduler cost less in 40 scenarios, tied in 39 and cost more in 433. Its 225 additional services came with 40 fewer failures.

### What changes if a failure costs more?

![With the same actions, the learned scheduler becomes cheaper than the immediate-risk rule above 11.555 cost units per failure.](figures/fleet-cost.svg)

Preventive service alone cost 1,660.86 units for the learned policy and 1,198.66 for the immediate-risk rule. Dividing the **462.20** extra units by **40** fewer failures gives a break-even price of **11.555** units per failure. At a price of 12, the learned policy would cost 3.60 per scenario versus 3.63 for immediate risk.

This is a retrospective calculation on the same actions. The [chart generator](build_charts.py) changes only the failure charge. It does not retrain either policy, change the service cost or establish a price for actual aircraft failures.

## Simulation rules

Each scenario begins with six distinct engines. There are ten decisions covering 60 cycles. At each decision the policy can wait or permanently remove one active engine for preventive service. Service occurs before failures in that six-cycle interval.

* Preventive service costs `1 + 0.02 × min(remaining cycles, 100)`. This uses the simulated engine's hidden lifetime to charge for discarding useful life.
* Any other active engine with six or fewer cycles left fails, costs 8 units and leaves the fleet. Several engines can fail in a single interval.
* Surviving engines advance six cycles. There is no replacement, downtime, end-of-horizon penalty, salvage credit or requirement to maintain a minimum fleet size.

The simulator uses true remaining life for transitions, costs and training targets. During evaluation the learned policy sees observed history, active status and time left in the scenario. Only the oracle uses future lifetimes to choose an action.

## Training and evaluation

Seed 42 splits the 100 complete FD001 trajectories by engine into 75 fitting engines and 25 held-out engines. The script samples 8,192 fitting scenarios with seed 120 and 512 evaluation scenarios with seed 121. Each engine starts at a uniformly sampled cycle from 30 through the cycle immediately before its simulated failure. Every policy faces the same evaluation scenarios.

The [GPU training script](gpu/fleet.py) standardizes 14 sensors using fitting rows alone. Each engine has 29 inputs, its age divided by 200 and the trailing 5-cycle and 30-cycle means of those standardized readings. The policy encodes engines with shared weights and sums the embeddings of active engines to represent the fleet. A separate scalar gives the fraction of decisions remaining. A wait head estimates future cost and a second head estimates each service action's change in cost relative to waiting.

Training uses offline fitted Q-learning on simulated transitions. The script samples decision times and counterfactual active subsets, evaluates every legal action, and fits immediate cost plus the minimum estimated future cost. The terminal value is zero. An auxiliary head learns whether the engine will fail within the next six cycles. Its binary cross-entropy enters the loss with weight 3. Training uses seed 17, AdamW, 1,800 updates, batches of 384 states and a target network refreshed every 60 updates.

### Comparison policies

* **Wait** always leaves the maintenance slot empty.
* **Age** services the oldest active engine when it has reached 150 cycles.
* **Myopic risk** services the active engine with the highest auxiliary risk score if that score reaches 0.15. It shares the learned encoder and risk head. The scores have no independent probability calibration.
* **Learned** chooses the legal action with the lowest estimated total remaining cost.
* **Oracle** knows all future lifetimes. Its exact optimum gives a lower bound on possible cost in this simulator. Tied optimal schedules can differ in their actions.

## Reproduce the scheduling run

Run [gpu/fleet.py](gpu/fleet.py) as a Kaggle GPU script with the verified NASA `train_FD001.txt` attached. The original run used a Tesla T4. Save `benchmark.json`, `policy.npz` and `replays.json` together in a separate folder to preserve the reference results. Pass that folder to the audit with `--results`. The [simulator builder](build_fleet.py) reads the twelve replays in `results/fleet/` and checks their costs before writing `fleet.html`.

## Independent CPU audit

The CPU replay reproduced every policy’s cost in all 512 scenarios, including all 512 hindsight optima.

The saved [scenario histories and scores](results/fleet/benchmark.json), [model weights](results/fleet/policy.npz) and [twelve example replays](results/fleet/replays.json) can be checked without PyTorch or a GPU. Run from the project root after installing dependencies. Skip the fetch step if the NASA files are already available.

```sh
uv sync --frozen
uv run --frozen enginewatch fetch
uv run --frozen python -m enginewatch.fleet_audit
uv run --frozen pytest -q tests/test_fleet_audit.py
```

The [NumPy audit](src/enginewatch/fleet_audit.py) verifies the input file digest, recreates the split, draws the same six-engine groups and starting ages, and rebuilds observations from the observed sensor prefixes. It loads the saved matrices and biases, computes the network outputs, and checks the non-oracle action histories. It checks the rounded risk scores in the twelve replays within 0.00001. All schedules must be legal, and every scenario cost is recomputed in integer hundredths of a cost unit.

The GPU oracle uses backward induction on active masks. The audit independently solves a deadline assignment problem. It starts by charging all failures within 60 cycles. Each turn can assign one as-yet unserviced engine before its deadline, recovering that failure charge less the service cost. The audit keeps the cheapest schedule for each subset of assigned engines. Service of an engine surviving the horizon cannot save a failure charge, so an optimum never requires it. The final minimum must match the saved oracle cost in every scenario. Small synthetic fleets are also checked by exhaustive recursion.

## Limits of the experiment

The 512 scenarios repeatedly draw from only 25 held-out engines. Treat the scores as descriptive comparisons on shared simulator scenarios. Independent engine-level replication, additional training seeds and different service prices, horizons and resource constraints would be needed to assess robustness.

The experiment reuses complete training trajectories from FD001. The 25 held-out policy engines also supplied calibration examples in the separate life-prediction project. The scheduling model was trained separately and uses its own risk head. NASA's truncated test histories cannot supply the complete future trajectories needed for this simulation.

Costs and maintenance rules are illustrative assumptions. In particular, the simulator can charge for unused true life and lets the fleet shrink without a service-level penalty. The results give no basis for operating or maintaining real aircraft.

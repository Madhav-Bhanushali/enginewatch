# What changes when late predictions cost twice as much?

**The weighted CNN overestimated remaining life on 57 of 100 engines, down from 67.** The mean absolute error fell by about one cycle. The uncertainty in that difference is large enough to include either a gain or a loss.

This is a **post hoc follow-up**. The [original benchmark](README.md) exposed several large overestimates, which motivated the choice of loss. The same 100 NASA FD001 test engines appear here. They did not enter model fitting, but we had already seen outcomes on them when choosing this experiment. A fresh test fleet would be needed to confirm the result.

## Paired results

The reference is a new run trained alongside the weighted model. The original benchmark files remain unchanged. Each row below compares three-seed ensembles evaluated at the last observed cycle of every test engine. A positive prediction error means the model put failure too far in the future.

| Measure | Reference | Weighted | Weighted minus reference | Paired 95% bootstrap interval |
| --- | ---: | ---: | ---: | ---: |
| Mean absolute error, cycles | 17.84 | 16.87 | −0.98 | −3.68 to +1.34 |
| Late forecasts out of 100 | 67 | 57 | −10 | −18 to −3 |
| PHM08 penalty, sum | 826,758 | 16,828 | −809,930 | −2,259,666 to +20,206 |
| Coverage of nominal 90% intervals | 96% | 98% | +2 percentage points | −2 to +6 percentage points |

The weighted ensemble reduced the mean signed error from +9.59 to +5.51 cycles, so some tendency toward late predictions remained. Root mean squared error fell from 28.98 to 24.11 cycles. Mean interval width grew from 119.74 to 123.61 cycles. The extra coverage came with wider bounds.

**One engine can dominate the penalty.** Engine 15 accounted for 75.2% of the reference total. Engine 78 accounted for 78.0% of the weighted total. The [PHM08 penalty](https://www.papers.phmsociety.org/index.php/phmconf/article/download/2348/1323#page=2) adds `exp(error / 10) − 1` for overestimates and `exp(−error / 13) − 1` for underestimates. The steep exponential makes the total sensitive to which engines are sampled. Despite the large observed drop, its bootstrap interval crosses zero. Even the weighted ensemble's penalty exceeds the original age-only baseline's 7,672.

## Did the direction depend on the training seed?

Each comparison uses the same seed in both arms. Values below show reference → weighted. All three pairs had fewer late forecasts, lower mean absolute error and lower penalties. The seeds share the same training and test data, so these runs cannot establish the effect on a new population.

| Seed | Mean absolute error, cycles | Late forecasts | PHM08 penalty |
| --- | ---: | ---: | ---: |
| 17 | 19.35 → 17.81 | 66 → 56 | 747,729 → 54,091 |
| 29 | 20.22 → 18.13 | 61 → 53 | 4,019,652 → 10,793 |
| 61 | 18.76 → 18.19 | 65 → 61 | 3,159,410 → 21,372 |

## What changed and what stayed fixed

The [GPU script](gpu/temporal.py) uses smooth L1 loss on remaining life scaled by 100, with a transition at 0.2 in scaled units. The reference gives every example weight 1. The weighted arm doubles the loss when a prediction exceeds its target. This changes the training objective. It does not optimize the PHM08 penalty directly.

Both arms used a Tesla T4, PyTorch 2.11.0+cu130, CUDA 13.0 and NumPy 2.1.3. They used the same 75 fitting engines, 13,297 complete 30-cycle windows, sensor scaling, CNN, AdamW schedule, 32 epochs and three seeds. The script resets each seed before training its network. CUDA operations can vary across runs. For example, the original CNN penalty was 826,059 and the new reference yielded 826,758.

Each arm calibrates its own interval on identical prefixes of 25 held-out engines. The radius is the 24th smallest absolute ensemble residual, 66.84 cycles for the reference and 69.63 for the weighted model. The lower endpoint is floored at zero. Calibration cuts are simulated and may follow a different distribution from NASA's test censoring. Coverage is an observed fraction on these engines.

The bootstrap draws 100 test engine IDs with replacement 10,000 times using seed 42. Each draw retains both arms' forecasts, labels and precomputed intervals. The analysis uses the same draws across metrics and reports the 2.5th and 97.5th percentiles of each paired change. Intervals are conditional on the fitted ensembles and calibration data. They do not incorporate retraining, model selection or the choice to investigate this loss after seeing the original results. No adjustment was made for multiple comparisons.

## Audit the saved GPU run on CPU

Run from the repository root. The fetch step is needed only when the verified NASA files are absent.

```sh
uv sync --frozen
uv run --frozen enginewatch fetch
uv run --frozen python -m enginewatch.loss_study
uv run --frozen pytest -q tests/test_loss_study.py
```

The [CPU audit](src/enginewatch/loss_study.py) reads the [reference](results/loss_study/reference/) and [weighted](results/loss_study/asymmetric/) exports. It verifies the NASA file hashes, recomputes the exact fitting IDs and calibration cuts, and checks the GPU runtime, training counts, seeds and loss weights. It reconciles all test IDs, cycles and labels, reconstructs each ensemble from its three float32 test predictions, and checks the recorded seed errors. It recomputes calibration residuals, radii, interval endpoints, coverage and reported accuracy before writing [analysis.json](results/loss_study/analysis.json).

The calibration exports contain ensemble forecasts only. The audit can verify their residuals and the resulting intervals, but cannot reconstruct calibration forecasts from separate seeds or recover model weights. For new training, follow the [GPU replication steps](README.md#repeat-the-gpu-experiment) and keep the new exports in a separate folder.

This exploratory simulation has no independent aircraft maintenance validation.

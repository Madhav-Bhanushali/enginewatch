# EngineWatch

**Six engines, one maintenance slot. Which engine would you service?**

[Play the fleet simulator](https://madhav-bhanushali.github.io/enginewatch/fleet.html) · [Inspect individual forecasts](https://madhav-bhanushali.github.io/enginewatch/demo.html) · [Check the results](#reproduce-on-cpu)

EngineWatch uses [NASA’s simulated turbofan histories](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) to study two decisions. First, predict how many cycles an engine can still run. Then, when several engines compete for service, decide which one can wait.

## Would you pay for fewer failures?

In 512 simulated fleets, a reinforcement-learning policy recorded **15 failures**. A simpler rule that serviced the engine at highest immediate risk above a threshold recorded **55**. The learned policy also used **225 more preventive services**. With a failure priced at 8 units, those extra services made the learned policy more expensive on average, 3.48 units per scenario versus 3.20.

![Mean cost curves cross at 11.555 units per failure. At the simulated price of 8, immediate risk costs less.](figures/fleet-cost.svg)

The chart holds all decisions fixed and changes the price of a failure. At **11.555 units**, the two schedules break even. That threshold depends on the observed scenarios and the assumed service costs. The scenarios reuse 25 held-out engines, and a new price could lead a retrained policy to act differently.

[Try 12 scenarios](https://madhav-bhanushali.github.io/enginewatch/fleet.html) in ten rounds each. Service one engine or wait, then compare your decisions with the learned policy, an age rule, waiting, and the best schedule in hindsight. See the [fleet study](FLEET.md) for all five policies, the exact optimization method and the CPU replay audit.

## Where do forecasts go wrong?

Two sensor models averaged about 18 cycles of absolute error on 100 test engines. A handful of late predictions made their penalties much larger than those of a less accurate age-only forecast. The [interactive forecast report](https://madhav-bhanushali.github.io/enginewatch/demo.html) opens on engine 67, where boosted trees predicted nearly 100 extra cycles.

[![EngineWatch forecast audit showing the outlier for engine 67](preview.png)](https://madhav-bhanushali.github.io/enginewatch/demo.html)

[Inspect the comparison data](results/comparison.json) or download the raw [forecast report](./demo.html) and [fleet simulator](./fleet.html) to use either offline in a browser.

### Forecast results

All metrics use original, uncapped remaining useful life (RUL) labels. Lower is better in every column.

| Forecast | Mean absolute error, cycles | Root mean squared error, cycles | PHM08 penalty, sum |
| --- | ---: | ---: | ---: |
| Age only | 31.47 | 36.64 | 7,671.94 |
| Boosted trees, CPU | 17.81 | 25.33 | 25,166.76 |
| Temporal CNN ensemble, GPU | 17.84 | 28.98 | 826,059.29 |

The trees beat the age baseline on absolute error for **75 of 100 engines**. The average reduction was **13.66 cycles** with a 95% paired bootstrap interval of **9.35 to 18.04**. The CNN's mean absolute error minus the trees' was **+0.03 cycles**, with a 95% interval of **−3.21 to +3.42**. These results give little evidence of an overall advantage for either sensor model.

The [comparison](src/enginewatch/compare.py) checks the engine IDs, final cycles and labels against NASA's raw files and verifies all three input hashes against the GPU run. It recovers the exported CNN predictions at the original float32 precision before scoring in float64. The bootstrap resamples 100 whole engine pairs with replacement 10,000 times using seed 42 and takes the 2.5th and 97.5th percentiles. It measures test sample variability for the fitted models. Retraining and split selection could introduce additional uncertainty.

### Where the models failed

The [PHM08 scoring rule](https://www.papers.phmsociety.org/index.php/phmconf/article/download/2348/1323#page=2) penalizes overestimates more sharply because a late forecast can delay maintenance. For error `d = predicted − actual`, sum `exp(d / 10) − 1` for positive errors and `exp(−d / 13) − 1` otherwise.

| Forecast | Worst test engine | Observed cycle | Actual RUL | Predicted RUL | Share of total penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Boosted trees | 67 | 71 | 77 | 176.96 | 87.2% |
| Temporal CNN | 15 | 76 | 83 | 216.39 | 75.2% |

![One engine accounted for 87.2% of the tree penalty and one for 75.2% of the CNN penalty. The worst case for age alone contributed 13.5%.](figures/penalty-share.svg)

Neither model trained against the asymmetric penalty. The large errors above stayed in the reported results. They illustrate why average accuracy alone cannot justify maintenance decisions.

### What if training penalizes late forecasts more heavily?

In a [follow-up GPU experiment](LOSS_STUDY.md), doubling the training weight for late forecasts reduced their count from **67 to 57**. The mean absolute error fell by 0.98 cycles, although the forecast moved farther from the truth on 57 engines. Large gains on a few engines outweighed many smaller losses.

![Paired changes in absolute error. The weighted model improved 43 forecasts and worsened 57, with a 74.7-cycle gain for engine 15.](figures/paired-loss.svg)

The paired 95% bootstrap interval for the mean error change spans −3.68 to +1.34 cycles. The study reused test engines after the first analysis, so a new fleet would be needed to confirm the result.

### Near failure

For the **25 engines with 30 or fewer actual cycles left**, mean absolute error was 2.92 cycles for the CNN, 5.76 for the trees and 38.48 for age alone. This is a retrospective description. Selecting these engines requires the true remaining life, so the result cannot tell an operator when to switch models or how reliably a warning system would detect imminent failures.

### Prediction intervals

| Forecast | Nominal coverage | Observed coverage | Radius, cycles | Mean width, cycles |
| --- | ---: | ---: | ---: | ---: |
| Boosted trees | 90% | 99/100 | 75.95 | 133.94 |
| Temporal CNN | 90% | 96/100 | 66.84 | 119.75 |

Each model uses one absolute error per held-out calibration engine. The split-conformal radius is the 24th smallest of 25 errors, using `ceil((25 + 1) × 0.90)`. The interval extends that far on either side of the prediction with a lower bound of zero. These intervals are wide. Engine 67 fell outside the trees' interval of 101.02 to 252.91 cycles. Engine 15 fell outside the CNN's interval of 149.55 to 283.24 cycles.

A coverage guarantee depends on exchangeability of calibration and future observations. The synthetic calibration cuts may differ from NASA's test censoring, and the calibration set is small. Observed coverage does not establish reliability for any individual engine or real aircraft.

## Reproduce on CPU

Run from the project directory with [uv](https://docs.astral.sh/uv/) installed. The lockfile targets Python 3.12. The public archive is about 12.4 MB. No account is needed. Once dependencies and data are present, the CPU benchmark and comparison can run offline with the included GPU predictions.

```sh
uv sync --frozen
uv run --frozen enginewatch fetch
uv run --frozen enginewatch run
uv run --frozen enginewatch compare
uv run --frozen python -m enginewatch.loss_study
uv run --frozen python -m enginewatch.fleet_audit
uv run --frozen pytest -q
```

For an existing archive, use `uv run --frozen enginewatch fetch --archive path/to/CMAPSSData.zip`. To keep a second CPU run separate, use `uv run --frozen enginewatch run --output results/repeat`. Tests check causal features, disjoint engine IDs, hidden calibration suffixes, the quantile rank, scoring, raw input digests, pairing and exported results. Tests requiring raw files run after `fetch`.

The [forecast builder](build_demo.py), [fleet builder](build_fleet.py) and [chart generator](build_charts.py) read the saved results. Run `python build_demo.py`, `python build_fleet.py` and `python build_charts.py` to regenerate the two offline reports and all three figures.

### Forecast observed histories

```sh
uv run --frozen enginewatch predict data/test_FD001.txt --output forecast.csv
```

This command refits the CPU model using the verified training file and takes an unlabeled input in NASA's whitespace-delimited 26-column format. Each row contains the engine ID, cycle, three settings and 21 sensor readings. Sort by engine and cycle, starting each history at cycle 1 with no gaps. The CSV contains one row per engine with the current cycle, tree prediction, interval and age baseline. Use histories with the same units, operating regime and sensor layout as FD001. Calibration starts at cycle 30, so shorter histories fall outside its scope.

### Repeat the GPU experiment

The original CNN benchmark above remains in `results/cnn_*`. The current [PyTorch script](gpu/temporal.py) runs a separate [post hoc loss study](LOSS_STUDY.md). It retrains the original loss alongside an alternative that doubles the weight of late predictions. Both arms run on the same GPU with the same three seeds. The CPU lockfile excludes PyTorch.

1. Create a private Kaggle Python script from `gpu/temporal.py` and enable a GPU accelerator. The script needs no internet access.
2. Attach one copy each of the verified `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` files. The script searches under `/kaggle/input`.
3. Run the script and download both output directories, `reference/` and `asymmetric/`, into a separate directory such as `results/repeat/`. Keep all four files in each arm, including seed predictions and calibration rows.
4. With the NASA files already fetched, run `uv run --frozen python -m enginewatch.loss_study --results results/repeat`. It audits both arms on CPU and writes `results/repeat/analysis.json`. Omit `--results` to audit the included follow-up run in `results/loss_study/`.

The training seeds are fixed, but CUDA kernels can vary between runs. Use the included predictions to reproduce the original benchmark scores with `enginewatch compare`. The new reference arm is a separate training run and may give different results.

## Experimental design

1. **Split by engine.** NASA's training file has 20,631 rows from 100 complete simulated lives. Permute sorted engine IDs using NumPy's default random generator with seed 42. Fit on the first 75 engines and reserve the other 25 for calibration. In ascending calibration ID order, draw one cut uniformly from cycle 30 through the cycle before failure using the same generator. Both models forecast each calibration prefix using only observations up to that cut.
2. **Use observed history.** Both sensor models include age and sensors 2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20 and 21. Windows restart for each engine. The target is `failure cycle − current cycle`. Engine ID, future sensor observations and final lifetime never enter the features. Longer trajectories contribute more training examples.
3. **Fit the age baseline and trees.** The baseline averages remaining life among fitting engines that reached the current age, returning zero if none did. The [tree model](src/enginewatch/model.py) uses every fitting cycle, including short histories. Its 43 features are age, trailing sensor means over 5 and 30 cycles and the differences between those means. Histogram gradient boosting minimizes squared error over 120 iterations with at most 12 leaves per tree, learning rate 0.06 and no early stopping.
4. **Fit the temporal CNN.** Train on 13,297 complete 30-cycle windows starting at cycle 30. Sensor scaling uses the fitting engines alone. Each window includes age divided by 200. Three networks with seeds 17, 29 and 61 each train for 32 epochs using dilated convolutions, smooth L1 loss and AdamW. Average their predictions before calibration. The models differ in input representation, training windows, loss and ensembling, so the comparison cannot isolate the effect of architecture or hardware.
5. **Score once per test engine.** NASA's 13,096 test rows come from a separate fleet. Its IDs restart at 1. Only the final observed cycle of each trajectory is scored. Predictions are floored at zero. The 100 test labels are used for evaluation only. No model is refit on calibration examples after its radius is chosen.

## Audit files

| File | Contents |
| --- | --- |
| [predictions.csv](results/predictions.csv) | Cycle, truth, tree and age forecasts, and tree interval endpoints |
| [calibration.csv](results/calibration.csv) | Cut cycle, actual RUL, tree forecast and absolute error for each held-out training engine |
| [metrics.json](results/metrics.json) | CPU scores, bootstrap interval, calibration summary, seed and fitting engine IDs |
| [cnn_predictions.csv](results/cnn_predictions.csv) | Cycle, truth, ensemble prediction and interval endpoints for all 100 test engines |
| [cnn_metrics.json](results/cnn_metrics.json) | GPU, seeds, individual and ensemble scores, calibration summary and input hashes |
| [comparison.json](results/comparison.json) | Paired difference, subset results, asymmetric penalties and largest contributions |

The original GPU export contains aggregate calibration results. Reconstructing its per-engine calibration errors requires rerunning training with additional logging. The [follow-up study](results/loss_study/) records calibration residuals for both training objectives. The [fleet archive](results/fleet/) contains the scheduling policy weights and the actions used to score every scenario.

## Data provenance and scope

NASA's [CMAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) describes FD001 as one sea-level operating condition with one high-pressure compressor degradation mode. These are simulated run-to-failure histories. This study does not test transfer to other degradation modes, operating conditions or real fleets. See Saxena, Goebel, Simon and Eklund, [Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation](https://ntrs.nasa.gov/citations/20090029214), PHM 2008.

The fetcher uses [NASA's archive](https://data.nasa.gov/docs/legacy/CMAPSSData.zip) with a [Zenodo mirror](https://doi.org/10.5281/zenodo.15346912) as fallback. It requires archive SHA-256 `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f` and verifies the three FD001 files against [individual digests](src/enginewatch/data.py) on extraction and loading. Raw data stays in the ignored `data/` directory.

The reported figures come from the saved predictions and evaluation code. The project has not undergone independent engineering validation.

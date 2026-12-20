"""An engine-disjoint training and split-conformal calibration protocol."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

# NASA labels the first sensor as 1. The first five columns precede the sensors.
SENSORS = (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)
SEED = 42
COVERAGE = 0.90
MIN_CYCLE = 30


def features(history: np.ndarray) -> np.ndarray:
    """One causal feature vector per observed cycle of a single engine."""
    sensors = history[:, np.array(SENSORS) + 4]
    sums = np.vstack([np.zeros(len(SENSORS)), sensors.cumsum(axis=0)])
    end = np.arange(1, len(history) + 1)

    def trailing(width):
        start = np.maximum(0, end - width)
        return (sums[end] - sums[start]) / (end - start)[:, None]

    short, long = trailing(5), trailing(30)
    return np.column_stack((history[:, 1], short, long, short - long))


def split_engines(train):
    """Reserve exactly one pre-failure cut per calibration engine."""
    if len(train) != 100:
        raise ValueError("FD001 requires 100 complete training trajectories")
    rng = np.random.default_rng(SEED)
    ids = rng.permutation(sorted(train))
    fit_ids = np.sort(ids[:75]).tolist()
    cuts = {int(i): int(rng.integers(MIN_CYCLE, len(train[i]))) for i in np.sort(ids[75:])}
    return fit_ids, cuts


def conformal_radius(errors, coverage=COVERAGE):
    """Order statistic of absolute calibration errors, with finite-sample correction."""
    rank = ceil((len(errors) + 1) * coverage)
    if not 0 < coverage < 1 or rank > len(errors):
        raise ValueError("coverage requires more calibration engines")
    return float(np.sort(np.abs(errors))[rank - 1])


def age_baseline(lifetimes, ages):
    """Empirical mean residual life conditional on having reached the observed age."""
    return np.array([np.maximum(lifetimes - age, 0).sum() / max(1, (lifetimes >= age).sum())
                     for age in ages])


@dataclass
class Predictor:
    estimator: HistGradientBoostingRegressor
    lifetimes: np.ndarray
    radius: float

    def predict(self, histories):
        ids = sorted(histories)
        batch = np.vstack([features(histories[i])[-1] for i in ids])
        with threadpool_limits(limits=1):
            center = np.maximum(0, self.estimator.predict(batch))
        baseline = age_baseline(self.lifetimes, batch[:, 0])
        return [
            dict(engine_id=i, cycle=len(histories[i]), predicted_rul=float(y),
                 lower_90=max(0., float(y - self.radius)), upper_90=float(y + self.radius),
                 age_baseline_rul=float(a))
            for i, y, a in zip(ids, center, baseline, strict=True)
        ]


def fit(train):
    """Fit on raw training histories only. No evaluation data is accepted here."""
    fit_ids, cuts = split_engines(train)
    X = np.vstack([features(train[i]) for i in fit_ids])
    y = np.concatenate([len(train[i]) - train[i][:, 1] for i in fit_ids])
    estimator = HistGradientBoostingRegressor(
        max_iter=120, learning_rate=0.06, max_leaf_nodes=12, min_samples_leaf=45,
        l2_regularization=1.0, max_features=0.75, early_stopping=False, random_state=SEED,
    )
    # The calibration feature extractor receives only the observed prefixes.
    calibration_X = np.vstack([features(train[i][:cut])[-1] for i, cut in cuts.items()])
    with threadpool_limits(limits=1):
        estimator.fit(X, y)
        centers = np.maximum(0, estimator.predict(calibration_X))
    calibration = []
    for (i, cut), center in zip(cuts.items(), centers, strict=True):
        truth = len(train[i]) - cut
        calibration.append(dict(engine_id=i, cycle=cut, actual_rul=truth,
                                predicted_rul=float(center), absolute_error=abs(float(center) - truth)))
    radius = conformal_radius([r["absolute_error"] for r in calibration])
    predictor = Predictor(estimator, np.array([len(train[i]) for i in fit_ids]), radius)
    return predictor, calibration, fit_ids

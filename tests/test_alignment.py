import numpy as np
import pytest
from sklearn.linear_model import Ridge

from src import config as C
from src.features import design_rows, features_at_origin, lagged_design, trailing_window
from src.models import PersistenceForecaster, RidgeForecaster
from src.simulation import simulate


def test_lagged_design_rows_are_strictly_past_values():
    y = np.arange(100, dtype=float)              # y[s] == s makes indices visible
    X = lagged_design(y, lags=(1, 2, 3, 24))
    assert np.isnan(X[:24]).any(axis=1).all() and not np.isnan(X[24:]).any()   # every early row is unusable
    for s in (24, 50, 99):
        assert np.array_equal(X[s], [s - 1, s - 2, s - 3, s - 24])


def test_features_at_origin_uses_only_observations_through_origin():
    y = np.arange(100, dtype=float)
    t = 40
    f = features_at_origin(y[: t + 1], t)                       # physically no data after t
    assert np.array_equal(f, [t, t - 1, t - 2, t - 23])
    assert np.array_equal(f, lagged_design(y)[t + 1])           # the row for target t+1
    with pytest.raises(ValueError):
        features_at_origin(y, 22)                               # needs y[t-23] -> t >= 23
    assert np.array_equal(features_at_origin(y, 23), [23, 22, 21, 0])


def test_trailing_window_targets_and_causality():
    y = np.arange(600, dtype=float)
    end, window = 499, 200
    X, Y = trailing_window(y, end, window)
    assert np.array_equal(Y, np.arange(300, 500))               # targets 300..499 inclusive, 200 rows
    assert X.shape == (200, 4)
    assert X[:, 0].max() == 498 and X[:, 3].min() == 276        # newest feature y[498], oldest y[276]
    poisoned = y.copy(); poisoned[end + 1:] = 1e9
    X2, Y2 = trailing_window(poisoned, end, window)
    assert np.array_equal(X, X2) and np.array_equal(Y, Y2)
    with pytest.raises(ValueError):
        trailing_window(y[: end + 1], end + 1, window)          # end not yet observed
    with pytest.raises(ValueError):
        design_rows(y, 10, 50)                                  # first target lacks lag-24 history


def test_ridge_forecaster_matches_sklearn_and_recovers_ar_coefficients():
    y = simulate(0, "none").y
    X, Y = design_rows(y, 24, 499)
    m = RidgeForecaster(1.0).fit(X, Y)
    ref = Ridge(alpha=1.0).fit(X, Y)
    assert np.allclose(m.predict(X), ref.predict(X))
    assert m.predict_one(X[5]) == pytest.approx(ref.predict(X[5:6])[0])
    assert abs(m.coef_[0] - C.PHI) < 0.12 and np.all(np.abs(m.coef_[1:]) < 0.15) and abs(m.intercept_) < 0.2


def test_persistence_predicts_lag1():
    y = np.arange(50, dtype=float)
    f = features_at_origin(y, 30)
    assert PersistenceForecaster().predict_one(f) == 30.0
    assert C.LAGS[0] == 1   # persistence relies on the first feature being lag 1

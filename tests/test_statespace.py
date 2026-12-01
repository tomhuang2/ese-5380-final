"""State-space forecaster: reduces to OLS at lam = 0, Kalman step by hand, missing data, invariance,
likelihood picks a moving level only when there is one, and the same leakage checks as the baseline."""
import numpy as np
import pytest

from src.backtest import run_backtest
from src.detectors import TwoSidedCUSUM
from src.models import RidgeForecaster
from src.policies import CUSUMPolicy, FrozenPolicy, PeriodicPolicy
from src.simulation import simulate
from src.statespace import StateSpaceForecaster


def _ar_series(n, seed, level_sd=0.0, phi=0.6):
    """y[s] = c[s] + phi * y[s-1] + eps; c is a random walk with step SD ``level_sd`` (0 -> constant)."""
    rng = np.random.default_rng(seed)
    c = np.cumsum(level_sd * rng.standard_normal(n))
    y = np.zeros(n)
    for s in range(1, n):
        y[s] = c[s] + phi * y[s - 1] + rng.standard_normal()
    X = y[:-1, None]
    return X, y[1:]


def test_lambda_zero_is_ordinary_least_squares():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 4))
    Y = 0.3 + X @ np.array([0.5, -0.2, 0.1, 0.05]) + 0.5 * rng.standard_normal(300)
    m = StateSpaceForecaster(lambda_grid=(0.0,)).fit(X, Y)
    A = np.column_stack([np.ones(300), X])
    coef = np.linalg.lstsq(A, Y, rcond=None)[0]
    x_new = rng.standard_normal(4)
    assert np.allclose(m.predict_one(x_new), coef[0] + x_new @ coef[1:], atol=1e-5)
    assert np.allclose(m.beta, coef[1:], atol=1e-5)          # standardisation leaves slopes unchanged


def test_kalman_level_step_by_hand():
    m = StateSpaceForecaster(lambda_grid=(0.01,)).fit(*_ar_series(200, 1, level_sd=0.05))
    x, y = np.array([0.7]), 1.3
    P_pred = m.P + m.lam
    pred = m.predict_one(x)
    v = (y - pred) / m.s                                       # innovation in standardised units
    K = P_pred / (P_pred + 1.0)
    level_before = m.level
    m.update(x, y)
    assert np.isclose(m.level, level_before + K * v) and np.isclose(m.P, P_pred * (1 - K))


def test_missing_target_is_prediction_only():
    m = StateSpaceForecaster(lambda_grid=(0.01,)).fit(*_ar_series(200, 2, level_sd=0.05))
    level, P = m.level, m.P
    m.update(np.array([0.1]), np.nan)
    assert m.level == level and np.isclose(m.P, P + 0.01)


def test_missing_targets_inside_fit_window_are_skipped():
    X, Y = _ar_series(300, 3)
    Y_gap = Y.copy(); Y_gap[100:130] = np.nan
    m = StateSpaceForecaster().fit(X, Y_gap)
    assert np.isfinite(m.predict_one(X[-1])) and np.all(np.isfinite(m.loglik_))


def test_affine_invariance_of_forecasts():
    X, Y = _ar_series(250, 4, level_sd=0.03)
    a, b = 120.0, 1000.0
    m1 = StateSpaceForecaster().fit(X, Y)
    m2 = StateSpaceForecaster().fit(a * X + b, a * Y + b)
    assert m1.lam == m2.lam
    assert np.isclose(m2.predict_one(a * X[-1] + b), a * m1.predict_one(X[-1]) + b, rtol=1e-8)


def test_likelihood_picks_moving_level_only_when_present():
    lam_moving = StateSpaceForecaster().fit(*_ar_series(600, 5, level_sd=0.15)).lam
    lam_fixed = StateSpaceForecaster().fit(*_ar_series(600, 5, level_sd=0.0)).lam
    assert lam_moving >= 1e-3 and lam_fixed <= 1e-4


def test_fit_rejects_nan_inputs():
    X, Y = _ar_series(100, 6)
    X[5, 0] = np.nan
    with pytest.raises(ValueError):
        StateSpaceForecaster().fit(X, Y)


# ---------------------------------------------------------------- leakage checks in the backtest
POLICIES = {
    "frozen": lambda: FrozenPolicy(),
    "periodic": lambda: PeriodicPolicy(100, 1000),
    "cusum": lambda: CUSUMPolicy(TwoSidedCUSUM(0.25, 4.0, 1.0), 9),
}


@pytest.mark.parametrize("t0", [1050, 1199, 1250, 1898])
@pytest.mark.parametrize("name", list(POLICIES))
def test_statespace_future_poisoning_does_not_change_past(t0, name):
    y = simulate(5, "abrupt").y
    poisoned = y.copy()
    poisoned[t0 + 1:] += 1000.0
    a = run_backtest(y, StateSpaceForecaster(), POLICIES[name]())
    b = run_backtest(poisoned, StateSpaceForecaster(), POLICIES[name]())
    k = t0 + 1 - 1000 + 1                                   # forecasts for targets 1000..t0+1
    assert np.array_equal(a.y_pred[:k], b.y_pred[:k])
    assert [t for t in a.refit_times if t <= t0] == [t for t in b.refit_times if t <= t0]
    assert a.y_pred[k] != b.y_pred[k]


def test_statespace_frozen_adapts_state_but_not_parameters():
    y = simulate(0, "abrupt").y
    r = run_backtest(y, StateSpaceForecaster(), FrozenPolicy())
    assert r.n_refits == 0 and len(r.fit_log) == 1 and "lam" in r.fit_log[0]


@pytest.mark.parametrize("make", [lambda: RidgeForecaster(0.01), lambda: StateSpaceForecaster()])
def test_missing_targets_not_scored_and_not_monitored(make):
    y = simulate(3, "abrupt").y.copy()
    y[1300:1310] = np.nan
    y_feat = y.copy()
    for i in range(1300, 1310):                             # causal forward fill of the inputs
        y_feat[i] = y_feat[i - 1]
    pol = CUSUMPolicy(TwoSidedCUSUM(0.25, 4.0, 1.0), 9)
    r = run_backtest(y, make(), pol, y_features=y_feat)
    assert np.isnan(r.residuals[300:310]).all() and not np.isnan(r.residuals[:300]).any()
    assert np.isfinite(r.y_pred).all()
    # the same run with the gap poisoned in y_features *after* the gap ends must not change earlier forecasts
    y_feat2 = y_feat.copy(); y_feat2[1500:] += 1000.0
    r2 = run_backtest(y, make(), CUSUMPolicy(TwoSidedCUSUM(0.25, 4.0, 1.0), 9), y_features=y_feat2)
    assert np.array_equal(r.y_pred[:501], r2.y_pred[:501])

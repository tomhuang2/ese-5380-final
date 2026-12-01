"""Leakage tests: nothing after hour t may influence the forecast for y[t+1] or a refit at t."""
import numpy as np
import pytest

from src.backtest import run_backtest
from src.detectors import TwoSidedCUSUM
from src.models import RidgeForecaster
from src.policies import CUSUMPolicy, FrozenPolicy, PeriodicPolicy
from src.simulation import simulate


def _policies():
    return {
        "frozen": lambda: FrozenPolicy(),
        "periodic": lambda: PeriodicPolicy(100, 1000),
        "cusum": lambda: CUSUMPolicy(TwoSidedCUSUM(0.5, 5.0, 1.0), 9),
    }


@pytest.mark.parametrize("t0", [1050, 1099, 1199, 1250, 1500, 1898])
@pytest.mark.parametrize("name", ["frozen", "periodic", "cusum"])
def test_future_poisoning_does_not_change_past_forecasts(t0, name):
    y = simulate(5, "abrupt").y
    poisoned = y.copy()
    poisoned[t0 + 1:] += 1000.0                                      # corrupt everything after hour t0
    a = run_backtest(y, RidgeForecaster(1.0), _policies()[name]())
    b = run_backtest(poisoned, RidgeForecaster(1.0), _policies()[name]())
    k = t0 + 1 - 1000 + 1                                            # forecasts for targets 1000..t0+1
    assert np.array_equal(a.y_pred[:k], b.y_pred[:k])
    assert [t for t in a.refit_times if t <= t0] == [t for t in b.refit_times if t <= t0]
    # and the forecast for target t0+2 (origin t0+1, which saw the corruption) does differ
    assert a.y_pred[k] != b.y_pred[k]


def test_every_forecast_is_issued_one_hour_before_its_target():
    y = simulate(1, "gradual").y
    r = run_backtest(y, RidgeForecaster(1.0), PeriodicPolicy(100, 1000))
    assert np.array_equal(r.origins, r.targets - 1)
    assert np.array_equal(r.y_true, y[1000:2000])
    assert np.allclose(r.residuals, r.y_true - r.y_pred)


def test_refits_train_only_on_targets_observed_by_refit_time():
    y = simulate(2, "abrupt").y
    r = run_backtest(y, RidgeForecaster(1.0), PeriodicPolicy(100, 1000))
    for f in r.fit_log:
        assert f["last_target"] == f["time"]                         # newest training target is the hour just observed
        assert f["first_target"] == f["time"] - 199
    assert r.fit_log[0]["time"] == 999 and r.fit_log[0]["kind"] == "init"


def test_change_point_is_never_an_input():
    """The backtest API receives only y; the policies have no access to mu or the change hour."""
    import inspect
    from src import backtest, policies
    assert "mu" not in inspect.signature(backtest.run_backtest).parameters
    assert "change" not in inspect.getsource(policies).lower()

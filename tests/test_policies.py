import numpy as np
import pytest

from src import config as C
from src.backtest import run_backtest
from src.detectors import TwoSidedCUSUM
from src.models import PersistenceForecaster, RidgeForecaster
from src.policies import CUSUMPolicy, FrozenPolicy, PeriodicPolicy, periodic_refit_times
from src.simulation import simulate


@pytest.fixture(scope="module")
def series():
    return simulate(0, "abrupt").y


def test_periodic_schedule():
    assert periodic_refit_times(1000, 1999, 100) == [1099, 1199, 1299, 1399, 1499, 1599, 1699, 1799, 1899]
    assert periodic_refit_times(0, 9, 5) == [4]                     # t=9 excluded: no forecast follows


def test_frozen_never_refits_and_matches_initial_fit(series):
    r = run_backtest(series, RidgeForecaster(1.0), FrozenPolicy())
    assert r.n_refits == 0 and r.fit_log[0]["kind"] == "init" and len(r.fit_log) == 1
    assert r.fit_log[0]["first_target"] == 800 and r.fit_log[0]["last_target"] == 999
    assert np.array_equal(r.targets, np.arange(1000, 2000)) and np.array_equal(r.origins, r.targets - 1)
    assert len(r.targets) == 1000


def test_periodic_refits_after_100th_target_and_uses_only_observed_targets(series):
    fr = run_backtest(series, RidgeForecaster(1.0), FrozenPolicy())
    pe = run_backtest(series, RidgeForecaster(1.0), PeriodicPolicy(100, 1000))
    assert pe.refit_times == [1099, 1199, 1299, 1399, 1499, 1599, 1699, 1799, 1899]
    assert pe.n_refits == 9
    # identical forecasts up to and including target 1099 (the 100th test target) ...
    assert np.array_equal(fr.y_pred[:100], pe.y_pred[:100])
    # ... and (generically) different from target 1100 onward
    assert fr.y_pred[100] != pe.y_pred[100]
    for f in pe.fit_log[1:]:
        assert f["last_target"] == f["time"] and f["first_target"] == f["time"] - C.WINDOW + 1 and f["n_rows"] == C.WINDOW


def test_all_policies_score_identical_targets(series):
    rs = [run_backtest(series, RidgeForecaster(1.0), FrozenPolicy()),
          run_backtest(series, RidgeForecaster(1.0), PeriodicPolicy(100, 1000)),
          run_backtest(series, RidgeForecaster(1.0), CUSUMPolicy(TwoSidedCUSUM(0.5, 5.0, 1.0), 9)),
          run_backtest(series, PersistenceForecaster(), FrozenPolicy())]
    for r in rs[1:]:
        assert np.array_equal(r.targets, rs[0].targets) and np.array_equal(r.y_true, rs[0].y_true)
    assert np.array_equal(rs[3].y_pred, series[999:1999])          # persistence: forecast for s is y[s-1]


def test_cusum_detector_basics():
    d = TwoSidedCUSUM(k=0.5, h=5.0, scale=1.0)
    assert not any(d.update(0.0) for _ in range(1000))
    d.reset()
    # z=3, k=0.5: S+ takes values 2.5, 5.0 (not > 5), 7.5 -> alarm on the third update
    n_pos = next(i for i in range(1, 100) if d.update(3.0))
    d.reset()
    n_neg = next(i for i in range(1, 100) if d.update(-3.0))
    assert n_pos == n_neg == 3
    d.reset()
    assert d.s_plus == 0.0 and d.s_minus == 0.0
    with pytest.raises(ValueError):
        TwoSidedCUSUM(0.5, 5.0, 0.0)


def test_cusum_scale_matters():
    d1 = TwoSidedCUSUM(0.5, 5.0, 1.0); d2 = TwoSidedCUSUM(0.5, 5.0, 2.0)
    n1 = next(i for i in range(1, 100) if d1.update(2.0))
    n2 = next(i for i in range(1, 100) if d2.update(2.0))
    assert n2 > n1


def test_cusum_budget_is_hard_cap(series):
    pol = CUSUMPolicy(TwoSidedCUSUM(k=0.0, h=1e-9, scale=1.0), budget=9)   # alarms on virtually every hour
    r = run_backtest(series, RidgeForecaster(1.0), pol)
    assert r.n_refits == 9 == pol.n_refits
    assert pol.n_alarms_suppressed > 0 and pol.n_alarms == pol.n_refits + pol.n_alarms_suppressed
    assert all(1000 <= t < 1999 for t in r.refit_times) and np.all(np.diff(r.refit_times) > 0)


def test_cusum_reacts_to_abrupt_shift_and_respects_budget(series):
    pol = CUSUMPolicy(TwoSidedCUSUM(k=0.5, h=5.0, scale=1.0), budget=9)
    r = run_backtest(series, RidgeForecaster(1.0), pol)
    assert 0 < r.n_refits <= 9
    assert any(1200 <= t <= 1300 for t in r.refit_times)           # at least one refit soon after the change

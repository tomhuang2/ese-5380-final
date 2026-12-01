import numpy as np
import pytest

from src import config as C
from src.simulation import mean_path, simulate


def test_reproducible_and_seed_sensitive():
    a, b, c = simulate(3, "abrupt"), simulate(3, "abrupt"), simulate(4, "abrupt")
    assert np.array_equal(a.y, b.y) and np.array_equal(a.eps, b.eps)
    assert not np.array_equal(a.y, c.y)
    assert len(a.y) == C.N_OBS == 2000


def test_abrupt_mean_path_changes_exactly_at_1200():
    mu = mean_path("abrupt")
    assert mu[1199] == 0.0 and mu[1200] == 2.0
    assert np.all(mu[:1200] == 0.0) and np.all(mu[1200:] == 2.0)


def test_gradual_mean_path_ramp():
    mu = mean_path("gradual")
    assert mu[1199] == 0.0
    assert mu[1200] == pytest.approx(2.0 / 200)          # first departure from 0 is at hour 1200
    assert mu[1399] == pytest.approx(2.0)                # reaches 2 after 200 steps (hours 1200..1399)
    assert mu[1398] < 2.0 and np.all(mu[1400:] == 2.0)
    assert np.all(np.diff(mu[1200:1400]) > 0)            # strictly increasing on the ramp
    assert np.allclose(np.diff(mu[1200:1400]), 0.01)


def test_none_is_flat():
    assert np.all(mean_path("none") == 0.0)
    assert not simulate(0, "none").has_change


def test_conditions_share_noise_and_prechange_observations():
    a, g, n = simulate(7, "abrupt"), simulate(7, "gradual"), simulate(7, "none")
    assert np.array_equal(a.eps, g.eps) and np.array_equal(a.eps, n.eps)
    assert np.array_equal(a.y[:1200], n.y[:1200]) and np.array_equal(g.y[:1200], n.y[:1200])
    assert not np.array_equal(a.y[1200:], n.y[1200:])


def test_recursion_matches_specification():
    s = simulate(11, "gradual")
    y, mu, eps = s.y, s.mu, s.eps
    t = np.arange(1, len(y))
    lhs = y[t] - mu[t] - C.PHI * (y[t - 1] - mu[t])
    assert np.allclose(lhs, eps[t])
    assert y[0] == pytest.approx(mu[0] + eps[0] / np.sqrt(1 - C.PHI ** 2))


def test_empirical_levels_are_sane():
    ys = np.vstack([simulate(s, "abrupt").y for s in range(20)])
    assert abs(ys[:, :1200].mean()) < 0.1
    assert abs(ys[:, 1300:].mean() - 2.0) < 0.1
    # stationary variance of AR(1) = sigma^2 / (1 - phi^2) = 1.96
    assert abs(ys[:, :1200].var() - 1.96) < 0.2


def test_unknown_condition_rejected():
    with pytest.raises(ValueError):
        mean_path("sudden")

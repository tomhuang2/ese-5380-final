"""Air Quality protocol: development never reads the test period, the test run is guarded,
causal forward-fill, and the block bootstrap."""
import json

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.aq_experiment import develop, main, params_fingerprint, spans
from src.data import causal_ffill
from src.metrics import block_bootstrap

N = 9357


def _synthetic(seed=0):
    """Stand-in with the real series' length, a daily cycle, AR noise and missing runs (no data file needed)."""
    rng = np.random.default_rng(seed)
    t = np.arange(N)
    u = np.zeros(N)
    for i in range(1, N):
        u[i] = 0.7 * u[i - 1] + 40.0 * rng.standard_normal()
    y = 1000.0 + 150.0 * np.sin(2 * np.pi * t / 24) + u
    for a, b in [(100, 100), (3000, 3039), (6700, 6769), (8000, 8075)]:
        y[a: b + 1] = np.nan
    return y


def test_split_bounds_match_the_audit():
    assert C.aq_split_bounds(N) == (5613, 7484)
    assert spans(N) == ((5614, 7484), (7485, 9356))


def test_causal_ffill_uses_only_the_past():
    y = np.array([np.nan, 1.0, np.nan, np.nan, 4.0, np.nan])
    f = causal_ffill(y)
    assert np.isnan(f[0]) and list(f[1:]) == [1.0, 1.0, 1.0, 4.0, 4.0]
    for t in range(len(y)):                                  # filling a prefix == prefix of the filled series
        assert np.array_equal(causal_ffill(y[: t + 1]), f[: t + 1], equal_nan=True)


def test_development_outputs_ignore_the_test_period():
    y = _synthetic()
    poisoned = y.copy()
    poisoned[7485:] += 1e4                                   # corrupt every test hour (NaNs stay NaN)
    kw = dict(k_grid=(0.5,), h_grid=(3.0, 8.0), alpha_grid=(0.01, 1.0))
    p1, a1, g1 = develop(y, causal_ffill(y), **kw)
    p2, a2, g2 = develop(poisoned, causal_ffill(poisoned), **kw)
    assert p1 == p2
    pd.testing.assert_frame_equal(a1, a2)
    pd.testing.assert_frame_equal(g1, g2)
    assert p1["budget"] == 11 and p1["dev_span"] == [5614, 7484]
    assert g1[g1.policy.str.endswith("cusum")].n_refits.max() <= 11


def test_test_run_requires_confirmation_and_parameters(tmp_path):
    with pytest.raises(SystemExit):
        main(["test", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        main(["test", "--out", str(tmp_path), "--confirm-frozen"])


def test_test_rerun_with_changed_parameters_is_refused(tmp_path):
    params = {"alpha": 0.01, "k": 0.5, "h": 5.0}
    (tmp_path / "aq_selected_params.json").write_text(json.dumps(params))
    other = params_fingerprint(dict(params, h=8.0))
    (tmp_path / "test_run.json").write_text(json.dumps({"runs": [{"params_fingerprint": other}]}))
    with pytest.raises(SystemExit):
        main(["test", "--out", str(tmp_path), "--confirm-frozen"])


def test_fingerprint_ignores_volatile_fields():
    p = {"alpha": 0.01, "k": 0.5}
    assert params_fingerprint(p) == params_fingerprint(dict(p, created="x", versions={}, fingerprint="y"))
    assert params_fingerprint(p) != params_fingerprint(dict(p, k=1.0))


def test_block_bootstrap_interval():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(2000) + 0.5
    x[::50] = np.nan
    stat = lambda idx: np.nanmean(x[idx], axis=1)
    lo, hi = block_bootstrap(stat, len(x), 168, 2000)
    assert lo < np.nanmean(x) < hi and hi - lo < 0.3
    assert (lo, hi) == block_bootstrap(stat, len(x), 168, 2000)   # deterministic for a fixed seed

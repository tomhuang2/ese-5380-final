"""Pass-2 tests: recovery rule, censored medians, CUSUM selection, and final-seed guards."""
import json

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.experiment import build, main, select_cusum
from src.metrics import bootstrap_median_ci, recovery_hours

TARGETS = np.arange(1000, 2000)


def _rolling(below_from=None, below_until=None, hi=1.5, lo=0.5):
    r = np.full(len(TARGETS), hi)
    if below_from is not None:
        mask = TARGETS >= below_from
        if below_until is not None:
            mask &= TARGETS <= below_until
        r[mask] = lo
    return r


def test_recovery_starts_at_first_fully_post_change_window():
    # Below threshold everywhere: the old rule said 0; the search now starts at change + 49.
    assert recovery_hours(_rolling(below_from=1000), TARGETS, 1200, 1.0, 1.0, 25, 50) == 49


def test_recovery_time_and_run_length():
    assert recovery_hours(_rolling(below_from=1300), TARGETS, 1200, 1.0, 1.0, 25, 50) == 100
    # a 24-hour dip does not count; the later 25-hour run does
    r = _rolling(below_from=1300, below_until=1323)
    r[TARGETS >= 1400] = 0.5
    assert recovery_hours(r, TARGETS, 1200, 1.0, 1.0, 25, 50) == 200


def test_recovery_censored_when_no_qualifying_run():
    assert recovery_hours(_rolling(), TARGETS, 1200, 1.0, 1.0, 25, 50) is None
    assert recovery_hours(_rolling(below_from=1980), TARGETS, 1200, 1.0, 1.0, 25, 50) is None   # only 20 h left


def test_median_bootstrap_handles_censored_runs():
    med, lo, hi = bootstrap_median_ci([10.0, 20.0, 30.0, np.inf, np.inf], n_boot=500)
    assert med == 30.0 and not np.isnan(lo) and not np.isnan(hi) and lo <= med <= hi
    med, lo, hi = bootstrap_median_ci([np.inf] * 4, n_boot=100)
    assert np.isinf(med) and np.isinf(lo) and np.isinf(hi)


@pytest.mark.parametrize("argv", [
    ["select-cusum", "--seeds", "1000-1001"],
    ["select-cusum", "--seeds", "final"],
    ["select-alpha", "--seeds", "1000", "--allow-final"],               # tuning never runs on final seeds
    ["run", "--seeds", "final"],                                         # evaluation needs --allow-final
    ["run", "--seeds", "final", "--allow-final", "--k", "0.5"],          # ... and no tuned-value overrides
    ["run", "--seeds", "final", "--allow-final", "--h", "8"],
])
def test_final_seed_guards(argv):
    with pytest.raises(SystemExit):
        main(argv)


def test_cusum_build_requires_selected_parameters():
    with pytest.raises(SystemExit):
        build("cusum", dict(alpha=0.01, sigma_val=1.0))


def test_select_cusum_small_grid(tmp_path):
    params = dict(alpha=0.01, sigma_val=1.0, val_mae_mean=0.8, note="kept")
    out = select_cusum([0, 1], (0.5,), (5.0, 8.0), params, tmp_path)
    assert out["k"] == 0.5 and out["h"] in (5.0, 8.0)
    saved = json.loads((tmp_path / "selected_params.json").read_text())
    assert saved["alpha"] == 0.01 and saved["note"] == "kept" and saved["h"] == out["h"]
    assert saved["cusum_budget"] == 9 and saved["cusum_seeds"] == [0, 1]
    per_seed = pd.read_csv(tmp_path / "cusum_selection_per_seed.csv")
    assert set(per_seed.policy) == {"periodic", "cusum"}
    assert per_seed.n_refits.max() <= 9
    assert len(per_seed) == 2 * len(C.CONDITIONS) * (1 + 2)
    summ = pd.read_csv(tmp_path / "cusum_selection_summary.csv")
    top = summ[summ["rank"] == 1].iloc[0]
    assert top.h == out["h"] and top.criterion == summ[summ.policy == "cusum"].criterion.min()

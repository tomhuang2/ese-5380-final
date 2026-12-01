"""Sequential one-step-ahead backtest (the causal event loop).

For every test hour ``t`` (0-based) the order of operations is fixed:

1. A forecast for ``y[t]`` already exists; it was issued at the end of hour ``t-1``.
2. Observe ``y[t]`` and score that earlier forecast.
3. Hand the residual to the policy; if it says so, refit on the trailing window of
   the ``window`` most recently observed targets (through ``t``).
4. Issue the forecast for ``y[t+1]`` from features available at hour ``t``.

All policies are initialised identically at the end of hour ``test_start - 1`` with
one fit on the ``window`` targets ending there (the "fair test initialisation").
The series handed to any fit or feature call is physically cut at the current hour
(``y[: t + 1]``), so an indexing mistake would raise rather than leak.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import LAGS, TEST_END, TEST_START, WINDOW
from .features import features_at_origin, trailing_window


@dataclass
class BacktestResult:
    policy: str
    forecaster: str
    seed: int
    condition: str
    test_start: int
    test_end: int
    targets: np.ndarray          # scored target hours s (identical for every policy)
    origins: np.ndarray          # hour at which each forecast was issued (= s - 1)
    y_true: np.ndarray
    y_pred: np.ndarray
    residuals: np.ndarray        # y_true - y_pred
    refit_times: list = field(default_factory=list)   # hours t at which a refit happened (after scoring y[t])
    fit_log: list = field(default_factory=list)       # one dict per fit: time, first_target, last_target, kind
    policy_summary: dict = field(default_factory=dict)

    @property
    def n_refits(self) -> int:
        return len(self.refit_times)


def _fit_info(forecaster) -> dict:
    info = getattr(forecaster, "fit_info", None)
    return info() if callable(info) else {}


def run_backtest(y, forecaster, policy, *, seed: int = -1, condition: str = "",
                 test_start: int = TEST_START, test_end: int = TEST_END,
                 window: int = WINDOW, lags=LAGS, y_features=None) -> BacktestResult:
    """Run one policy over the inclusive target span ``[test_start, test_end]``.

    ``y`` holds the targets and may contain NaN (missing observations: never scored, never
    passed to a detector as a residual, a prediction-only step for a filter).  ``y_features``
    (default ``y``) is the series lag inputs are built from; it must be causal (e.g. forward-filled
    from earlier values only).  Both arrays are cut at the current hour before any use.
    """
    y = np.asarray(y, dtype=float)
    y_feat = y if y_features is None else np.asarray(y_features, dtype=float)
    if len(y_feat) != len(y):
        raise ValueError("y_features must have the same length as y")
    if not (0 <= test_start <= test_end < len(y)):
        raise ValueError("invalid test span")
    init_origin = test_start - 1

    # Common initialisation: one fit on targets [init_origin - window + 1, init_origin].
    X, Y = trailing_window(y[: init_origin + 1], init_origin, window, lags, y_feat[: init_origin + 1])
    forecaster.fit(X, Y)
    fit_log = [dict(time=init_origin, first_target=init_origin - window + 1, last_target=init_origin,
                    n_rows=len(Y), n_observed=int(np.sum(~np.isnan(Y))), kind="init", **_fit_info(forecaster))]
    pending_x = features_at_origin(y_feat[: init_origin + 1], init_origin, lags)
    pending = forecaster.predict_one(pending_x)
    pending_origin = init_origin

    targets, origins, y_pred, residuals, refit_times = [], [], [], [], []
    for t in range(test_start, test_end + 1):
        # (1) the forecast for y[t] was issued at hour t-1 and is already stored in `pending`
        assert pending_origin == t - 1
        # (2) observe y[t] and score (NaN residual if y[t] is missing)
        e = y[t] - pending
        targets.append(t); origins.append(pending_origin); y_pred.append(pending); residuals.append(e)
        if t == test_end:
            break                                   # nothing left to forecast -> no refit decision
        y_obs, f_obs = y[: t + 1], y_feat[: t + 1]  # everything known at the end of hour t
        # (3) monitor, then either refit the parameters on data through hour t or update the state
        if policy.observe(t, e):
            X, Y = trailing_window(y_obs, t, window, lags, f_obs)
            forecaster.fit(X, Y)                    # the fit window ends at target t: state is current
            refit_times.append(t)
            fit_log.append(dict(time=t, first_target=t - window + 1, last_target=t, n_rows=len(Y),
                                n_observed=int(np.sum(~np.isnan(Y))), kind="refit", **_fit_info(forecaster)))
        else:
            forecaster.update(pending_x, y_obs[t])  # state update with the realised target (no-op for ridge)
        # (4) forecast for y[t+1]
        pending_x = features_at_origin(f_obs, t, lags)
        pending = forecaster.predict_one(pending_x)
        pending_origin = t

    return BacktestResult(
        policy=policy.name, forecaster=forecaster.name, seed=seed, condition=condition,
        test_start=test_start, test_end=test_end,
        targets=np.array(targets), origins=np.array(origins), y_true=y[test_start: test_end + 1].copy(),
        y_pred=np.array(y_pred), residuals=np.array(residuals),
        refit_times=refit_times, fit_log=fit_log, policy_summary=policy.summary(),
    )

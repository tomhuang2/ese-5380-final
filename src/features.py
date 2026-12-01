"""Lagged design matrices with strict time alignment.

Convention: the **row for target** ``y[s]`` holds ``[y[s-1], y[s-2], y[s-3], y[s-24]]``
for ``LAGS = (1, 2, 3, 24)``.  Equivalently, the forecast for ``y[t+1]`` issued at
origin ``t`` (after observing ``y[t]``) uses ``[y[t], y[t-1], y[t-2], y[t-23]]``.
Nothing at or after the target index ever enters its own feature row.
"""
from __future__ import annotations

import numpy as np

from .config import LAGS


def lagged_design(y, lags=LAGS) -> np.ndarray:
    """``X[s, j] = y[s - lags[j]]``; rows with ``s < max(lags)`` are NaN (no valid history)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    X = np.full((n, len(lags)), np.nan)
    for j, lag in enumerate(lags):
        if lag < n:
            X[lag:, j] = y[: n - lag]
    return X


def features_at_origin(y, t: int, lags=LAGS) -> np.ndarray:
    """Feature vector for forecasting ``y[t+1]`` using observations ``y[0..t]`` only.

    Identical to ``lagged_design(y, lags)[t + 1]`` but never touches index ``t+1``.
    """
    if t + 1 - max(lags) < 0:
        raise ValueError(f"origin {t} has insufficient history for lags {lags}")
    if t >= len(y):
        raise ValueError(f"origin {t} is not yet observed (len(y) = {len(y)})")
    return np.array([y[t + 1 - lag] for lag in lags], dtype=float)


def design_rows(y, first_target: int, last_target: int, lags=LAGS, y_features=None):
    """Rows ``(X, Y)`` for targets ``s`` in ``[first_target, last_target]`` (inclusive).

    ``y_features`` (default ``y``) is the series lag inputs are built from; for real data it is
    the causally forward-filled series, while ``Y`` keeps NaN for missing targets.

    Uses only ``y[0 .. last_target]``: the array is cut at ``last_target`` before any
    feature is built, so no later observation can leak in even by mistake.
    """
    if first_target - max(lags) < 0:
        raise ValueError(f"first_target {first_target} lacks history for lags {lags}")
    if last_target < first_target:
        raise ValueError("last_target must be >= first_target")
    if last_target >= len(y):
        raise ValueError(f"last_target {last_target} is not yet observed (len(y) = {len(y)})")
    y_obs = np.asarray(y, dtype=float)[: last_target + 1]          # hard causal cut
    f_obs = y_obs if y_features is None else np.asarray(y_features, dtype=float)[: last_target + 1]
    X = lagged_design(f_obs, lags)[first_target: last_target + 1]
    Y = y_obs[first_target: last_target + 1]                       # may contain NaN (missing targets)
    if np.isnan(X).any():
        raise AssertionError("design matrix contains NaN rows; alignment bug")
    return X, Y


def trailing_window(y, end: int, window: int, lags=LAGS, y_features=None):
    """Rows for the ``window`` most recent target hours ending at (and including) ``end``."""
    return design_rows(y, end - window + 1, end, lags, y_features)

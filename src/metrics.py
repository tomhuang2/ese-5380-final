"""Metrics and seed-level uncertainty summaries."""
from __future__ import annotations

import numpy as np

from .config import ROLLING_HOURS


def mae(residuals) -> float:
    """Mean absolute error over observed cases (NaN residual = missing target, not scored)."""
    residuals = np.asarray(residuals, dtype=float)
    ok = ~np.isnan(residuals)
    return float(np.mean(np.abs(residuals[ok]))) if ok.any() else float("nan")


def segment_mae(targets, residuals, first: int, last: int):
    """MAE over scored targets with ``first <= s <= last``; returns (mae, n_scored_cases)."""
    targets = np.asarray(targets)
    residuals = np.asarray(residuals, dtype=float)
    mask = (targets >= first) & (targets <= last) & ~np.isnan(residuals)
    n = int(mask.sum())
    return (mae(residuals[mask]) if n else float("nan")), n


def rolling_mae(residuals, window: int = ROLLING_HOURS, min_frac: float = 0.5) -> np.ndarray:
    """Trailing rolling MAE: out[i] = mean |e| over the observed residuals at positions i-window+1 .. i.

    NaN before ``window`` positions of history, or when fewer than ``min_frac * window`` residuals
    in the window are observed.  With no missing residuals this is the plain trailing mean.
    """
    abs_e = np.abs(np.asarray(residuals, dtype=float))
    ok = ~np.isnan(abs_e)
    out = np.full(len(abs_e), np.nan)
    if len(abs_e) >= window:
        c = np.concatenate([[0.0], np.cumsum(np.where(ok, abs_e, 0.0))])
        cnt = np.concatenate([[0], np.cumsum(ok)])
        n = cnt[window:] - cnt[:-window]
        with np.errstate(invalid="ignore", divide="ignore"):
            vals = (c[window:] - c[:-window]) / n
        out[window - 1:] = np.where(n >= min_frac * window, vals, np.nan)
    return out


def recovery_hours(rolling, targets, change_index: int, threshold: float,
                   factor: float = 1.2, consecutive: int = 25, window: int = ROLLING_HOURS):
    """Recovery rule: hours after ``change_index`` at which the trailing rolling MAE begins a run of
    ``consecutive`` hours that all stay below ``factor * threshold``.

    The search starts at the first target whose trailing ``window``-hour window lies entirely after
    the change, ``change_index + window - 1``.  (Pass-1 code started at ``change_index`` itself, where
    the window still holds mostly pre-change errors, so every policy "recovered" at hour 0.)  The
    result is therefore >= ``window - 1``.  Returns None if no qualifying run starts before the series
    ends (censored).  ``threshold`` must come from validation data, never from test data.
    """
    rolling = np.asarray(rolling, dtype=float)
    targets = np.asarray(targets)
    below = rolling < factor * threshold
    idx = np.where(targets >= change_index + window - 1)[0]
    for i in idx:
        block = below[i: i + consecutive]
        if len(block) == consecutive and block.all():
            return int(targets[i] - change_index)
    return None


def bootstrap_median_ci(values, n_boot: int = 10_000, seed: int = 20261109, level: float = 0.95):
    """Percentile bootstrap of the median over seeds; ``values`` may contain +inf for censored runs.
    Quantiles use ``inverted_cdf`` (no interpolation), so infinities never produce NaN.
    Returns (median, lo, hi); any of them can be +inf."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    meds = np.quantile(values[idx], 0.5, axis=1, method="inverted_cdf")
    lo, hi = np.quantile(meds, [(1 - level) / 2, 1 - (1 - level) / 2], method="inverted_cdf")
    return float(np.quantile(values, 0.5, method="inverted_cdf")), float(lo), float(hi)


def bootstrap_mean_ci(values, n_boot: int = 10_000, seed: int = 20261109, level: float = 0.95):
    """Percentile bootstrap over independent units (seeds).  Returns (mean, lo, hi)."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(values.mean()), float(lo), float(hi)


def block_bootstrap(stat, n: int, block: int, n_boot: int = 10_000, seed: int = 20261109,
                    level: float = 0.95, chunk: int = 1_000):
    """Circular moving-block bootstrap interval for a statistic of one time-ordered series.

    ``stat(idx)`` receives an ``(m, n)`` integer array of resampled positions (whole blocks of
    ``block`` consecutive hours, wrapping at the end) and returns ``m`` statistic values.  Blocks
    keep the hour-to-hour dependence that a naive per-hour bootstrap would ignore.  Missing hours
    are simply NaN in the caller's arrays (use NaN-aware statistics).  Returns (lo, hi).
    """
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block)
    offs = np.arange(block)
    vals, done = [], 0
    while done < n_boot:
        m = min(chunk, n_boot - done)
        starts = rng.integers(0, n, size=(m, n_blocks))
        idx = ((starts[:, :, None] + offs) % n).reshape(m, -1)[:, :n]
        vals.append(np.asarray(stat(idx), dtype=float))
        done += m
    vals = np.concatenate(vals)
    lo, hi = np.nanquantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def bootstrap_curve_ci(matrix, n_boot: int = 2_000, seed: int = 20261109, level: float = 0.95):
    """Column-wise bootstrap of a (n_seeds, n_hours) matrix.  Returns (mean, lo, hi) arrays."""
    M = np.asarray(matrix, dtype=float)
    n = M.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    valid = ~np.isnan(M).all(axis=0)
    mean = np.full(M.shape[1], np.nan)
    mean[valid] = np.nanmean(M[:, valid], axis=0)
    lo = np.full(M.shape[1], np.nan)
    hi = np.full(M.shape[1], np.nan)
    for c in range(M.shape[1]):
        col = M[:, c]
        if np.isnan(col).all():
            continue
        boots = np.nanmean(col[idx], axis=1)
        lo[c], hi[c] = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return mean, lo, hi

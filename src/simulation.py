"""Seeded AR(1) simulator with known regime changes (0-based indexing).

Observation ``y[t]`` is the value for hour ``t``, ``t = 0 .. N_OBS-1``::

    y[t] = mu[t] + PHI * (y[t-1] - mu[t]) + eps[t],   eps[t] ~ N(0, SIGMA^2) i.i.d.

Regime mean ``mu[t]`` by condition (``c = CHANGE_INDEX = 1200``, ``S = SHIFT_SIZE = 2``,
``R = RAMP_LENGTH = 200``):

* ``abrupt``  : mu[t] = 0 for t < c;  mu[t] = S for t >= c.
* ``gradual`` : mu[t] = 0 for t < c;  mu[c + j] = S * (j + 1) / R for j = 0 .. R-1,
                so the mean first departs from 0 at t = c (mu[1200] = 0.01) and
                equals S from t = c + R - 1 = 1399 onward.
* ``none``    : mu[t] = 0 throughout (control for unnecessary refits).

Initial value: ``y[0] = mu[0] + eps[0] / sqrt(1 - PHI^2)`` (a draw from the
stationary distribution of the initial regime).  The 500-hour initial training
segment makes this choice immaterial; it is stated so the generator is fully
specified.

The same seed produces the same noise sequence in every condition, so the three
conditions share identical observations for ``t < CHANGE_INDEX`` (common random
numbers across conditions as well as across policies).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import CHANGE_INDEX, CONDITIONS, N_OBS, PHI, RAMP_LENGTH, SHIFT_SIZE, SIGMA


def mean_path(condition: str, n_obs: int = N_OBS, change_index: int = CHANGE_INDEX,
              shift: float = SHIFT_SIZE, ramp_length: int = RAMP_LENGTH) -> np.ndarray:
    """Return the regime mean ``mu[t]`` for ``t = 0 .. n_obs-1``."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; expected one of {CONDITIONS}")
    t = np.arange(n_obs)
    if condition == "abrupt":
        return np.where(t >= change_index, shift, 0.0)
    if condition == "gradual":
        steps = np.clip(t - change_index + 1, 0, ramp_length)   # 0 before c, 1 at c, ..., R at c+R-1
        return shift * steps / ramp_length
    return np.zeros(n_obs)


@dataclass(frozen=True)
class SimulatedSeries:
    y: np.ndarray            # observations, length n_obs
    mu: np.ndarray           # true regime mean, length n_obs (evaluation only - never used by policies)
    eps: np.ndarray          # innovations (exposed for unit tests)
    seed: int
    condition: str
    change_index: int        # nominal change hour used for evaluation windows (also for "none")
    has_change: bool


def simulate(seed: int, condition: str, n_obs: int = N_OBS, phi: float = PHI, sigma: float = SIGMA,
             change_index: int = CHANGE_INDEX, shift: float = SHIFT_SIZE,
             ramp_length: int = RAMP_LENGTH) -> SimulatedSeries:
    """Generate one seeded series.  Identical inputs always give identical output."""
    rng = np.random.default_rng(seed)
    eps = sigma * rng.standard_normal(n_obs)
    mu = mean_path(condition, n_obs, change_index, shift, ramp_length)
    y = np.empty(n_obs)
    y[0] = mu[0] + eps[0] / np.sqrt(1.0 - phi ** 2)
    for t in range(1, n_obs):
        y[t] = mu[t] + phi * (y[t - 1] - mu[t]) + eps[t]
    return SimulatedSeries(y=y, mu=mu, eps=eps, seed=int(seed), condition=condition,
                           change_index=change_index, has_change=(condition != "none"))

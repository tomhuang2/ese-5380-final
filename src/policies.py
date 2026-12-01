"""Retraining policies.  A policy answers one question after target ``y[t]`` has been
observed and scored: *refit now, using data through hour t?*

``observe(t, residual) -> bool`` is called exactly once per scored test hour except
the last one (no further forecast exists, so no decision is possible).  A policy that
returns True counts that as one refit; ``backtest.run_backtest`` always honours it.
"""
from __future__ import annotations

from .detectors import TwoSidedCUSUM


def periodic_refit_times(test_start: int, test_end: int, every: int) -> list[int]:
    """Hours at which the periodic policy refits within the inclusive span
    ``[test_start, test_end]``: after scoring the ``every``-th, ``2*every``-th, ...
    test target, excluding ``test_end`` itself (no forecast follows it)."""
    return [t for t in range(test_start, test_end) if (t - test_start + 1) % every == 0]


class FrozenPolicy:
    name = "frozen"

    def __init__(self):
        self.n_refits = 0

    def observe(self, t: int, residual: float) -> bool:
        return False

    def summary(self) -> dict:
        return {}


class PeriodicPolicy:
    name = "periodic"

    def __init__(self, every: int, test_start: int):
        if every <= 0:
            raise ValueError("every must be positive")
        self.every = int(every)
        self.test_start = int(test_start)
        self.n_refits = 0

    def observe(self, t: int, residual: float) -> bool:
        refit = (t - self.test_start + 1) % self.every == 0
        if refit:
            self.n_refits += 1
        return refit

    def summary(self) -> dict:
        return {}


class CUSUMPolicy:
    """Refit when the detector alarms, at most ``budget`` times; reset the detector
    after every alarm (whether or not a refit was granted)."""

    name = "cusum"

    def __init__(self, detector: TwoSidedCUSUM, budget: int):
        if budget < 0:
            raise ValueError("budget must be >= 0")
        self.detector = detector
        self.budget = int(budget)
        self.n_refits = 0
        self.n_alarms = 0
        self.n_alarms_suppressed = 0

    def observe(self, t: int, residual: float) -> bool:
        if residual != residual:                    # NaN: the target is missing -> no evidence, no update
            return False
        if not self.detector.update(residual):
            return False
        self.n_alarms += 1
        self.detector.reset()
        if self.n_refits >= self.budget:
            self.n_alarms_suppressed += 1
            return False
        self.n_refits += 1
        return True

    def summary(self) -> dict:
        return {"budget": self.budget, "n_alarms": self.n_alarms,
                "n_alarms_suppressed": self.n_alarms_suppressed,
                "k": self.detector.k, "h": self.detector.h, "scale": self.detector.scale}

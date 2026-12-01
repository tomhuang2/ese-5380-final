"""Two-sided CUSUM on standardised one-step residuals (the project's one new method).

With ``z[t] = e[t] / scale``::

    S_plus[t]  = max(0, S_plus[t-1]  + z[t] - k)
    S_minus[t] = max(0, S_minus[t-1] - z[t] - k)

An alarm is raised when either statistic exceeds ``h``.  ``scale`` must come from
chronological validation residuals, never from test residuals.
"""
from __future__ import annotations


class TwoSidedCUSUM:
    def __init__(self, k: float, h: float, scale: float):
        if k < 0:
            raise ValueError("k must be >= 0")
        if h <= 0:
            raise ValueError("h must be > 0")
        if not scale > 0:
            raise ValueError("scale must be > 0")
        self.k = float(k)
        self.h = float(h)
        self.scale = float(scale)
        self.reset()

    def reset(self) -> None:
        self.s_plus = 0.0
        self.s_minus = 0.0

    def update(self, residual: float) -> bool:
        """Consume one realised residual; return True if an alarm is raised."""
        z = float(residual) / self.scale
        self.s_plus = max(0.0, self.s_plus + z - self.k)
        self.s_minus = max(0.0, self.s_minus - z - self.k)
        return (self.s_plus > self.h) or (self.s_minus > self.h)

"""The advanced model: a local-level dynamic regression estimated with a Kalman filter (Ch. 5-6).

Model, for target hour s::

    y[s]     = level[s] + beta' x[s] + eps[s],     eps[s] ~ N(0, sigma2)
    level[s] = level[s-1] + eta[s],                eta[s] ~ N(0, lam * sigma2)

``x[s]`` holds the same lag inputs as the ridge baseline, ``y[s-1], y[s-2], y[s-3], y[s-24]``,
all known at the forecast origin ``s-1``.  With ``lam = 0`` the level is a constant intercept
and the model is the baseline's static lag regression (without the ridge penalty).  With
``lam > 0`` the filter moves the intercept after every observation, so the forecaster can
follow a level change without refitting.

Two kinds of update (Ch. 7, "state update versus parameter refit"):

* ``fit(X, Y)`` learns the parameters ``(beta, sigma2, lam)`` on a training window and sets the
  level state to its filtered value at the window's last target.
* ``update(x, y)`` runs one Kalman step on the level only, with the parameters held fixed.
  A missing ``y`` is a prediction-only step (the level variance grows by ``lam``).

Fitting details.  The window is standardised with its own mean and SD (training-window-only
preprocessing; inverted for forecasts).  For each ``lam`` on a fixed grid, an augmented filter
with state ``[level, beta]`` (beta constant) evaluates the Gaussian log-likelihood with
``sigma2`` concentrated out.  The filter starts from an approximately diffuse prior
(``P0 = kappa * I``) and the first ``1 + len(beta)`` innovations are left out of the
likelihood.  The ``lam`` with the highest likelihood is kept (ties -> smaller ``lam``);
``beta`` and the level are the filtered estimates at the window end.  All variances inside
the filter are expressed in units of ``sigma2``.
"""
from __future__ import annotations

import numpy as np

LAMBDA_GRID = (0.0, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)
KAPPA = 1e6


def filter_loglik_grid(X, Y, lambdas, kappa: float = KAPPA):
    """Augmented Kalman filter over rows of (X, Y) for every ``lam`` in ``lambdas`` at once.

    ``Y`` may contain NaN (prediction-only step).  Returns a dict with, per ``lam``: the
    concentrated log-likelihood, sigma2 estimate, the filtered state at the end and its
    covariance (in sigma2 units), and the number of innovations used.
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    lam = np.asarray(lambdas, float)
    G, (n, k) = len(lam), X.shape
    d = k + 1
    a = np.zeros((G, d))
    P = np.tile(kappa * np.eye(d), (G, 1, 1))
    sum_logF = np.zeros(G)
    sum_v2F = np.zeros(G)
    n_seen = n_used = 0
    for i in range(n):
        if i > 0:
            P[:, 0, 0] += lam                          # level random walk: one hour passes
        if np.isnan(Y[i]):
            continue
        z = np.concatenate(([1.0], X[i]))
        Pz = P @ z                                      # (G, d)
        F = Pz @ z + 1.0                                # innovation variance / sigma2
        v = Y[i] - a @ z                                # innovation
        K = Pz / F[:, None]                             # Kalman gain
        a = a + K * v[:, None]
        P = P - K[:, :, None] * Pz[:, None, :]          # P - Pz Pz' / F  (symmetric)
        n_seen += 1
        if n_seen > d:                                  # skip the diffuse start-up innovations
            sum_logF += np.log(F)
            sum_v2F += v * v / F
            n_used += 1
    if n_used < 2:
        raise ValueError("too few observed targets to fit the state-space model")
    sigma2 = sum_v2F / n_used
    loglik = -0.5 * sum_logF - 0.5 * n_used * np.log(sigma2) - 0.5 * n_used * (1.0 + np.log(2 * np.pi))
    return dict(loglik=loglik, sigma2=sigma2, a=a, P=P, n_used=n_used)


class StateSpaceForecaster:
    """Local-level dynamic regression with fixed parameters between fits (see module docstring)."""

    name = "statespace"

    def __init__(self, lambda_grid=LAMBDA_GRID, kappa: float = KAPPA):
        self.lambda_grid = tuple(float(v) for v in lambda_grid)
        if any(v < 0 for v in self.lambda_grid):
            raise ValueError("lambda values must be >= 0")
        self.kappa = float(kappa)
        self.n_fits_ = 0
        self.beta = None

    # ------------------------------------------------------------------ parameter learning
    def fit(self, X, Y):
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        obs = ~np.isnan(Y)
        if np.isnan(X).any():
            raise ValueError("inputs contain NaN; use causally forward-filled lags")
        self.m = float(Y[obs].mean())
        s = float(Y[obs].std(ddof=1))
        self.s = s if s > 0 else 1.0
        out = filter_loglik_grid((X - self.m) / self.s, (Y - self.m) / self.s, self.lambda_grid, self.kappa)
        best = int(np.argmax(out["loglik"]))           # first maximum -> smallest lam on ties
        self.lam = self.lambda_grid[best]
        self.sigma2 = float(out["sigma2"][best])        # in standardised units
        self.level = float(out["a"][best, 0])
        self.beta = out["a"][best, 1:].copy()
        self.P = float(out["P"][best, 0, 0])            # level variance, in sigma2 units
        self.loglik_ = out["loglik"].copy()
        self.n_fits_ += 1
        return self

    def fit_info(self) -> dict:
        return {"lam": self.lam}

    # ------------------------------------------------------------------ state update and forecast
    def update(self, x, y) -> None:
        """One Kalman step on the level after target ``y`` (with inputs ``x``) is observed."""
        self.P += self.lam                              # predict: level[s|s-1] = level[s-1|s-1]
        if y is None or np.isnan(y):
            return                                      # missing target: prediction-only step
        xs = (np.asarray(x, float) - self.m) / self.s
        ys = (float(y) - self.m) / self.s
        F = self.P + 1.0
        v = ys - (self.level + xs @ self.beta)
        K = self.P / F
        self.level += K * v
        self.P = self.P * (1.0 - K)

    def predict_one(self, x) -> float:
        if self.beta is None:
            raise RuntimeError("forecaster has not been fitted")
        xs = (np.asarray(x, float) - self.m) / self.s
        return float(self.m + self.s * (self.level + xs @ self.beta))

    def fresh(self) -> "StateSpaceForecaster":
        return StateSpaceForecaster(self.lambda_grid, self.kappa)

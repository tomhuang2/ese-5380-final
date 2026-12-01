"""The baseline forecaster (ridge regression on lag features) and naive references.

Every forecaster exposes ``fit(X, Y)``, ``update(x, y)`` and ``predict_one(x)``.  ``update`` is
called after each observed target that did not trigger a refit; it is a no-op for these
models (their parameters change only at fits) and a Kalman step for the state-space model.
Rows whose target is missing (NaN) are dropped before a ridge fit.

No feature scaling is applied: all features are lags of the same series in the same units,
so the ridge penalty already treats them symmetrically; scikit-learn centres X and y
internally so the intercept is not penalised.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge


class RidgeForecaster:
    """Lag-based ridge autoregression with intercept.  ``alpha`` is the L2 penalty."""

    name = "ridge"

    def __init__(self, alpha: float):
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        self.alpha = float(alpha)
        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.n_fits_ = 0

    def fit(self, X, Y):
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        obs = ~np.isnan(Y)
        model = Ridge(alpha=self.alpha, fit_intercept=True).fit(X[obs], Y[obs])
        self.coef_ = np.asarray(model.coef_, dtype=float).copy()
        self.intercept_ = float(model.intercept_)
        self.n_fits_ += 1
        return self

    def update(self, x, y) -> None:
        """Parameters change only at fits."""

    def predict_one(self, x) -> float:
        if self.coef_ is None:
            raise RuntimeError("forecaster has not been fitted")
        return float(self.intercept_ + np.dot(np.asarray(x, float), self.coef_))

    def predict(self, X) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("forecaster has not been fitted")
        return self.intercept_ + np.asarray(X, float) @ self.coef_

    def fresh(self) -> "RidgeForecaster":
        return RidgeForecaster(self.alpha)


class PersistenceForecaster:
    """Naive reference: forecast for ``y[t+1]`` is ``y[t]`` (the lag-1 feature).  ``fit`` is a no-op."""

    name = "persistence"
    n_fits_ = 0

    def __init__(self, lag1_index: int = 0):
        self.lag1_index = lag1_index

    def fit(self, X, Y):
        return self

    def update(self, x, y) -> None:
        """Nothing to update."""

    def predict_one(self, x) -> float:
        return float(x[self.lag1_index])

    def predict(self, X) -> np.ndarray:
        return np.asarray(X, float)[:, self.lag1_index]

    def fresh(self) -> "PersistenceForecaster":
        return PersistenceForecaster(self.lag1_index)


class SeasonalNaiveForecaster(PersistenceForecaster):
    """Naive daily reference: forecast for ``y[t+1]`` is ``y[t+1-24]`` (the lag-24 feature)."""

    name = "seasonal_naive"

    def __init__(self, lag24_index: int = 3):
        super().__init__(lag24_index)

    def fresh(self) -> "SeasonalNaiveForecaster":
        return SeasonalNaiveForecaster(self.lag1_index)

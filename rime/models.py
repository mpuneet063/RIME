"""Models for interval thickness change. All share fit(train_df) / predict(df).

Tiers:
  no_lwc : met only (wind, temperature, RH, pressure, solar). Physics uses an RH-based
           LWC proxy. This is the common case: most turbines have no icing sensor.
  lwc    : met + measured effective LWC from the icing sensor.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import RAW_LWC, RAW_MET, RH0_GRID

SEED = 0


class Persistence:
    name = "persistence"

    def fit(self, df):
        return self

    def predict(self, df):
        return np.zeros(len(df))


class Physics:
    """Makkonen accretion with one fitted scale: dthk = k * sum(increment).

    `col` names the per-interval physics sum. With proxy=True the RH threshold of
    the LWC proxy is also chosen on the training data (grid search)."""

    def __init__(self, col="phys_mack", proxy=False):
        self.col, self.proxy = col, proxy

    @staticmethod
    def _fit_k(x, y):
        den = float(np.dot(x, x))
        return max(0.0, float(np.dot(x, y)) / den) if den > 0 else 0.0

    def fit(self, df):
        y = df["dthk"].to_numpy()
        cands = [f"phys_proxy_{r:g}" for r in RH0_GRID] if self.proxy else [self.col]
        best = None
        for c in cands:
            x = df[c].to_numpy()
            k = self._fit_k(x, y)
            sse = float(np.sum((y - k * x) ** 2))
            if best is None or sse < best[0]:
                best = (sse, c, k)
        _, self.col_, self.k_ = best
        return self

    def predict(self, df):
        return self.k_ * df[self.col_].to_numpy()


class Linear:
    """Data-driven linear baseline: standardised ridge regression, alpha by CV."""

    def __init__(self, features):
        self.features = list(features)

    def fit(self, df):
        self.m_ = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
        self.m_.fit(df[self.features], df["dthk"])
        return self

    def predict(self, df):
        return self.m_.predict(df[self.features])


def _gbm(max_iter=300, depth=3):
    return HistGradientBoostingRegressor(
        max_iter=max_iter, max_depth=depth, learning_rate=0.05,
        min_samples_leaf=40, l2_regularization=1.0, random_state=SEED)


class GBM:
    """Pure data-driven: gradient boosting on raw interval summaries."""

    def __init__(self, features):
        self.features = list(features)

    def fit(self, df):
        self.m_ = _gbm().fit(df[self.features], df["dthk"])
        return self

    def predict(self, df):
        return self.m_.predict(df[self.features])


class GBMPhysFeature:
    """Physics-informed features: the fitted physics prediction is an extra input."""

    def __init__(self, features, physics: Physics):
        self.features, self.physics = list(features), physics

    def _X(self, df):
        X = df[self.features].copy()
        X["phys_pred"] = self.physics.predict(df)
        return X

    def fit(self, df):
        self.physics.fit(df)
        self.m_ = _gbm().fit(self._X(df), df["dthk"])
        return self

    def predict(self, df):
        return self.m_.predict(self._X(df))


class Hybrid:
    """Physics backbone + a small, shrunk GBM that only learns the residual."""

    def __init__(self, features, physics: Physics):
        self.features, self.physics = list(features), physics

    def _X(self, df):
        X = df[self.features].copy()
        X["phys_pred"] = self.physics.predict(df)
        return X

    def fit(self, df):
        self.physics.fit(df)
        resid = df["dthk"].to_numpy() - self.physics.predict(df)
        self.m_ = _gbm(max_iter=150, depth=2).fit(self._X(df), resid)
        return self

    def predict(self, df):
        return self.physics.predict(df) + self.m_.predict(self._X(df))


def make_models(tier: str) -> dict:
    """Fresh, unfitted models for a tier."""
    if tier == "no_lwc":
        feats = RAW_MET
        phys = lambda: Physics(proxy=True)  # noqa: E731
        out = {"persistence": Persistence(), "physics": phys()}
    elif tier == "lwc":
        feats = RAW_MET + RAW_LWC
        phys = lambda: Physics("phys_mack")  # noqa: E731
        out = {"persistence": Persistence(), "physics": phys(),
               "physics_constrho": Physics("phys_const")}
    else:
        raise ValueError(tier)
    out["linear"] = Linear(feats)
    out["gbm"] = GBM(feats)
    out["gbm_physfeat"] = GBMPhysFeature(feats, phys())
    out["hybrid"] = Hybrid(feats, phys())
    return out

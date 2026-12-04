"""Model definition, label-error filtering, splits and metrics.

The final model predicts log(posted_rate) in two parts:

1. A linear offset ``b_t * years_since_origin + b_m * log(market_index)``. Exploration showed
   rates drift up ~7%/year and move with the market index (elasticity ~0.14). Trees cannot
   extrapolate a trend past the last training date, and the final set (Nov-Dec) lies
   entirely after it, so these two effects are fitted linearly by OLS (with distance,
   equipment and quarter-end controls so the coefficients are not confounded).
2. A LightGBM model on the remainder, using every feature in ``features.FEATURES``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .config import OUTLIER_LOG_RATIO, SEED
from .features import CATEGORICAL, FEATURES

LGB_PARAMS = dict(
    # Squared error on log(rate). Huber was tried and was slightly worse on the backtest once
    # label errors are filtered (2.62% vs 2.58% mean MAPE).
    objective="regression",
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_estimators=1500,
    random_state=SEED,
    verbose=-1,
)


def make_lgbm(**overrides) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(**{**LGB_PARAMS, **overrides})


def fit_lgbm(X: pd.DataFrame, target, features=FEATURES, **overrides) -> lgb.LGBMRegressor:
    model = make_lgbm(**overrides)
    model.fit(X[features], target, categorical_feature=[c for c in CATEGORICAL if c in features])
    return model


def flag_label_outliers(X: pd.DataFrame, log_y: pd.Series, n_splits: int = 5) -> pd.Series:
    """Flag rows whose label disagrees with an out-of-fold prediction by > OUTLIER_LOG_RATIO.

    Only the rows passed in are used, so calling it on a training split never sees test
    labels. ``years_since_origin`` is included so shuffled folds can follow the time trend.
    """
    features = FEATURES + ["years_since_origin"]
    oof = np.zeros(len(X))
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for fit_idx, oof_idx in folds.split(X):
        model = fit_lgbm(X.iloc[fit_idx], log_y.iloc[fit_idx], features, n_estimators=400, learning_rate=0.08)
        oof[oof_idx] = model.predict(X.iloc[oof_idx][features])
    return pd.Series(np.abs(log_y.to_numpy() - oof) > OUTLIER_LOG_RATIO, index=X.index, name="label_outlier")


def _offset_design(X: pd.DataFrame) -> np.ndarray:
    ld = X["log_distance"]
    return np.column_stack(
        [
            np.ones(len(X)),
            X["years_since_origin"],
            X["log_market_index"],
            ld,
            ld**2,
            X["equipment_code"].eq(1),
            X["equipment_code"].eq(2),
            np.clip(18 - X["days_to_quarter_end"], 0, None),
        ]
    ).astype(float)


@dataclass
class FreightRateModel:
    """Label-error filter + linear trend/market offset + LightGBM on log(rate)."""

    clean_labels: bool = True
    use_offset: bool = True
    lgb_overrides: dict = field(default_factory=dict)

    trend_coef: float = 0.0
    market_coef: float = 0.0
    booster: lgb.LGBMRegressor | None = None
    n_label_outliers: int = 0

    def offset(self, X: pd.DataFrame) -> np.ndarray:
        return (self.trend_coef * X["years_since_origin"] + self.market_coef * X["log_market_index"]).to_numpy()

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FreightRateModel":
        log_y = np.log(y)
        keep = pd.Series(True, index=X.index)
        if self.clean_labels:
            keep = ~flag_label_outliers(X, log_y)
        self.n_label_outliers = int((~keep).sum())
        Xk, yk = X[keep], log_y[keep]
        if self.use_offset:
            coefs = np.linalg.lstsq(_offset_design(Xk), yk.to_numpy(), rcond=None)[0]
            self.trend_coef, self.market_coef = float(coefs[1]), float(coefs[2])
        self.booster = fit_lgbm(Xk, yk - self.offset(Xk), **self.lgb_overrides)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.booster.predict(X[FEATURES]) + self.offset(X))


# --------------------------------------------------------------------------- metrics
def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    ape = np.abs(err) / y_true
    return {
        "n": int(len(y_true)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mape": float(np.mean(ape) * 100),
        "median_ape": float(np.median(ape) * 100),
        "bias_pct": float(np.mean(np.log(y_pred / y_true)) * 100),
        "r2": float(1 - np.sum(err**2) / np.sum((y_true - y_true.mean()) ** 2)),
    }


# --------------------------------------------------------------------------- splits
@dataclass
class TimeSplit:
    name: str
    train_end: str  # inclusive
    test_start: str
    test_end: str  # inclusive

    def masks(self, dates: pd.Series):
        train = dates <= pd.Timestamp(self.train_end)
        test = (dates >= pd.Timestamp(self.test_start)) & (dates <= pd.Timestamp(self.test_end))
        return train, test


# The final set is the two months after the development data, so every split trains on
# everything before a cutoff and tests on the following two months.
PRIMARY_SPLIT = TimeSplit("Holdout: train Jan-Aug, test Sep-Oct", "2025-08-31", "2025-09-01", "2025-10-31")
BACKTEST_SPLITS = [
    TimeSplit("Fold 1: train Jan-Feb, test Mar-Apr", "2025-02-28", "2025-03-01", "2025-04-30"),
    TimeSplit("Fold 2: train Jan-Apr, test May-Jun", "2025-04-30", "2025-05-01", "2025-06-30"),
    TimeSplit("Fold 3: train Jan-Jun, test Jul-Aug", "2025-06-30", "2025-07-01", "2025-08-31"),
    PRIMARY_SPLIT,
]

"""Validate candidate models with time-based splits, then fit the final model on all data.

Outputs
  artifacts/metrics.json        every validation result quoted in the report
  artifacts/model.pkl           final model trained on all of train_test.csv
  reports/figures/*.png         validation figures for the report
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from freight_rate.config import ARTIFACT_DIR, FIGURE_DIR, SEED, TRAIN_PATH
from freight_rate.data import clean, load_csv
from freight_rate.features import FEATURES, build_features
from freight_rate.modeling import (
    BACKTEST_SPLITS,
    PRIMARY_SPLIT,
    FreightRateModel,
    flag_label_outliers,
    regression_metrics,
)

COLOR = "#064A56"


# --------------------------------------------------------------------------- comparison models
class EquipmentRatePerMile:
    """Baseline: median rate-per-mile for the equipment type times distance."""

    def fit(self, X, y):
        rpm = y / X["distance"]
        self.rpm = rpm.groupby(X["equipment_code"]).median()
        return self

    def predict(self, X):
        return X["equipment_code"].map(self.rpm).to_numpy() * X["distance"].to_numpy()


class LinearLogModel:
    """Linear regression on log(rate) with hand-built terms (label errors removed)."""

    def design(self, X):
        ld = X["log_distance"]
        weight = X["weight"].fillna(self.weight_fill)
        return np.column_stack([
            ld, ld**2, ld**3,
            X["equipment_code"].eq(1), X["equipment_code"].eq(2),
            weight / 1e4, X["years_since_origin"], X["log_market_index"],
            X["quote_signal"], np.clip(18 - X["days_to_quarter_end"], 0, None),
        ]).astype(float)

    def fit(self, X, y):
        keep = ~flag_label_outliers(X, np.log(y))
        self.weight_fill = X["weight"].median()
        self.model = LinearRegression().fit(self.design(X[keep]), np.log(y[keep]))
        return self

    def predict(self, X):
        return np.exp(self.model.predict(self.design(X)))


CANDIDATES = {
    "Baseline: equipment $/mile x distance": lambda: EquipmentRatePerMile(),
    "Linear regression on log(rate)": lambda: LinearLogModel(),
    "LightGBM, raw labels": lambda: FreightRateModel(clean_labels=False, use_offset=False),
    "LightGBM, label errors removed": lambda: FreightRateModel(clean_labels=True, use_offset=False),
    "Final: LightGBM + trend/market offset": lambda: FreightRateModel(),
}
FINAL = "Final: LightGBM + trend/market offset"


def evaluate(model, X, y, test_mask, label_error):
    pred = model.predict(X[test_mask])
    clean_rows = ~label_error[test_mask].to_numpy()
    return pred, {
        "all_rows": regression_metrics(y[test_mask], pred),
        "excluding_label_errors": regression_metrics(y[test_mask][clean_rows], pred[clean_rows]),
    }


def main() -> None:
    start = time.time()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    train = clean(load_csv(TRAIN_PATH))
    X = build_features(train)
    y = train["posted_rate"]
    dates = train["date"]
    # Used only to report metrics with and without label errors in the test months.
    # Each model's own training filter runs on its training rows only.
    label_error = flag_label_outliers(X, np.log(y))
    metrics: dict = {"label_errors_flagged": int(label_error.sum())}

    # ---- 1. Rolling-origin backtest for every candidate
    backtest: dict = {}
    holdout_pred = None
    for split in BACKTEST_SPLITS:
        tr_mask, te_mask = split.masks(dates)
        backtest[split.name] = {"train_rows": int(tr_mask.sum()), "test_rows": int(te_mask.sum()), "models": {}}
        for name, factory in CANDIDATES.items():
            model = factory().fit(X[tr_mask], y[tr_mask])
            pred, result = evaluate(model, X, y, te_mask, label_error)
            backtest[split.name]["models"][name] = result
            if split is PRIMARY_SPLIT and name == FINAL:
                holdout_pred = pd.Series(pred, index=X.index[te_mask])
            print(f"{split.name:40s} {name:40s} MAPE {result['excluding_label_errors']['mape']:.2f}%  "
                  f"MAE ${result['all_rows']['mae']:.1f}")
    metrics["backtest"] = backtest
    metrics["backtest_mean_mape_excluding_label_errors"] = {
        name: float(np.mean([backtest[s.name]["models"][name]["excluding_label_errors"]["mape"] for s in BACKTEST_SPLITS]))
        for name in CANDIDATES
    }
    metrics["backtest_mean_mae_all_rows"] = {
        name: float(np.mean([backtest[s.name]["models"][name]["all_rows"]["mae"] for s in BACKTEST_SPLITS]))
        for name in CANDIDATES
    }

    # ---- 2. Random 5-fold CV of the final model, for contrast only (leaks the future)
    oof = np.zeros(len(X))
    for fit_idx, test_idx in KFold(5, shuffle=True, random_state=SEED).split(X):
        model = FreightRateModel().fit(X.iloc[fit_idx], y.iloc[fit_idx])
        oof[test_idx] = model.predict(X.iloc[test_idx])
    keep = ~label_error.to_numpy()
    metrics["random_kfold_final_model"] = {
        "all_rows": regression_metrics(y, oof),
        "excluding_label_errors": regression_metrics(y[keep], oof[keep]),
    }

    # ---- 3. Unseen-city check: 12% of the final set involves a city never seen in training
    rng = np.random.default_rng(SEED)
    cities = sorted(set(train["pickup"]) | set(train["delivery"]))
    held_cities = sorted(rng.choice(cities, size=8, replace=False).tolist())
    touches = train["pickup"].isin(held_cities) | train["delivery"].isin(held_cities)
    tr_mask, te_mask = PRIMARY_SPLIT.masks(dates)
    model = FreightRateModel().fit(X[tr_mask & ~touches], y[tr_mask & ~touches])
    unseen = {"held_out_cities": held_cities}
    for label, mask in (("loads touching a held-out city", te_mask & touches), ("loads between seen cities", te_mask & ~touches)):
        _, result = evaluate(model, X, y, mask, label_error)
        unseen[label] = result
    metrics["unseen_city_check"] = unseen

    # ---- 4. Final model on all development data
    final = FreightRateModel().fit(X, y)
    metrics["final_model"] = {
        "training_rows": int(len(X)),
        "label_errors_removed": final.n_label_outliers,
        "trend_per_year_pct": float((np.exp(final.trend_coef) - 1) * 100),
        "market_index_elasticity": final.market_coef,
        "features": FEATURES,
    }
    importance = pd.Series(final.booster.booster_.feature_importance("gain"), index=FEATURES)
    metrics["final_model"]["feature_importance_gain_share"] = (importance / importance.sum()).round(4).sort_values(ascending=False).to_dict()
    with open(ARTIFACT_DIR / "model.pkl", "wb") as fh:
        pickle.dump(final, fh)
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    make_figures(metrics, train, y, holdout_pred, label_error, importance)
    print(json.dumps({k: metrics[k] for k in ("backtest_mean_mape_excluding_label_errors", "unseen_city_check", "final_model")}, indent=2, default=str))
    print(f"Done in {time.time() - start:.0f}s")


def make_figures(metrics, train, y, holdout_pred, label_error, importance) -> None:
    # Backtest MAPE per fold per model
    folds = [s.name for s in BACKTEST_SPLITS]
    fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
    width = 0.16
    palette = ["#B8C4C7", "#8AA0A6", "#E09F3E", "#5B8E7D", COLOR]
    for i, name in enumerate(CANDIDATES):
        vals = [metrics["backtest"][f]["models"][name]["excluding_label_errors"]["mape"] for f in folds]
        ax.bar(np.arange(len(folds)) + (i - 2) * width, vals, width, label=name, color=palette[i])
    ax.set_xticks(np.arange(len(folds)))
    ax.set_xticklabels([f.split(": ")[1].replace(", ", "\n") for f in folds], fontsize=8)
    ax.set_ylabel("MAPE (%)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.set_title("Rolling-origin backtest: error on the next two months", loc="left", fontweight="bold")
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "backtest_mape.png")
    plt.close(fig)

    # Holdout predicted vs actual
    actual = y[holdout_pred.index]
    err = label_error[holdout_pred.index]
    fig, ax = plt.subplots(figsize=(5.2, 5), dpi=150)
    ax.scatter(actual[~err], holdout_pred[~err], s=2, alpha=0.25, color=COLOR, label="Loads")
    ax.scatter(actual[err], holdout_pred[err], s=8, color="#D1495B", label="Flagged label errors")
    lim = [0, float(np.percentile(actual, 99.9))]
    ax.plot(lim, lim, color="#999999", linewidth=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Actual posted rate ($)")
    ax.set_ylabel("Predicted rate ($)")
    ax.set_title("Holdout Sep-Oct: predicted vs actual", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "holdout_pred_vs_actual.png")
    plt.close(fig)

    # Feature importance
    imp = (importance / importance.sum()).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 5), dpi=150)
    ax.barh(imp.index, imp.values * 100, color=COLOR)
    ax.set_xlabel("Share of total gain (%)")
    ax.set_title("LightGBM feature importance (final model)", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "feature_importance.png")
    plt.close(fig)


if __name__ == "__main__":
    main()

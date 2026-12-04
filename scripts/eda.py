"""Exploratory analysis: prints the data-quality summary and saves the report figures."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freight_rate.config import FIGURE_DIR, TRAIN_PATH, VALIDATION_PATH, WEIGHT_CAP
from freight_rate.data import clean, load_csv
from freight_rate.features import FEATURES, build_features
from freight_rate.modeling import fit_lgbm, flag_label_outliers

COLOR = "#064A56"


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_csv(TRAIN_PATH)
    final = load_csv(VALIDATION_PATH)

    unseen = sorted((set(final["pickup"]) | set(final["delivery"])) - (set(raw["pickup"]) | set(raw["delivery"])))
    touches_unseen = final["pickup"].isin(unseen) | final["delivery"].isin(unseen)

    train = clean(raw)
    X = build_features(train)
    log_y = np.log(train["posted_rate"])
    outliers = flag_label_outliers(X, log_y)
    rpm = raw["posted_rate"] / raw["distance"]

    summary = {
        "train_rows": len(raw),
        "final_rows": len(final),
        "train_dates": [str(raw["date"].min().date()), str(raw["date"].max().date())],
        "final_dates": [str(final["date"].min().date()), str(final["date"].max().date())],
        "duplicate_load_ids": int(raw["load_id"].duplicated().sum()),
        "weight_missing": int(raw["weight"].isna().sum()),
        "weight_negative": int((raw["weight"] < 0).sum()),
        "weight_at_cap": int((raw["weight"] == WEIGHT_CAP).sum()),
        "market_index_missing": int(raw["market_index"].isna().sum()),
        "final_weight_missing": int(final["weight"].isna().sum()),
        "final_weight_negative": int((final["weight"] < 0).sum()),
        "final_market_index_missing": int(final["market_index"].isna().sum()),
        "label_outliers": int(outliers.sum()),
        "label_outliers_high": int((outliers & (rpm > rpm.median())).sum()),
        "label_outliers_low": int((outliers & (rpm <= rpm.median())).sum()),
        "unseen_cities_in_final": unseen,
        "final_rows_touching_unseen_city": int(touches_unseen.sum()),
        "distance_floor_rows": int((raw["distance"] == raw["distance"].min()).sum()),
        "rate_per_mile_by_equipment": rpm.groupby(raw["equipment"]).median().round(3).to_dict(),
        "corr_rate_distance": float(np.corrcoef(raw["distance"], raw["posted_rate"])[0, 1]),
    }
    print(json.dumps(summary, indent=2))

    # 1. Rate vs distance, label errors highlighted
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    ax.scatter(raw.loc[~outliers, "distance"], raw.loc[~outliers, "posted_rate"], s=2, alpha=0.15, color=COLOR, label="Clean")
    ax.scatter(raw.loc[outliers, "distance"], raw.loc[outliers, "posted_rate"], s=6, color="#D1495B", label=f"Flagged label errors ({outliers.sum()})")
    ax.set_xlabel("Distance (miles)")
    ax.set_ylabel("Posted rate ($)")
    ax.set_title("Posted rate vs distance", loc="left", fontweight="bold")
    ax.legend(markerscale=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "rate_vs_distance.png")
    plt.close(fig)

    # 2. Residual log-ratio histogram showing the gap that separates label errors
    feats = FEATURES + ["years_since_origin"]
    ref = fit_lgbm(X[~outliers], log_y[~outliers], feats, n_estimators=400, learning_rate=0.08)
    ratio = log_y - ref.predict(X[feats])
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    ax.hist(ratio, bins=120, color=COLOR, log=True)
    ax.axvline(0.45, color="#D1495B", linestyle="--")
    ax.axvline(-0.45, color="#D1495B", linestyle="--")
    ax.set_xlabel("log(posted rate / model prediction)")
    ax.set_ylabel("Loads (log scale)")
    ax.set_title("Label errors sit in two clusters far from the bulk", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "label_error_histogram.png")
    plt.close(fig)

    # 3. Daily market level: rate residual after distance/equipment vs market index
    base_feats = ["distance", "log_distance", "haversine_miles", "equipment_code", "weight",
                  "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
    base = fit_lgbm(X[~outliers], log_y[~outliers], base_feats)
    resid = (log_y - base.predict(X[base_feats]))[~outliers]
    daily = pd.DataFrame({"date": train.loc[~outliers, "date"], "resid": resid,
                          "mi": train.loc[~outliers, "market_index"]}).groupby("date").mean()
    final_mi = final.groupby("date")["market_index"].mean()
    fig, ax1 = plt.subplots(figsize=(9, 4), dpi=150)
    ax1.plot(daily.index, daily["resid"] * 100, color=COLOR, linewidth=1.6, label="Daily rate level (% vs lane/equipment norm)")
    ax1.set_ylabel("Rate level (%)", color=COLOR)
    ax2 = ax1.twinx()
    ax2.plot(daily.index, daily["mi"], color="#E09F3E", linewidth=0.8, alpha=0.8, label="market_index (train)")
    ax2.plot(final_mi.index, final_mi, color="#E09F3E", linewidth=0.8, alpha=0.8, linestyle=":", label="market_index (final set)")
    ax2.set_ylabel("market_index", color="#B07A1E")
    for q in ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]:
        ax1.axvline(pd.Timestamp(q), color="#999999", linewidth=0.6, linestyle="--")
    ax1.set_title("Market level drifts up over time and ramps into each quarter end", loc="left", fontweight="bold")
    ax1.spines[["top"]].set_visible(False)
    ax2.spines[["top"]].set_visible(False)
    lines = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax1.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax1.legend(lines, labels, loc="upper left", fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "market_level_over_time.png")
    plt.close(fig)

    print(f"Figures saved to {FIGURE_DIR}")


if __name__ == "__main__":
    main()

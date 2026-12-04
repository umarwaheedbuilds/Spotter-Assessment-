"""Predict the 12,000 final loads and the 31 fixed December chart rows.

Outputs
  validation_predictions.csv          load_id,predicted_rate (template order)
  data/december_chart_inputs.csv      predicted_rate column filled in place
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from freight_rate.config import ARTIFACT_DIR, DECEMBER_PATH, PREDICTIONS_PATH, TEMPLATE_PATH, TRAIN_PATH, VALIDATION_PATH
from freight_rate.data import clean, daily_market_means, load_csv
from freight_rate.features import build_features


def load_model():
    with open(ARTIFACT_DIR / "model.pkl", "rb") as fh:
        return pickle.load(fh)


def predict_final_set(model) -> pd.DataFrame:
    final = clean(load_csv(VALIDATION_PATH))
    final["predicted_rate"] = model.predict(build_features(final))

    template = pd.read_csv(TEMPLATE_PATH)
    if set(template["load_id"]) != set(final["load_id"]):
        raise SystemExit("template and validation.csv load_ids differ")
    out = template[["load_id"]].merge(final[["load_id", "predicted_rate"]], on="load_id", how="left", validate="one_to_one")
    if out["predicted_rate"].isna().any() or (out["predicted_rate"] <= 0).any():
        raise SystemExit("missing or non-positive predictions")
    out["predicted_rate"] = out["predicted_rate"].round(2)
    out.to_csv(PREDICTIONS_PATH, index=False)
    print(f"Wrote {len(out):,} predictions to {PREDICTIONS_PATH}")
    return out


def december_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build model inputs for the fixed December rows.

    The chart file only gives lane, distance, equipment, weight and date. The rest is
    filled from information available without labels:
      * coordinates: the pickup/delivery city coordinates from the training data
      * market_index: that date's mean market_index in validation.csv (which covers every
        December date) - the market is a shared daily series
      * quote_signal: that date's mean quote_signal in validation.csv plus this lane's
        average offset from the daily mean in training
    """
    raw = pd.read_csv(DECEMBER_PATH, dtype={"date": str})
    chart = raw.drop(columns="predicted_rate").copy()
    chart["date"] = pd.to_datetime(chart["date"])

    train = load_csv(TRAIN_PATH)
    coords = pd.concat([
        train[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
        train[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    ]).groupby("city").first()
    chart["pickup_lat"] = chart["pickup"].map(coords["lat"])
    chart["pickup_lon"] = chart["pickup"].map(coords["lon"])
    chart["delivery_lat"] = chart["delivery"].map(coords["lat"])
    chart["delivery_lon"] = chart["delivery"].map(coords["lon"])

    final = load_csv(VALIDATION_PATH)
    daily = daily_market_means(final).set_index("date")
    missing_dates = set(chart["date"]) - set(daily.index)
    if missing_dates:
        raise SystemExit(f"no market data for {sorted(missing_dates)}")
    chart["market_index"] = chart["date"].map(daily["market_index_daily"])

    train_daily = train.groupby("date")["quote_signal"].transform("mean")
    lane = (train["pickup"] == chart["pickup"].iloc[0]) & (train["delivery"] == chart["delivery"].iloc[0])
    lane_offset = float((train["quote_signal"] - train_daily)[lane].mean()) if lane.any() else 0.0
    chart["quote_signal"] = chart["date"].map(daily["quote_signal_daily"]) + lane_offset

    if chart[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].isna().any().any():
        raise SystemExit("unknown city in December inputs")
    return raw, clean(chart, market_reference=final)


def predict_december(model) -> pd.DataFrame:
    raw, chart = december_inputs()
    raw["predicted_rate"] = np.round(model.predict(build_features(chart)), 2)
    raw.to_csv(DECEMBER_PATH, index=False)
    print(f"Filled {len(raw)} December predictions in {DECEMBER_PATH}")
    print(raw[["date", "predicted_rate"]].to_string(index=False))
    return raw


def main() -> None:
    model = load_model()
    predict_final_set(model)
    predict_december(model)


if __name__ == "__main__":
    main()

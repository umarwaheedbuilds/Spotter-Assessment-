"""Feature engineering. Every feature is computable for a load at quote time."""
from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT_LEVELS = ["Dry Van", "Flatbed", "Reefer"]

FEATURES = [
    # Trip geometry
    "distance",
    "log_distance",
    "haversine_miles",
    "circuity",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "delta_lat",
    "delta_lon",
    "bearing_sin",
    "bearing_cos",
    # Load
    "equipment_code",
    "weight",
    "weight_missing",
    "weight_at_cap",
    # Market signals
    "market_index",
    "market_index_daily",
    "quote_signal",
    "quote_signal_daily",
    # Calendar. No month / day-of-year: the final set is Nov-Dec, which training never saw.
    # Days to the end of the quarter is fully covered by training (every quarter spans
    # 0-91) and captures the ~3% ramp in the last ~2.5 weeks of every quarter.
    "days_to_quarter_end",
]
CATEGORICAL = ["equipment_code"]

# Origin of the linear time trend used by the offset in modeling.FreightRateModel.
TREND_ORIGIN = pd.Timestamp("2025-01-01")


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build the model matrix: FEATURES plus the two offset inputs."""
    f = pd.DataFrame(index=frame.index)
    f["distance"] = frame["distance"]
    f["log_distance"] = np.log(frame["distance"])
    f["haversine_miles"] = haversine_miles(
        frame["pickup_lat"], frame["pickup_lon"], frame["delivery_lat"], frame["delivery_lon"]
    )
    f["circuity"] = frame["distance"] / f["haversine_miles"].clip(lower=1.0)
    for col in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        f[col] = frame[col]
    f["delta_lat"] = frame["delivery_lat"] - frame["pickup_lat"]
    f["delta_lon"] = frame["delivery_lon"] - frame["pickup_lon"]
    bearing = np.arctan2(f["delta_lat"], f["delta_lon"])
    f["bearing_sin"] = np.sin(bearing)
    f["bearing_cos"] = np.cos(bearing)

    unknown = set(frame["equipment"]) - set(EQUIPMENT_LEVELS)
    if unknown:
        raise ValueError(f"unknown equipment types: {sorted(unknown)}")
    f["equipment_code"] = frame["equipment"].map({e: i for i, e in enumerate(EQUIPMENT_LEVELS)}).astype(int)
    for col in ("weight", "weight_missing", "weight_at_cap"):
        f[col] = frame[col]

    for col in ("market_index", "market_index_daily", "quote_signal", "quote_signal_daily"):
        f[col] = frame[col]
    f["days_to_quarter_end"] = days_to_quarter_end(frame["date"])

    # Offset inputs (kept on the frame, excluded from FEATURES).
    f["years_since_origin"] = (frame["date"] - TREND_ORIGIN).dt.days / 365.0
    f["log_market_index"] = np.log(frame["market_index"])
    return f


def days_to_quarter_end(dates: pd.Series) -> pd.Series:
    return (dates + pd.offsets.QuarterEnd(0) - dates).dt.days

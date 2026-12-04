"""Loading and cleaning.

Data-quality issues found during exploration and how each is handled here:

* ``weight`` - 0.6% negative (sign flipped: their absolute values follow the normal weight
  distribution), 0.6% missing, and 2.5% sit exactly on a 47,500 lb cap. Negative values are
  made positive; missing values stay NaN for the gradient-boosted model (which learns a
  default branch) and get an indicator; the cap gets an indicator.
* ``market_index`` - 0.8% missing. It is a market-wide daily series plus per-load noise, so a
  missing value is filled with the mean for the same date (computed on the frame being
  scored, which never needs labels).
* ``posted_rate`` - about 1% of labels are off by a factor of roughly 3-6x in either
  direction. Those are removed from training by :func:`flag_label_outliers` in
  ``modeling.py`` (they need a model to detect, so they are not dropped here).
* City names - 8 cities in ``validation.csv`` (12% of its rows) never appear in training, so
  the model uses coordinates, never city identity.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import WEIGHT_CAP


def load_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def clean(frame: pd.DataFrame, market_reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return a cleaned copy. Never drops rows, so every load still gets a prediction.

    ``market_reference`` supplies extra rows (for example the validation file) used only to
    compute daily market means; it is needed when ``frame`` lacks enough rows per date.
    """
    out = frame.copy()

    weight = out["weight"].astype(float)
    out["weight_was_negative"] = (weight < 0).astype(int)
    out["weight_missing"] = weight.isna().astype(int)
    weight = weight.abs()
    out["weight_at_cap"] = (weight >= WEIGHT_CAP).astype(int)
    out["weight"] = weight

    daily = daily_market_means(out if market_reference is None else pd.concat([out, market_reference]))
    out = out.merge(daily, on="date", how="left")
    if "market_index" not in out:
        out["market_index"] = np.nan
    out["market_index_missing"] = out["market_index"].isna().astype(int)
    out["market_index"] = out["market_index"].fillna(out["market_index_daily"])
    return out


def daily_market_means(frame: pd.DataFrame) -> pd.DataFrame:
    """Daily means of the two market signals (labels are never used)."""
    cols = [c for c in ("market_index", "quote_signal") if c in frame]
    daily = frame.groupby("date")[cols].mean()
    return daily.rename(columns={c: f"{c}_daily" for c in cols}).reset_index()

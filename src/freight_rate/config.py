"""Paths and constants shared by every script."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
FIGURE_DIR = ROOT / "reports" / "figures"

TRAIN_PATH = DATA_DIR / "train_test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_PATH = DATA_DIR / "december_chart_inputs.csv"
PREDICTIONS_PATH = ROOT / "validation_predictions.csv"

TARGET = "posted_rate"
SEED = 42

# Weights are clipped at this value in the source data (1,191 rows sit exactly on it, 20 more at -47,500).
WEIGHT_CAP = 47_500.0

# A posted rate whose log-ratio to the out-of-fold prediction exceeds this is treated as a
# label error. The residual distribution has an empty band between |log ratio| 0.37 and 0.6,
# so any threshold inside that band separates the same rows.
OUTLIER_LOG_RATIO = 0.45

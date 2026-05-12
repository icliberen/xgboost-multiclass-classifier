"""Enhanced preprocessing pipeline with feature engineering.

This module extends the original preprocessing with optional interaction
features, polynomial terms, and robust scaling. All transformations are
controlled through config.yaml.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

# ── Default training-set statistics (fallback when config is unavailable) ──

FEATURE_COLUMNS = ["x1", "x2", "x3", "x4"]

TRAIN_MEDIANS = {
    "x1": -0.0063448448419451495,
    "x2": 29.723466658654885,
    "x3": 2472.0620640620873,
    "x4": 0.5114326911209858,
}

TRAIN_MIN = {
    "x1": -1.5919788505218186,
    "x2": -1593.728759814356,
    "x3": -156.81743443626368,
    "x4": 0.0001249065371936,
}

TRAIN_MAX = {
    "x1": 1.7392599594007463,
    "x2": 1677.9847250603314,
    "x3": 5107.321727266959,
    "x4": 0.9999472574545336,
}


def _load_config() -> dict | None:
    """Attempt to load config.yaml from the project root."""
    config_path = Path(__file__).parent / "config.yaml"
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    return None


def _get_preprocessing_params() -> tuple[list, dict, dict, dict, bool]:
    """Return preprocessing parameters from config or defaults."""
    cfg = _load_config()
    if cfg and "preprocessing" in cfg:
        p = cfg["preprocessing"]
        return (
            p.get("feature_columns", FEATURE_COLUMNS),
            p.get("medians", TRAIN_MEDIANS),
            p.get("clip_min", TRAIN_MIN),
            p.get("clip_max", TRAIN_MAX),
            p.get("enable_feature_engineering", False),
        )
    return FEATURE_COLUMNS, TRAIN_MEDIANS, TRAIN_MIN, TRAIN_MAX, False


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw feature data: coerce types, impute, and clip.

    This is the original preprocessing logic, kept separate so it can be
    called independently of feature engineering.
    """
    columns, medians, clip_min, clip_max, _ = _get_preprocessing_params()
    df = df.copy()
    processed = pd.DataFrame(index=df.index)

    for column in columns:
        if column in df.columns:
            values = pd.to_numeric(df[column], errors="coerce")
        else:
            values = pd.Series(np.nan, index=df.index, dtype="float64")

        values = values.replace([np.inf, -np.inf], np.nan)
        values = values.fillna(medians[column])
        values = values.clip(lower=clip_min[column], upper=clip_max[column])
        processed[column] = values.astype("float64")

    logger.info("Cleaned %d rows × %d features", len(processed), len(columns))
    return processed


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add interaction and polynomial features.

    New features created:
        - x1_x2: interaction between x1 and x2
        - x1_x3: interaction between x1 and x3
        - x3_x4: interaction between x3 and x4
        - x2_div_x3: ratio of x2 to x3 (safe division)
        - x1_sq: x1 squared
        - x2_sq: x2 squared
        - x4_bin: x4 discretized into 5 bins (0–4)
    """
    out = df.copy()

    out["x1_x2"] = out["x1"] * out["x2"]
    out["x1_x3"] = out["x1"] * out["x3"]
    out["x3_x4"] = out["x3"] * out["x4"]
    out["x2_div_x3"] = out["x2"] / out["x3"].replace(0, np.nan).fillna(1.0)
    out["x1_sq"] = out["x1"] ** 2
    out["x2_sq"] = out["x2"] ** 2
    out["x4_bin"] = pd.cut(out["x4"], bins=5, labels=False).astype("float64")

    logger.info("Added %d engineered features", out.shape[1] - df.shape[1])
    return out


def preprocess(df: pd.DataFrame, engineer: bool | None = None) -> pd.DataFrame:
    """Full preprocessing: clean, then optionally add engineered features.

    Parameters
    ----------
    df : pd.DataFrame
        Raw input features.
    engineer : bool or None
        If None, read from config. If True/False, override config.
    """
    cleaned = clean_features(df)

    if engineer is None:
        _, _, _, _, engineer = _get_preprocessing_params()

    if engineer:
        return add_engineered_features(cleaned)
    return cleaned


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    INPUT_FILE = "X_test.csv"
    OUTPUT_FILE = "X_test_preprocessed.csv"

    print(f"Reading {INPUT_FILE} ...")
    raw = pd.read_csv(INPUT_FILE)
    print(f"  Input shape : {raw.shape}")

    processed = preprocess(raw)
    print(f"  Output shape: {processed.shape}")

    processed.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {OUTPUT_FILE}.")

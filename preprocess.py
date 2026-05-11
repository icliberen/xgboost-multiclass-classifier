import pandas as pd
import numpy as np


# Keep the feature order fixed so training and inference use the same columns.
FEATURE_COLUMNS = ["x1", "x2", "x3", "x4"]

# Median values from the training set, used to fill missing or invalid values.
TRAIN_MEDIANS = {
    "x1": -0.0063448448419451495,
    "x2": 29.723466658654885,
    "x3": 2472.0620640620873,
    "x4": 0.5114326911209858,
}

# Training-set minimum values, used as lower clipping bounds.
TRAIN_MIN = {
    "x1": -1.5919788505218186,
    "x2": -1593.728759814356,
    "x3": -156.81743443626368,
    "x4": 0.0001249065371936,
}

# Training-set maximum values, used as upper clipping bounds.
TRAIN_MAX = {
    "x1": 1.7392599594007463,
    "x2": 1677.9847250603314,
    "x3": 5107.321727266959,
    "x4": 0.9999472574545336,
}


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw feature data before model prediction."""
    df = df.copy()

    # Build a new DataFrame to guarantee the output columns and row count.
    processed = pd.DataFrame(index=df.index)
    for column in FEATURE_COLUMNS:
        # Convert every feature to numeric form; invalid strings become NaN.
        if column in df.columns:
            values = pd.to_numeric(df[column], errors="coerce")
        else:
            values = pd.Series(np.nan, index=df.index, dtype="float64")

        # Replace invalid values, fill missing values, and limit extreme inputs.
        values = values.replace([np.inf, -np.inf], np.nan)
        values = values.fillna(TRAIN_MEDIANS[column])
        values = values.clip(lower=TRAIN_MIN[column], upper=TRAIN_MAX[column])
        processed[column] = values.astype("float64")

    return processed


if __name__ == "__main__":
    INPUT_FILE = "X_test.csv"
    OUTPUT_FILE = "X_test_preprocessed.csv"

    print(f"Reading {INPUT_FILE} ...")
    raw = pd.read_csv(INPUT_FILE)
    print(f"  Input shape : {raw.shape}")

    processed = preprocess(raw)
    print(f"  Output shape: {processed.shape}")

    processed.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {OUTPUT_FILE}.")

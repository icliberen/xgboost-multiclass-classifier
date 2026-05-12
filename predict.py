"""Inference script: load a trained model and predict on new data.

Usage:
    python predict.py X_test.csv                  # outputs predictions.csv
    python predict.py X_test.csv -o results.csv   # custom output path
    python predict.py X_test.csv --proba           # output class probabilities
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

from preprocess import preprocess

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DEFAULT_MODEL = "model.ubj"


def load_model(model_path: str = DEFAULT_MODEL) -> XGBClassifier:
    """Load a pre-trained XGBoost model from disk."""
    model = XGBClassifier()
    model.load_model(model_path)
    logger.info("Loaded model from %s", model_path)
    return model


def predict(input_path: str, output_path: str, model_path: str, proba: bool) -> None:
    """Run the full prediction pipeline."""
    raw = pd.read_csv(input_path)
    logger.info("Read %d samples from %s", len(raw), input_path)

    X = preprocess(raw)
    logger.info("Preprocessed feature shape: %s", X.shape)

    model = load_model(model_path)

    if proba:
        probabilities = model.predict_proba(X)
        class_names = [f"class_{i}" for i in range(probabilities.shape[1])]
        result = pd.DataFrame(probabilities, columns=class_names)
        result.insert(0, "predicted_label", model.predict(X))
    else:
        predictions = model.predict(X)
        result = pd.DataFrame({"predicted_label": predictions})

    result.to_csv(output_path, index=False)
    logger.info("Saved %d predictions to %s", len(result), output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict with trained XGBoost model")
    parser.add_argument("input", help="Path to input CSV (raw features)")
    parser.add_argument("-o", "--output", default="predictions.csv", help="Output CSV path")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help="Model file path")
    parser.add_argument("--proba", action="store_true", help="Include class probabilities")
    args = parser.parse_args()

    predict(args.input, args.output, args.model, args.proba)


if __name__ == "__main__":
    main()

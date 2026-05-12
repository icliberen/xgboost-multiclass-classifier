"""Model training with config-driven parameters and structured logging.

Loads hyperparameters from config.yaml, trains with class-balanced sample
weights, evaluates via repeated stratified k-fold CV, and saves the final
model to disk.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from xgboost import XGBClassifier

from preprocess import preprocess

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config() -> dict:
    """Load configuration from config.yaml."""
    config_path = Path(__file__).parent / "config.yaml"
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    logger.warning("config.yaml not found, using defaults")
    return {}


RANDOM_STATE = 777
MODEL_FILE = "model.ubj"
METADATA_FILE = "model_metadata.json"


def make_model(config: dict | None = None) -> XGBClassifier:
    """Create the XGBoost classifier from config or defaults."""
    xgb_cfg = (config or {}).get("xgboost", {})
    random_state = (config or {}).get("random_state", RANDOM_STATE)

    return XGBClassifier(
        objective=xgb_cfg.get("objective", "multi:softprob"),
        num_class=xgb_cfg.get("num_class", 3),
        eval_metric=xgb_cfg.get("eval_metric", "mlogloss"),
        n_estimators=xgb_cfg.get("n_estimators", 800),
        max_depth=xgb_cfg.get("max_depth", 8),
        learning_rate=xgb_cfg.get("learning_rate", 0.03),
        subsample=xgb_cfg.get("subsample", 0.90),
        colsample_bytree=xgb_cfg.get("colsample_bytree", 0.90),
        min_child_weight=xgb_cfg.get("min_child_weight", 2),
        reg_lambda=xgb_cfg.get("reg_lambda", 2.0),
        reg_alpha=xgb_cfg.get("reg_alpha", 0.05),
        random_state=random_state,
        n_jobs=-1,
    )


def make_sample_weights(y: pd.Series) -> np.ndarray:
    """Inverse-frequency sample weights for class balancing."""
    class_counts = y.value_counts().to_dict()
    n_samples = len(y)
    n_classes = y.nunique()
    weights = y.map(lambda label: n_samples / (n_classes * class_counts[label]))
    return weights.to_numpy()


def main() -> None:
    config = load_config()
    random_state = config.get("random_state", RANDOM_STATE)
    paths = config.get("paths", {})

    model_file = paths.get("model_file", MODEL_FILE)
    metadata_file = paths.get("metadata_file", METADATA_FILE)

    # Load data
    X_raw = pd.read_csv(paths.get("train_features", "X_train.csv"))
    y = pd.read_csv(paths.get("train_labels", "y_train.csv"))["label"].astype(int)
    logger.info("Loaded training data: %d samples", len(y))

    # Preprocess
    X = preprocess(X_raw)
    sample_weight = make_sample_weights(y)
    logger.info("Feature matrix shape after preprocessing: %s", X.shape)

    # Cross-validate
    cv_cfg = config.get("cross_validation", {})
    cv = RepeatedStratifiedKFold(
        n_splits=cv_cfg.get("n_splits", 5),
        n_repeats=cv_cfg.get("n_repeats", 3),
        random_state=random_state,
    )

    validation_model = make_model(config)
    logger.info("Running cross-validation (%d-fold × %d repeats) ...",
                cv_cfg.get("n_splits", 5), cv_cfg.get("n_repeats", 3))

    scores = cross_validate(
        validation_model,
        X,
        y,
        cv=cv,
        scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
        n_jobs=1,
        params={"sample_weight": sample_weight},
    )

    accuracy = scores["test_accuracy"].mean()
    macro_f1 = scores["test_macro_f1"].mean()
    composite = 0.5 * accuracy + 0.5 * macro_f1

    logger.info("Cross-validated accuracy : %.4f (±%.4f)", accuracy, scores["test_accuracy"].std())
    logger.info("Cross-validated macro F1 : %.4f (±%.4f)", macro_f1, scores["test_macro_f1"].std())
    logger.info("Composite score estimate : %.4f", composite)

    # Train final model on all data
    logger.info("Training final model on all %d samples ...", len(y))
    final_model = make_model(config)
    final_model.fit(X, y, sample_weight=sample_weight)
    final_model.save_model(model_file)

    metadata = {
        "framework": "xgboost",
        "model_file": model_file,
        "cv_accuracy": round(accuracy, 4),
        "cv_macro_f1": round(macro_f1, 4),
        "cv_composite": round(composite, 4),
        "n_features": X.shape[1],
        "feature_names": list(X.columns),
    }
    Path(metadata_file).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved %s and %s", model_file, metadata_file)


if __name__ == "__main__":
    main()

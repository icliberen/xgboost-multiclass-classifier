import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from xgboost import XGBClassifier

from preprocess import preprocess


# Reusing one random seed makes training and validation results reproducible.
RANDOM_STATE = 777
MODEL_FILE = "model.ubj"
METADATA_FILE = "model_metadata.json"


def make_model() -> XGBClassifier:
    # Create the XGBoost classifier with the tuned hyperparameters.
    return XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        n_estimators=800,
        max_depth=8,
        learning_rate=0.03,
        subsample=0.90,
        colsample_bytree=0.90,
        min_child_weight=2,
        reg_lambda=2.0,
        reg_alpha=0.05,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def make_sample_weights(y: pd.Series) -> np.ndarray:
    # Give more weight to minority classes to improve macro F1-score.
    class_counts = y.value_counts().to_dict()
    n_samples = len(y)
    n_classes = y.nunique()
    return y.map(lambda label: n_samples / (n_classes * class_counts[label])).to_numpy()


def main() -> None:
    # Load the provided training features and labels.
    X_raw = pd.read_csv("X_train.csv")
    y = pd.read_csv("y_train.csv")["label"].astype(int)

    # Apply exactly the same preprocessing that will be used for hidden test data.
    X = preprocess(X_raw)
    sample_weight = make_sample_weights(y)

    # Estimate generalization performance with repeated stratified folds.
    cv = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=3,
        random_state=RANDOM_STATE,
    )
    validation_model = make_model()
    scores = cross_validate(
        validation_model,
        X,
        y,
        cv=cv,
        scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
        n_jobs=1,
        params={"sample_weight": sample_weight},
    )

    # The assignment ranking uses accuracy and macro F1 equally.
    accuracy = scores["test_accuracy"].mean()
    macro_f1 = scores["test_macro_f1"].mean()
    composite = 0.5 * accuracy + 0.5 * macro_f1

    print(f"Cross-validated accuracy : {accuracy:.4f}")
    print(f"Cross-validated macro F1 : {macro_f1:.4f}")
    print(f"Composite score estimate : {composite:.4f}")

    # Train the final model on all available training data before saving it.
    final_model = make_model()
    final_model.fit(X, y, sample_weight=sample_weight)
    final_model.save_model(MODEL_FILE)

    # Metadata tells the grader which framework and model file to load.
    metadata = {
        "framework": "xgboost",
        "model_file": MODEL_FILE,
    }
    Path(METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {MODEL_FILE} and {METADATA_FILE}.")

# Main guard to allow importing functions without running the training process.
if __name__ == "__main__":
    main()

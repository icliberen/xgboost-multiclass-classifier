# XGBoost Multiclass Classifier

A machine learning pipeline for multiclass classification on tabular data using [XGBoost](https://xgboost.readthedocs.io/). The project includes data preprocessing, model training with class-balanced sample weights, and rigorous cross-validation.

## Overview

This pipeline tackles a 3-class classification problem with four numeric features (`x1`–`x4`). It applies robust preprocessing to handle missing values, infinities, and outliers, then trains an XGBoost classifier with tuned hyperparameters. Performance is estimated using repeated stratified k-fold cross-validation.

## Features

- **Robust preprocessing** — Median imputation, infinity handling, and min/max clipping based on training-set statistics.
- **Class-balanced weighting** — Inverse-frequency sample weights to improve macro F1-score on imbalanced classes.
- **Reproducible training** — Fixed random seed across all stochastic operations.
- **Cross-validation** — 5-fold × 3-repeat stratified CV for reliable performance estimation.
- **Portable model** — Trained model saved in XGBoost's universal binary JSON format (`.ubj`).

## Project Structure

```
├── preprocess.py          # Data cleaning: imputation, clipping, type casting
├── train.py               # Model training, cross-validation, and model export
├── model.ubj              # Pre-trained XGBoost model (binary)
├── model_metadata.json    # Framework and model file reference
├── X_train.csv            # Training features (2251 samples × 4 features)
└── y_train.csv            # Training labels (classes: 0, 1, 2)
```

## Requirements

- Python 3.9+
- pandas
- numpy
- scikit-learn
- xgboost

Install dependencies:

```bash
pip install pandas numpy scikit-learn xgboost
```

## Usage

### Training

Run the training script to preprocess data, cross-validate, and save the model:

```bash
python train.py
```

**Output:**
```
Cross-validated accuracy : 0.XXXX
Cross-validated macro F1 : 0.XXXX
Composite score estimate : 0.XXXX
Saved model.ubj and model_metadata.json.
```

### Preprocessing test data

To preprocess new test data for inference:

```bash
python preprocess.py
```

This reads `X_test.csv`, applies the same preprocessing pipeline used during training, and saves the result to `X_test_preprocessed.csv`.

### Loading the pre-trained model

```python
from xgboost import XGBClassifier

model = XGBClassifier()
model.load_model("model.ubj")

# Predict on preprocessed data
predictions = model.predict(X_preprocessed)
```

## Model Details

| Parameter | Value |
| --- | --- |
| Algorithm | XGBClassifier (multi:softprob) |
| Number of estimators | 800 |
| Max depth | 8 |
| Learning rate | 0.03 |
| Subsample | 0.90 |
| Colsample by tree | 0.90 |
| Min child weight | 2 |
| L2 regularization (lambda) | 2.0 |
| L1 regularization (alpha) | 0.05 |
| Evaluation metric | mlogloss |

## Preprocessing Pipeline

1. **Type coercion** — Convert all features to numeric; non-parseable values become NaN.
2. **Infinity replacement** — Replace ±∞ with NaN.
3. **Median imputation** — Fill NaN with pre-computed training-set medians.
4. **Clipping** — Clip values to the training-set [min, max] range per feature.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

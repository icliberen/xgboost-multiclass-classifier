# XGBoost Multiclass Classifier

A machine learning pipeline for multiclass classification on tabular data using [XGBoost](https://xgboost.readthedocs.io/). Includes data preprocessing with feature engineering, hyperparameter tuning, model comparison, SHAP explainability, and EDA.

> **Branch `improvements`** — This branch extends the base pipeline with advanced features. See [`main`](../../tree/main) for the minimal version.

## Features

### Core Pipeline
- **Robust preprocessing** — Median imputation, infinity handling, min/max clipping
- **Class-balanced training** — Inverse-frequency sample weights for macro F1 optimization
- **Reproducible results** — Fixed random seed, config-driven parameters

### Improvements (this branch)
- **Feature engineering** — Interaction terms (`x1*x2`, `x3*x4`), polynomial features (`x1²`, `x2²`), ratio features, binning
- **Hyperparameter tuning** — Bayesian optimization via Optuna (100+ trials)
- **Model comparison** — XGBoost vs LightGBM vs Random Forest vs Gradient Boosting vs Stacking Ensemble
- **SHAP explainability** — Summary, bar, per-class, and dependence plots
- **EDA** — Distribution plots, correlation heatmaps, pair plots, box plots
- **Inference script** — CLI-based prediction with probability output
- **Configuration** — Centralized YAML config (no more hardcoded values)
- **Logging** — Structured logging with timestamps throughout
- **Unit tests** — pytest suite covering preprocessing edge cases
- **Docker** — Containerized training environment

## Project Structure

```
├── config.yaml              # Centralized configuration
├── preprocess.py            # Enhanced preprocessing + feature engineering
├── train.py                 # Config-driven training with logging
├── predict.py               # Inference CLI
├── tune.py                  # Optuna hyperparameter optimization
├── compare_models.py        # Multi-model benchmark
├── explain.py               # SHAP explainability plots
├── eda.py                   # Exploratory data analysis
├── model.ubj                # Pre-trained XGBoost model
├── model_metadata.json      # Model metadata
├── X_train.csv              # Training features (2251 × 4)
├── y_train.csv              # Training labels (classes 0, 1, 2)
├── requirements.txt         # All dependencies
├── Dockerfile               # Docker build file
├── tests/
│   ├── __init__.py
│   └── test_preprocess.py   # Preprocessing unit tests
└── LICENSE
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train the model
python train.py

# Run predictions
python predict.py X_test.csv -o predictions.csv --proba

# Tune hyperparameters
python tune.py --n-trials 100

# Compare models
python compare_models.py

# Generate SHAP plots
python explain.py

# Run EDA
python eda.py

# Run tests
pytest tests/ -v
```

## Docker

```bash
docker build -t xgboost-classifier .
docker run -v $(pwd):/app xgboost-classifier
docker run -v $(pwd):/app xgboost-classifier python predict.py X_test.csv
```

## Configuration

All parameters are centralized in `config.yaml`:

```yaml
random_state: 777

preprocessing:
  enable_feature_engineering: true    # toggle interaction/polynomial features

xgboost:
  n_estimators: 800
  max_depth: 8
  learning_rate: 0.03
  # ... full parameter set

tuning:
  n_trials: 100
  timeout: 600
```

## Preprocessing Pipeline

| Step | Description |
|------|------------|
| Type coercion | Convert all features to float64, non-numeric → NaN |
| Infinity handling | Replace ±∞ with NaN |
| Median imputation | Fill NaN with training-set medians |
| Clipping | Clip to training-set [min, max] per feature |
| Feature engineering | Interactions, polynomials, ratios, binning (optional) |

## Model Comparison

The `compare_models.py` script evaluates:

| Model | Description |
|-------|------------|
| XGBoost | Gradient boosted trees (primary model) |
| LightGBM | Microsoft's gradient boosting framework |
| Random Forest | Bagged decision trees with class balancing |
| Gradient Boosting | Scikit-learn's GBM implementation |
| Stacking Ensemble | Meta-learner combining all base models |

## Explainability

`explain.py` generates SHAP-based visualizations saved to `plots/`:
- **Summary beeswarm** — Global feature importance across all classes
- **Bar plot** — Mean |SHAP| values per feature
- **Per-class plots** — Feature impact for each class individually
- **Dependence plots** — Feature value vs SHAP value for top features

## License

MIT License — see [LICENSE](LICENSE).

"""Unit tests for the preprocessing pipeline.

Run:
    pytest tests/test_preprocess.py -v
"""
import numpy as np
import pandas as pd
import pytest

from preprocess import clean_features, add_engineered_features, preprocess


class TestCleanFeatures:
    def test_basic_passthrough(self):
        df = pd.DataFrame({"x1": [0.1], "x2": [10.0], "x3": [100.0], "x4": [0.5]})
        result = clean_features(df)
        assert result.shape == (1, 4)
        assert list(result.columns) == ["x1", "x2", "x3", "x4"]
        assert result["x1"].iloc[0] == pytest.approx(0.1)

    def test_nan_imputation(self):
        df = pd.DataFrame({"x1": [np.nan], "x2": [np.nan], "x3": [np.nan], "x4": [np.nan]})
        result = clean_features(df)
        assert not result.isnull().any().any(), "NaN values should be imputed"

    def test_inf_replacement(self):
        df = pd.DataFrame({"x1": [np.inf], "x2": [-np.inf], "x3": [0.0], "x4": [0.5]})
        result = clean_features(df)
        assert np.isfinite(result.values).all(), "Infinities should be replaced"

    def test_clipping_upper(self):
        df = pd.DataFrame({"x1": [999.0], "x2": [0.0], "x3": [0.0], "x4": [0.5]})
        result = clean_features(df)
        assert result["x1"].iloc[0] <= 1.7392599594007463

    def test_clipping_lower(self):
        df = pd.DataFrame({"x1": [-999.0], "x2": [0.0], "x3": [0.0], "x4": [0.5]})
        result = clean_features(df)
        assert result["x1"].iloc[0] >= -1.5919788505218186

    def test_missing_columns_filled(self):
        df = pd.DataFrame({"x1": [0.1]})  # x2, x3, x4 missing
        result = clean_features(df)
        assert result.shape[1] == 4
        assert not result.isnull().any().any()

    def test_string_values_coerced(self):
        df = pd.DataFrame({"x1": ["abc"], "x2": ["10.5"], "x3": [100], "x4": [0.5]})
        result = clean_features(df)
        assert result["x1"].dtype == np.float64
        assert result["x2"].iloc[0] == pytest.approx(10.5)

    def test_empty_dataframe(self):
        df = pd.DataFrame(columns=["x1", "x2", "x3", "x4"])
        result = clean_features(df)
        assert result.shape == (0, 4)

    def test_preserves_row_count(self):
        df = pd.DataFrame({"x1": range(100), "x2": range(100), "x3": range(100), "x4": np.random.rand(100)})
        result = clean_features(df)
        assert len(result) == 100

    def test_output_dtypes_float64(self):
        df = pd.DataFrame({"x1": [1], "x2": [2], "x3": [3], "x4": [4]})
        result = clean_features(df)
        for col in result.columns:
            assert result[col].dtype == np.float64


class TestFeatureEngineering:
    def test_adds_expected_columns(self):
        df = pd.DataFrame({"x1": [0.5], "x2": [100.0], "x3": [1000.0], "x4": [0.3]})
        result = add_engineered_features(df)
        expected_new = {"x1_x2", "x1_x3", "x3_x4", "x2_div_x3", "x1_sq", "x2_sq", "x4_bin"}
        assert expected_new.issubset(set(result.columns))

    def test_interaction_values(self):
        df = pd.DataFrame({"x1": [2.0], "x2": [3.0], "x3": [4.0], "x4": [0.5]})
        result = add_engineered_features(df)
        assert result["x1_x2"].iloc[0] == pytest.approx(6.0)
        assert result["x1_x3"].iloc[0] == pytest.approx(8.0)
        assert result["x3_x4"].iloc[0] == pytest.approx(2.0)

    def test_polynomial_values(self):
        df = pd.DataFrame({"x1": [3.0], "x2": [4.0], "x3": [1.0], "x4": [0.5]})
        result = add_engineered_features(df)
        assert result["x1_sq"].iloc[0] == pytest.approx(9.0)
        assert result["x2_sq"].iloc[0] == pytest.approx(16.0)

    def test_safe_division_zero(self):
        df = pd.DataFrame({"x1": [1.0], "x2": [5.0], "x3": [0.0], "x4": [0.5]})
        result = add_engineered_features(df)
        assert np.isfinite(result["x2_div_x3"].iloc[0])


class TestPreprocessIntegration:
    def test_without_engineering(self):
        df = pd.DataFrame({"x1": [0.1], "x2": [10.0], "x3": [100.0], "x4": [0.5]})
        result = preprocess(df, engineer=False)
        assert result.shape[1] == 4

    def test_with_engineering(self):
        df = pd.DataFrame({"x1": [0.1], "x2": [10.0], "x3": [100.0], "x4": [0.5]})
        result = preprocess(df, engineer=True)
        assert result.shape[1] > 4

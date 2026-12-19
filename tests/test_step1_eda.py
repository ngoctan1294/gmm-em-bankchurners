"""Kiểm tra EDA Train-only và convention các thống kê B1."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import skew as scipy_skew

import config
from src.step1_preprocessing import eda


def test_correlation_returns_pearson_and_spearman_matrices():
    first = np.arange(-4.0, 5.0)
    X_train = np.column_stack((first, first**3))
    result = eda.correlation(X_train)
    assert set(result) == {"pearson", "spearman"}
    assert result["pearson"].shape == result["spearman"].shape == (2, 2)
    assert result["pearson"].index.tolist() == config.FEATURES
    assert result["spearman"].loc[config.FEATURES[0], config.FEATURES[1]] == pytest.approx(1.0)
    assert result["pearson"].loc[config.FEATURES[0], config.FEATURES[1]] < 1.0
    comment = eda.correlation_interpretation(result)
    assert "không chứng minh nhân quả" in comment
    assert "không tự quyết định covariance GMM" in comment


def test_correlation_marks_constant_feature_as_undefined():
    X_train = np.column_stack((np.ones(8), np.arange(8, dtype=float)))
    result = eda.correlation(X_train)
    assert result["pearson"].loc[config.FEATURES[0]].isna().all()
    assert result["spearman"].loc[config.FEATURES[0]].isna().all()
    assert "không xác định" in eda.correlation_interpretation(result)


def test_skewness_matches_adjusted_fisher_pearson_and_constant_column_is_na():
    values = np.array([0.2, 0.4, 0.8, 1.1, 2.0, 4.5, 8.0, 12.0])
    result = eda.skewness(np.column_stack((values, np.ones(values.size)))).set_index("feature")
    column = "skewness_adjusted_fisher_pearson"
    assert result.loc[config.FEATURES[0], column] == pytest.approx(scipy_skew(values, bias=False))
    assert result.loc[config.FEATURES[0], "bias"] == False
    assert pd.isna(result.loc[config.FEATURES[1], column])
    assert result.loc[config.FEATURES[1], "status"] == "constant"


def test_describe_features_reports_population_and_sample_standard_deviation():
    values = np.arange(6.0)
    result = eda.describe_features(np.column_stack((values, 10 * values))).set_index("feature")
    assert result.loc[config.FEATURES[0], "std_ddof0"] == pytest.approx(np.std(values, ddof=0))
    assert result.loc[config.FEATURES[0], "std_sample"] == pytest.approx(np.std(values, ddof=1))


@pytest.mark.parametrize(
    ("function", "X_train", "message"),
    [
        (eda.correlation, np.ones(3), "shape"),
        (eda.correlation, np.array([[1.0, np.nan], [2.0, 3.0]]), "hữu hạn"),
        (eda.skewness, np.ones((2, 2)), "N >= 3"),
        (eda.skewness, np.array([[1.0, 2.0], [np.inf, 3.0], [2.0, 4.0]]), "hữu hạn"),
        (eda.describe_features, np.array([[1.0, np.inf], [2.0, 3.0]]), "hữu hạn"),
    ],
)
def test_eda_rejects_bad_shape_and_nonfinite_data(function, X_train, message):
    with pytest.raises(ValueError, match=message):
        function(X_train)


def test_core_eda_has_no_kde_peak_scan():
    assert not hasattr(eda, "kde_peaks")

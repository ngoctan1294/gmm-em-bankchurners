"""Kiểm tra bốn preprocessing candidates và fit Train-only."""

import inspect

import numpy as np
import pytest

from src.step1_preprocessing.scale import SCALER_METHODS, compare_scalers, standardize


def test_compare_scalers_uses_one_train_and_reports_scaler_statistics():
    X_train = np.array([[1.0, 100.0], [3.0, 300.0], [5.0, 500.0], [7.0, 700.0]])
    result = compare_scalers(X_train)
    assert tuple(result["transformed"]) == SCALER_METHODS == ("raw", "standard", "minmax", "robust")
    np.testing.assert_array_equal(result["transformed"]["raw"], X_train)
    np.testing.assert_allclose(result["transformed"]["standard"].mean(axis=0), 0.0, atol=1e-14)
    np.testing.assert_allclose(result["transformed"]["standard"].std(axis=0, ddof=0), 1.0, atol=1e-14)
    np.testing.assert_allclose(result["transformed"]["minmax"].min(axis=0), 0.0, atol=1e-14)
    np.testing.assert_allclose(result["transformed"]["minmax"].max(axis=0), 1.0, atol=1e-14)
    np.testing.assert_allclose(np.median(result["transformed"]["robust"], axis=0), 0.0, atol=1e-14)
    assert len(result["scale_stats"]) == 4 * X_train.shape[1]
    assert set(result["scale_stats"]["method"]) == set(SCALER_METHODS)


def test_scalers_fit_on_train_before_transforming_test_outlier():
    X_train = np.array([[1.0, 100.0], [3.0, 300.0], [5.0, 500.0], [7.0, 700.0]])
    X_test = np.array([[1000.0, 100000.0]])
    transformed, scaler = standardize(X_train, method="minmax")
    assert scaler.n_samples_seen_ == len(X_train)
    assert np.all(scaler.transform(X_test) > 1.0)
    np.testing.assert_array_equal(scaler.data_max_, X_train.max(axis=0))
    assert transformed.shape == X_train.shape


def test_standardize_rejects_bad_method_shape_and_nonfinite_data():
    with pytest.raises(ValueError, match="method phải thuộc"):
        standardize(np.ones((4, 2)), method="zscore")
    with pytest.raises(ValueError, match="shape"):
        standardize(np.ones(4), method="standard")
    with pytest.raises(ValueError, match="hữu hạn"):
        standardize(np.array([[1.0, np.inf], [2.0, 3.0]]), method="robust")


def test_standardize_api_never_accepts_test_as_fit_input():
    assert list(inspect.signature(standardize).parameters) == ["X_train", "method"]


@pytest.mark.parametrize(
    ("X_train", "message"),
    [
        (np.ones((1, 2)), "N >= 2"),
        (np.array([[1.0, 2.0], [2.0, np.nan]]), "hữu hạn"),
    ],
)
def test_compare_scalers_rejects_invalid_data(X_train, message):
    with pytest.raises(ValueError, match=message):
        compare_scalers(X_train)

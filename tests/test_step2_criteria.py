"""Kiểm tra tiêu chí Step 2/2B bằng dữ liệu tổng hợp."""
import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

import config
from src.step1_preprocessing.scale import standardize
from src.step2_model_selection import criteria
from src.step2_model_selection.grid import grid_bic


@pytest.fixture(autouse=True)
def limit_threads():
    """Giữ các lần fit nhỏ ổn định về thời gian trên máy nhiều lõi."""
    with threadpool_limits(limits=1):
        yield


def _data():
    """Tạo hai nhóm với thang đo khác nhau để kiểm tra scaler theo fold."""
    rng = np.random.default_rng(72)
    return np.vstack([rng.normal([10, 100], [2, 15], size=(60, 2)),
                      rng.normal([20, 250], [3, 25], size=(60, 2))])


class FixedPosterior(BaseEstimator):
    """Model nhỏ cung cấp posterior cố định để kiểm tra công thức."""

    def __init__(self, probabilities):
        self.weights_ = np.ones(probabilities.shape[1]) / probabilities.shape[1]
        self.probabilities = probabilities

    def fit(self, X):
        return self

    def predict_proba(self, X):
        return self.probabilities

    def bic(self, X):
        return 12.0


def test_icl_and_certainty_with_overlap_ties_and_empty_cluster():
    """Kiểm tra ICL-MAP, ngưỡng nghiêm ngặt và cụm MAP rỗng."""
    gamma = np.array([[0.9, 0.1, 0], [0.5, 0.5, 0], [0.2, 0.8, 0]])
    model = FixedPosterior(gamma)
    Z = np.ones((3, 2))
    result = criteria.assignment_certainty(model, Z)
    # STEP 1: Hòa MAP chọn cột đầu; xác suất đúng 0,8 không tính là vùng biên.
    np.testing.assert_array_equal(result["cluster_counts"], [2, 1, 0])
    assert result["min_cluster_count"] == result["min_cluster_ratio"] == 0
    assert result["mean_uncertainty"] == pytest.approx(np.mean([0.1, 0.5, 0.2]))
    assert result["p10_max_gamma"] == pytest.approx(np.quantile([0.9, 0.5, 0.8], 0.1))
    assert result["border_ratio"] == pytest.approx(1 / 3)
    assert criteria.icl_map(model, Z) == pytest.approx(12 - 2 * np.log([0.9, 0.5, 0.8]).sum())


def test_single_component_and_invalid_posterior():
    """K=1 có uncertainty bằng 0 và ICL bằng BIC."""
    Z = np.ones((4, 2))
    model = FixedPosterior(np.ones((4, 1)))
    assert criteria.icl_map(model, Z) == 12
    assert criteria.assignment_certainty(model, Z)["mean_uncertainty"] == 0
    with pytest.raises(ValueError, match="xác suất"):
        criteria.assignment_certainty(FixedPosterior(np.full((4, 2), 0.2)), Z)


def test_cv_fits_scaler_on_fold_train_and_reuses_splits(monkeypatch):
    """Mỗi candidate nhận cùng fold và scaler chỉ thấy các dòng fold-train."""
    monkeypatch.setattr(config, "CV_FOLDS", 3)
    X = _data()
    seen = []

    def capture_standardize(values, method):
        seen.append(values.copy())
        return standardize(values, method)

    monkeypatch.setattr(criteria, "standardize", capture_standardize)
    first = criteria.cv_loglik(X, 1, "full", 1)
    second = criteria.cv_loglik(X, 2, "full", 1)
    splits = list(KFold(3, shuffle=True, random_state=config.SEED).split(X))
    for i, (train_idx, validation_idx) in enumerate(splits):
        np.testing.assert_array_equal(seen[i], X[train_idx])
        np.testing.assert_array_equal(seen[i + 3], X[train_idx])
        assert first["folds"].iloc[i]["n_validation"] == len(validation_idx)
    assert first["valid"] and second["valid"]
    assert first["mean_log_likelihood"] == pytest.approx(first["folds"]["mean_log_likelihood"].mean())
    assert first["std_log_likelihood"] == pytest.approx(first["folds"]["mean_log_likelihood"].std(ddof=1))


def test_cv_does_not_average_failed_folds(monkeypatch):
    """Fold chưa hội tụ giữ warning và không được dùng để tính CV tổng hợp."""
    monkeypatch.setattr(config, "CV_FOLDS", 3)
    monkeypatch.setattr(config, "MAX_ITER", 1)
    result = criteria.cv_loglik(_data(), 2, "full", 1)
    assert not result["valid"]
    assert result["mean_log_likelihood"] is result["std_log_likelihood"] is None
    assert result["folds"]["reason"].ne("").all()
    assert result["folds"]["warnings"].ne("").all()


def test_criteria_table_uses_grid_and_delta_within_covariance(monkeypatch):
    """Bảng ghép đúng grid, delta và từng fold CV cho full."""
    monkeypatch.setattr(config, "K_RANGE", range(1, 4))
    monkeypatch.setattr(config, "COV_TYPES", ("full", "diag"))
    monkeypatch.setattr(config, "CV_FOLDS", 3)
    X = _data()
    Z, _ = standardize(X, config.SCALER_CHOSEN)
    grid = grid_bic(Z, 1)
    result = criteria.criteria_table(X, Z, 1, grid=grid)
    table = result["table"]
    assert len(table) == 6 and len(result["cv_folds"]) == 18
    assert table["valid"].all()
    for covariance in config.COV_TYPES:
        part = table[table["covariance_type"] == covariance].set_index("K")
        assert np.isnan(part.loc[1, "delta_bic_prev"])
        assert part.loc[2, "delta_bic_prev"] == pytest.approx(part.loc[1, "bic"] - part.loc[2, "bic"])
        np.testing.assert_allclose(part["bic_minus_min"], part["bic"] - part["bic"].min())
    with pytest.raises(ValueError, match="preprocessing"):
        criteria.criteria_table(X, Z + 1, 1, grid=grid)
    with pytest.raises(ValueError, match="Model cache"):
        criteria.criteria_table(X, Z, 2, grid=grid)


def test_cv_rejects_nonfinite_and_short_input():
    """Chặn dữ liệu không hữu hạn và số mẫu không đủ chia fold."""
    with pytest.raises(ValueError):
        criteria.cv_loglik(np.array([[np.nan, 1.0]] * 10), 1, "full", 1)
    with pytest.raises(ValueError):
        criteria.cv_loglik(np.ones((2, 2)), 1, "full", 1)

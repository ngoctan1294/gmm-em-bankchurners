"""EM tự cài khớp sklearn (cùng tham số → cùng score, predict_proba, bic)."""
import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

import config
from src.shared.models import icl_map, make_gmm, make_kmeans, sort_by_feature


@pytest.mark.skip(reason="chưa cài đặt")
def test_match_sklearn():
    pass


def _fitted_gmm():
    """Tạo GMM hai chiều cố định để kiểm tra helper, không dùng dữ liệu dự án."""
    rng = np.random.RandomState(31)
    X = np.vstack([
        rng.normal(loc=[-2.0, 2.0], scale=[0.7, 0.5], size=(80, 2)),
        rng.normal(loc=[2.0, -1.0], scale=[0.6, 0.8], size=(80, 2)),
    ])
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    model = make_gmm(2, n_init=3, seed=13).fit(Z)
    return X, Z, scaler, model


def test_model_factories_use_config_and_overrides():
    """Factories tôn trọng config, seed và override nhưng chưa fit estimator."""
    gmm = make_gmm(3, cov_type="diag", seed=7, tol=2e-4, reg_covar=3e-5)
    params = gmm.get_params()
    assert params["n_components"] == 3
    assert params["covariance_type"] == "diag"
    assert params["n_init"] == config.N_INIT
    assert params["init_params"] == config.INIT_PARAMS
    assert params["max_iter"] == config.MAX_ITER
    assert params["random_state"] == 7
    assert params["tol"] == 2e-4
    assert params["reg_covar"] == 3e-5
    assert not hasattr(gmm, "means_")

    kmeans = make_kmeans(4, n_init=12, seed=9)
    assert kmeans.get_params()["n_clusters"] == 4
    assert kmeans.get_params()["n_init"] == 12
    assert kmeans.get_params()["random_state"] == 9
    assert not hasattr(kmeans, "cluster_centers_")


def test_sort_by_feature_returns_order_without_mutating_model():
    """Permutation theo feature gốc ổn định và không làm đổi estimator đã fit."""
    _, Z, scaler, model = _fitted_gmm()
    original_means = model.means_.copy()
    original_weights = model.weights_.copy()
    original_covariances = model.covariances_.copy()
    original_probabilities = model.predict_proba(Z)
    expected = np.argsort(scaler.inverse_transform(original_means)[:, 1], kind="stable")

    returned_model, order = sort_by_feature(model, scaler, feat_idx=1)

    assert returned_model is model
    np.testing.assert_array_equal(order, expected)
    np.testing.assert_array_equal(np.sort(order), np.arange(model.n_components))
    np.testing.assert_array_equal(model.means_, original_means)
    np.testing.assert_array_equal(model.weights_, original_weights)
    np.testing.assert_array_equal(model.covariances_, original_covariances)
    np.testing.assert_allclose(model.predict_proba(Z), original_probabilities, rtol=0, atol=0)


def test_icl_map_matches_definition_and_k1_correction():
    """ICL-MAP dùng BIC−2Σlog(max γ); K=1 correction bằng 0."""
    _, Z, _, model = _fitted_gmm()
    probabilities = model.predict_proba(Z)
    expected = model.bic(Z) - 2.0 * np.log(probabilities.max(axis=1)).sum()
    assert icl_map(model, Z) == pytest.approx(expected, rel=1e-13, abs=1e-10)

    one_component = make_gmm(1, n_init=1, seed=3).fit(Z)
    assert icl_map(one_component, Z) == pytest.approx(one_component.bic(Z), rel=0, abs=1e-10)


@pytest.mark.parametrize("kwargs", [
    {"k": 0},
    {"k": 2, "cov_type": "invalid"},
    {"k": 2, "n_init": 0},
])
def test_make_gmm_rejects_invalid_configuration(kwargs):
    """Factory báo lỗi sớm với K, covariance type hoặc n_init không hợp lệ."""
    with pytest.raises(ValueError):
        make_gmm(**kwargs)

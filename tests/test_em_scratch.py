"""Kiểm chứng số học cho EM tự cài: công thức, chuẩn hóa và trường hợp biên."""
import math

import numpy as np
import pytest

from src.shared import em_scratch


def test_hand_calculation():
    """Đối chiếu một E-step và M-step 1D với phép tính tay có trọng số."""
    X = np.array([[-1.0], [0.0], [1.0], [2.0], [3.0]])
    weights = np.array([0.4, 0.6])
    means = np.array([[-0.5], [2.0]])
    covs = np.array([[[1.5]], [[0.75]]])

    mean_ll, gamma = em_scratch.e_step(X, weights, means, covs)
    component_log_prob = np.column_stack([
        math.log(weights[k])
        - 0.5 * (math.log(2.0 * math.pi * covs[k, 0, 0])
                 + (X[:, 0] - means[k, 0]) ** 2 / covs[k, 0, 0])
        for k in range(2)
    ])
    row_max = component_log_prob.max(axis=1)
    expected_log_prob = row_max + np.log(np.exp(component_log_prob - row_max[:, None]).sum(axis=1))
    expected_gamma = np.exp(component_log_prob - expected_log_prob[:, None])
    np.testing.assert_allclose(mean_ll, expected_log_prob.mean(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gamma, expected_gamma, rtol=1e-12, atol=1e-12)

    fixed_gamma = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    fixed_X = np.array([[0.0], [2.0], [4.0]])
    got_weights, got_means, got_covs = em_scratch.m_step(fixed_X, fixed_gamma, reg_covar=0.0)
    expected_weights = np.array([0.5, 0.5])
    expected_means = np.array([[2.0 / 3.0], [10.0 / 3.0]])
    expected_covs = np.array([[[8.0 / 9.0]], [[8.0 / 9.0]]])
    np.testing.assert_allclose(got_weights, expected_weights, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got_means, expected_means, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got_covs, expected_covs, rtol=1e-12, atol=1e-12)


def test_loglik_monotone():
    """Với dữ liệu không suy biến và reg=0, EM không làm giảm mean LL đáng kể."""
    rng = np.random.RandomState(17)
    left = rng.multivariate_normal([-2.0, 0.5], [[1.2, 0.25], [0.25, 0.7]], size=90)
    right = rng.multivariate_normal([2.5, -0.5], [[0.8, -0.1], [-0.1, 1.1]], size=90)
    X = np.vstack([left, right])
    result = em_scratch.fit(
        X, k=2, n_init=3, max_iter=100, tol=1e-8, reg_covar=0.0, seed=23
    )
    history = np.asarray(result["ll_history"])
    assert result["n_iter"] == len(history) - 1
    assert history.size >= 2
    assert np.isfinite(history).all()
    assert np.all(np.diff(history) >= -1e-8)


def test_responsibilities_sum_to_one():
    """γ có shape (N,K), hữu hạn, không âm và mỗi hàng tổng bằng một."""
    X = np.array([[-2.0, 0.0], [-0.5, 1.0], [1.0, -1.0], [2.5, 0.5]])
    weights = np.array([0.3, 0.7])
    means = np.array([[-1.0, 0.2], [1.5, -0.1]])
    covs = np.array([np.eye(2), [[1.5, 0.2], [0.2, 0.8]]])
    _, gamma = em_scratch.e_step(X, weights, means, covs)
    assert gamma.shape == (X.shape[0], weights.size)
    assert np.isfinite(gamma).all()
    assert np.all(gamma >= 0)
    np.testing.assert_allclose(gamma.sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)

    _, one_component = em_scratch.e_step(X, np.ones(1), X.mean(axis=0)[None], np.eye(2)[None])
    np.testing.assert_array_equal(one_component, np.ones((X.shape[0], 1)))

    with pytest.raises(ValueError, match="xác định dương"):
        em_scratch.log_gaussian(X, np.zeros(2), np.array([[1.0, 2.0], [2.0, 1.0]]))


def test_k1_closed_form():
    """Với K=1 và reg=0, M-step cho nghiệm đóng của Gaussian toàn mẫu."""
    X = np.array([
        [-2.0, 0.5], [-1.0, 2.0], [0.0, -1.0], [1.0, 1.5],
        [2.0, -0.5], [3.0, 0.0],
    ])
    result = em_scratch.fit(X, k=1, n_init=2, max_iter=20, tol=1e-10, reg_covar=0.0, seed=5)
    expected_mean = X.mean(axis=0)
    centered = X - expected_mean
    expected_cov = centered.T @ centered / X.shape[0]
    np.testing.assert_allclose(result["weights"], np.ones(1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result["means"][0], expected_mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result["covs"][0], expected_cov, rtol=1e-12, atol=1e-12)
    assert result["converged"]
    assert result["n_iter"] == len(result["ll_history"]) - 1


def test_empty_component_is_reported():
    """M-step từ responsibility có cụm rỗng phải báo lỗi rõ ràng."""
    X = np.array([[0.0], [1.0], [2.0]])
    gamma = np.column_stack([np.ones(3), np.zeros(3)])
    with pytest.raises(ValueError, match="cụm rỗng"):
        em_scratch.m_step(X, gamma)

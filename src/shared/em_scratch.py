"""EM tự cài bằng NumPy (dùng cho tests và lịch sử LL ở diagnostics; mô hình chính dùng sklearn).

Công thức theo MML ch.11 và Bishop §9.2. Chỉ cài kiểu 'full'.
Ký hiệu: N mẫu, d chiều, K cụm; weights (K,), means (K,d), covs (K,d,d), gamma (N,K).
"""
import math

import numpy as np
from scipy.special import logsumexp


def log_gaussian(X, mu, Sigma):
    """log N(x | μ, Σ) cho mọi điểm: −½ [d·ln 2π + ln|Σ| + (x−μ)ᵀ Σ⁻¹ (x−μ)].

    Args:
        X (ndarray N×d): dữ liệu.
        mu (ndarray d): vector trung bình.
        Sigma (ndarray d×d): ma trận hiệp phương sai (xác định dương).

    Returns:
        ndarray N: log mật độ của từng điểm.
    """
    d = X.shape[1]
    diff = X - mu
    _, logdet = np.linalg.slogdet(Sigma)
    mahal2 = np.sum(diff * np.linalg.solve(Sigma, diff.T).T, axis=1)   # khoảng cách Mahalanobis bình phương
    return -0.5 * (d * math.log(2 * math.pi) + logdet + mahal2)


def _weighted_log_prob(X, weights, means, covs):
    """a[i,k] = ln π_k + ln N(x_i | μ_k, Σ_k).

    Args:
        X (ndarray N×d): dữ liệu.
        weights (ndarray K): trọng số π.
        means (ndarray K×d): tâm μ.
        covs (ndarray K×d×d): hiệp phương sai Σ.

    Returns:
        ndarray N×K: log của tử số Bayes.
    """
    return np.column_stack([np.log(w) + log_gaussian(X, m, S) for w, m, S in zip(weights, means, covs)])


def e_step(X, weights, means, covs):
    """E-step: tính γ bằng log-sum-exp (tránh underflow).

    Args:
        X (ndarray N×d): dữ liệu.
        weights (ndarray K), means (ndarray K×d), covs (ndarray K×d×d): tham số hiện tại.

    Returns:
        tuple: (mean_ll, gamma)
            mean_ll (float): log-likelihood trung bình mỗi mẫu tại tham số hiện tại.
            gamma (ndarray N×K): xác suất hậu nghiệm, mỗi hàng cộng = 1.
    """
    a = _weighted_log_prob(X, weights, means, covs)
    log_p = logsumexp(a, axis=1)                 # ln p(x_i)
    gamma = np.exp(a - log_p[:, None])           # mỗi hàng cộng = 1
    return float(log_p.mean()), gamma


def m_step(X, gamma, reg_covar=1e-5):
    """M-step: cập nhật π, μ, Σ từ γ (MLE có trọng số), cộng reg_covar·I vào Σ.

    Args:
        X (ndarray N×d): dữ liệu.
        gamma (ndarray N×K): trách nhiệm từ E-step.
        reg_covar (float): số cộng vào đường chéo Σ để tránh suy biến.

    Returns:
        tuple: (weights K, means K×d, covs K×d×d).
    """
    n, d = X.shape
    nk = gamma.sum(axis=0) + 10 * np.finfo(float).eps        # như sklearn, tránh chia 0
    weights = nk / n
    means = (gamma.T @ X) / nk[:, None]
    covs = np.empty((gamma.shape[1], d, d))
    for k in range(gamma.shape[1]):
        diff = X - means[k]
        covs[k] = (gamma[:, [k]] * diff).T @ diff / nk[k] + reg_covar * np.eye(d)
    return weights, means, covs


def kmeans_init(X, k, rng, max_iter=100):
    """Khởi tạo γ one-hot: K-Means++ chọn tâm rồi lặp Lloyd (tương đương init_params='kmeans').

    Args:
        X (ndarray N×d): dữ liệu.
        k (int): số cụm.
        rng (np.random.RandomState): bộ sinh số ngẫu nhiên.
        max_iter (int): số vòng Lloyd tối đa.

    Returns:
        ndarray N×K: γ one-hot theo nhãn K-Means.
    """
    n = X.shape[0]
    centers = [X[rng.randint(n)]]
    d2 = ((X - centers[0]) ** 2).sum(1)
    for _ in range(1, k):
        idx = rng.choice(n, p=d2 / d2.sum()) if d2.sum() > 0 else rng.randint(n)
        centers.append(X[idx])
        d2 = np.minimum(d2, ((X - X[idx]) ** 2).sum(1))
    centers = np.array(centers, dtype=float)
    for _ in range(max_iter):
        labels = ((X[:, None, :] - centers[None]) ** 2).sum(2).argmin(1)
        new = np.array([X[labels == j].mean(0) if np.any(labels == j) else centers[j] for j in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    labels = ((X[:, None, :] - centers[None]) ** 2).sum(2).argmin(1)
    gamma = np.zeros((n, k))
    gamma[np.arange(n), labels] = 1.0
    return gamma


def fit(X, k, n_init=10, max_iter=300, tol=1e-3, reg_covar=1e-5, seed=42):
    """Chạy EM n_init lần, giữ lần có log-likelihood cao nhất.

    Args:
        X (ndarray N×d): dữ liệu (đã chuẩn hóa).
        k (int): số cụm.
        n_init (int): số lần khởi tạo.
        max_iter (int): số vòng EM tối đa mỗi lần.
        tol (float): dừng khi |ΔLL trung bình| < tol.
        reg_covar (float): số cộng vào đường chéo Σ.
        seed (int): seed của bộ sinh ngẫu nhiên.

    Returns:
        dict: weights, means, covs, ll_history (list, phải không giảm), n_iter, converged, mean_ll.
    """
    rng = np.random.RandomState(seed)
    best = None
    for _ in range(n_init):
        weights, means, covs = m_step(X, kmeans_init(X, k, rng), reg_covar)
        prev, history, converged, it = -np.inf, [], False, 0
        for it in range(1, max_iter + 1):
            ll, gamma = e_step(X, weights, means, covs)
            history.append(ll)
            weights, means, covs = m_step(X, gamma, reg_covar)
            if abs(ll - prev) < tol:
                converged = True
                break
            prev = ll
        final_ll, _ = e_step(X, weights, means, covs)
        if best is None or final_ll > best["mean_ll"]:
            best = {"weights": weights, "means": means, "covs": covs, "ll_history": history + [final_ll],
                    "n_iter": it, "converged": converged, "mean_ll": final_ll}
    return best

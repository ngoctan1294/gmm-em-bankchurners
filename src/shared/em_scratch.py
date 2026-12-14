"""EM tự cài bằng NumPy (dùng cho tests và em_trace; mô hình chính dùng sklearn).

Công thức theo MML ch.11 và Bishop §9.2."""
import numpy as np


def log_gaussian(X, mu, Sigma):
    """log N(x | μ, Σ) cho mọi điểm, dùng slogdet và Mahalanobis."""
    raise NotImplementedError


def e_step(X, weights, means, covs):
    """Tính γ (N×k) bằng log-sum-exp; trả về (mean_ll, gamma)."""
    raise NotImplementedError


def m_step(X, gamma, reg_covar):
    """Cập nhật π, μ, Σ từ γ (MLE có trọng số) + reg_covar·I."""
    raise NotImplementedError


def fit(X, k, n_init, max_iter, tol, reg_covar, seed):
    """Vòng lặp EM, khởi tạo K-Means, giữ lần chạy có LL cao nhất, lưu lịch sử LL."""
    raise NotImplementedError

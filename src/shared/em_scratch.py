"""EM tự cài bằng NumPy (dùng cho tests và em_trace; mô hình chính dùng sklearn).

Công thức theo MML ch.11 và Bishop §9.2. Chỉ cài covariance ``full``.
Ký hiệu: N mẫu, D chiều, K cụm; weights (K,), means (K,D), covs (K,D,D), gamma (N,K).
"""
import math

import numpy as np
from scipy.special import logsumexp


def _as_matrix(X, name="X"):
    """Đổi đầu vào thành ma trận float hữu hạn, đồng thời kiểm tra N và D khác 0."""
    array = np.asarray(X, dtype=float)
    if array.ndim != 2 or 0 in array.shape:
        raise ValueError(f"{name} phải có shape (N, D), với N, D > 0; nhận {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} phải chỉ chứa giá trị hữu hạn")
    return array


def _validate_covariance(Sigma, dimension):
    """Kiểm tra covariance full đối xứng và xác định dương."""
    covariance = np.asarray(Sigma, dtype=float)
    if covariance.shape != (dimension, dimension):
        raise ValueError(f"Sigma phải có shape ({dimension}, {dimension}); nhận {covariance.shape}")
    if not np.isfinite(covariance).all():
        raise ValueError("Sigma phải chỉ chứa giá trị hữu hạn")
    if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12):
        raise ValueError("Sigma phải đối xứng")
    # STEP 1: Cholesky xác nhận Σ xác định dương và cung cấp log|Σ| ổn định.
    try:
        chol = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Sigma phải xác định dương") from exc
    logdet = 2.0 * np.log(np.diag(chol)).sum()
    return covariance, chol, float(logdet)


def log_gaussian(X, mu, Sigma):
    """Tính log N(x | μ, Σ) cho N điểm.

    Parameters
    ----------
    X : array-like, shape (N, D)
        Các quan sát hữu hạn.
    mu : array-like, shape (D,)
        Trung bình Gaussian.
    Sigma : array-like, shape (D, D)
        Covariance đối xứng, xác định dương.

    Returns
    -------
    numpy.ndarray, shape (N,)
        Log mật độ theo công thức ``-0.5 * [D log(2π) + log|Σ| + δᵀΣ⁻¹δ]``.

    Raises
    ------
    ValueError
        Nếu shape, giá trị hữu hạn hoặc điều kiện xác định dương không hợp lệ.
    """
    X = _as_matrix(X)
    mean = np.asarray(mu, dtype=float)
    if mean.shape != (X.shape[1],) or not np.isfinite(mean).all():
        raise ValueError(f"mu phải hữu hạn và có shape ({X.shape[1]},)")
    _, chol, logdet = _validate_covariance(Sigma, X.shape[1])

    # STEP 2: Giải L y = (x - μ)ᵀ với Σ = L Lᵀ; ||y||² là Mahalanobis².
    diff = X - mean
    whitened = np.linalg.solve(chol, diff.T)
    mahalanobis_squared = np.sum(whitened * whitened, axis=0)
    dimension = X.shape[1]
    return -0.5 * (dimension * math.log(2.0 * math.pi) + logdet + mahalanobis_squared)


def _weighted_log_prob(X, weights, means, covs):
    """Tính a[i,k] = log(π_k) + log N(x_i | μ_k, Σ_k); trả về ma trận (N,K)."""
    X = _as_matrix(X)
    weights = np.asarray(weights, dtype=float)
    means = np.asarray(means, dtype=float)
    covs = np.asarray(covs, dtype=float)
    if weights.ndim != 1 or weights.size == 0:
        raise ValueError("weights phải là vector có ít nhất một thành phần")
    k = weights.size
    if means.shape != (k, X.shape[1]):
        raise ValueError(f"means phải có shape ({k}, {X.shape[1]}); nhận {means.shape}")
    if covs.shape != (k, X.shape[1], X.shape[1]):
        raise ValueError(f"covs phải có shape ({k}, {X.shape[1]}, {X.shape[1]}); nhận {covs.shape}")
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Mọi mixture weight phải hữu hạn và dương")
    if not np.isclose(weights.sum(), 1.0, rtol=1e-10, atol=1e-12):
        raise ValueError("Mixture weights phải có tổng bằng 1")
    if not np.isfinite(means).all():
        raise ValueError("means phải chỉ chứa giá trị hữu hạn")

    # STEP 1: Từng cột ứng với một Gaussian; thứ tự cột giữ nguyên thứ tự thành phần.
    return np.column_stack([
        math.log(weight) + log_gaussian(X, mean, covariance)
        for weight, mean, covariance in zip(weights, means, covs)
    ])


def e_step(X, weights, means, covs):
    """Tính posterior responsibility γ và mean log-likelihood bằng log-sum-exp.

    Parameters
    ----------
    X : array-like, shape (N, D)
        Dữ liệu quan sát.
    weights, means, covs : array-like
        Tham số mixture lần lượt có shape (K,), (K,D), (K,D,D).

    Returns
    -------
    tuple[float, numpy.ndarray]
        ``(mean_ll, gamma)``; ``gamma`` có shape (N,K), mỗi hàng tổng bằng 1.
    """
    X = _as_matrix(X)
    a = _weighted_log_prob(X, weights, means, covs)

    # STEP 1: log p(xᵢ) = logsumexpₖ(aᵢₖ) ổn định với xác suất rất nhỏ.
    log_p = logsumexp(a, axis=1)
    gamma = np.exp(a - log_p[:, None])
    return float(log_p.mean()), gamma


def m_step(X, gamma, reg_covar=1e-5):
    """Cập nhật π, μ, Σ theo weighted MLE và cộng ``reg_covar * I``.

    Parameters
    ----------
    X : array-like, shape (N, D)
        Dữ liệu quan sát hữu hạn.
    gamma : array-like, shape (N, K)
        Responsibility không âm, mỗi hàng tổng bằng 1 và mọi cụm có khối lượng dương.
    reg_covar : float, mặc định 1e-5
        Regularization không âm, cùng đơn vị bình phương của feature.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        ``weights (K,), means (K,D), covs (K,D,D)``.

    Raises
    ------
    ValueError
        Nếu gamma sai shape/chuẩn hóa, có cụm rỗng hoặc regularization không hợp lệ.
    """
    X = _as_matrix(X)
    gamma = np.asarray(gamma, dtype=float)
    if gamma.ndim != 2 or gamma.shape[0] != X.shape[0] or gamma.shape[1] == 0:
        raise ValueError(f"gamma phải có shape (N, K), N={X.shape[0]} và K > 0")
    if not np.isfinite(gamma).all() or np.any(gamma < 0):
        raise ValueError("gamma phải hữu hạn và không âm")
    if not np.allclose(gamma.sum(axis=1), 1.0, rtol=1e-8, atol=1e-10):
        raise ValueError("Mỗi hàng gamma phải có tổng bằng 1")
    if not np.isscalar(reg_covar) or not np.isfinite(reg_covar) or reg_covar < 0:
        raise ValueError("reg_covar phải là số hữu hạn không âm")

    # STEP 1: N_k là khối lượng posterior; cụm rỗng không có MLE xác định nên báo lỗi.
    n, d = X.shape
    nk = gamma.sum(axis=0)
    if np.any(nk <= np.finfo(float).eps * n):
        empty = np.flatnonzero(nk <= np.finfo(float).eps * n).tolist()
        raise ValueError(f"Không thể cập nhật cụm rỗng hoặc gần rỗng: index {empty}")
    weights = nk / n
    means = (gamma.T @ X) / nk[:, None]

    # STEP 2: Tính covariance có trọng số; phép nhân broadcast áp gamma[:, k] theo từng hàng.
    covs = np.empty((gamma.shape[1], d, d), dtype=float)
    identity = np.eye(d)
    for k in range(gamma.shape[1]):
        diff = X - means[k]
        covs[k] = (gamma[:, [k]] * diff).T @ diff / nk[k] + reg_covar * identity
    return weights, means, covs


def _repair_empty_labels(X, centers, labels, k):
    """Chuyển điểm từ cụm có nhiều mẫu nhất để mỗi cụm khởi tạo đều có đại diện."""
    labels = labels.copy()
    counts = np.bincount(labels, minlength=k)
    distances = ((X - centers[labels]) ** 2).sum(axis=1)
    for empty in np.flatnonzero(counts == 0):
        # STEP 1: Chọn điểm xa tâm nhất trong cụm còn nhiều hơn một mẫu.
        candidates = np.flatnonzero(counts[labels] > 1)
        if candidates.size == 0:
            raise ValueError("Không thể sửa cụm rỗng: cần ít nhất K mẫu")
        idx = candidates[np.argmax(distances[candidates])]
        donor = labels[idx]
        labels[idx] = empty
        counts[donor] -= 1
        counts[empty] += 1
    return labels


def kmeans_init(X, k, rng, max_iter=100):
    """Khởi tạo γ one-hot bằng K-Means++ và Lloyd, sửa cụm rỗng có quy tắc.

    Parameters
    ----------
    X : array-like, shape (N, D)
        Dữ liệu hữu hạn.
    k : int
        Số cụm thỏa ``1 <= k <= N``.
    rng : numpy.random.RandomState hoặc numpy.random.Generator
        Bộ sinh số ngẫu nhiên đã seed để kết quả lặp lại được.
    max_iter : int, mặc định 100
        Số vòng Lloyd tối đa, số nguyên dương.

    Returns
    -------
    numpy.ndarray, shape (N, K)
        Responsibility one-hot khởi tạo.
    """
    X = _as_matrix(X)
    n = X.shape[0]
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= n:
        raise ValueError(f"k phải là số nguyên trong [1, N={n}]")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter phải là số nguyên dương")
    if not hasattr(rng, "choice") or not (hasattr(rng, "randint") or hasattr(rng, "integers")):
        raise ValueError("rng phải hỗ trợ choice và randint/integers")

    # STEP 1: K-Means++ chọn tâm theo bình phương khoảng cách gần nhất.
    randint = rng.randint if hasattr(rng, "randint") else rng.integers
    centers = [X[randint(n)].copy()]
    d2 = ((X - centers[0]) ** 2).sum(axis=1)
    for _ in range(1, k):
        if d2.sum() > 0:
            idx = rng.choice(n, p=d2 / d2.sum())
        else:
            idx = randint(n)
        centers.append(X[idx].copy())
        d2 = np.minimum(d2, ((X - X[idx]) ** 2).sum(axis=1))
    centers = np.asarray(centers, dtype=float)

    # STEP 2: Lặp Lloyd; empty clusters được sửa trước khi tính lại tâm.
    for _ in range(max_iter):
        distances = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = _repair_empty_labels(X, centers, distances.argmin(axis=1), k)
        new_centers = np.vstack([X[labels == j].mean(axis=0) for j in range(k)])
        if np.allclose(new_centers, centers, rtol=1e-8, atol=1e-10):
            centers = new_centers
            break
        centers = new_centers

    # STEP 3: Gán lại theo tâm cuối cùng, rồi sửa tie-induced empty cluster.
    distances = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    labels = _repair_empty_labels(X, centers, distances.argmin(axis=1), k)
    gamma = np.zeros((n, k), dtype=float)
    gamma[np.arange(n), labels] = 1.0
    return gamma


def fit(X, k, n_init=10, max_iter=300, tol=1e-3, reg_covar=1e-5, seed=42):
    """Ước lượng full-covariance GMM bằng nhiều lần EM và giữ LL cao nhất.

    Parameters
    ----------
    X : array-like, shape (N, D)
        Quan sát hữu hạn.
    k, n_init, max_iter : int
        Số cụm, số khởi tạo và số M-step tối đa; đều phải dương.
    tol : float
        Ngưỡng tuyệt đối thay đổi mean LL giữa hai trạng thái tham số liên tiếp.
    reg_covar : float
        Regularization covariance không âm.
    seed : int
        Seed gốc; mỗi lần khởi tạo dùng tiếp cùng RNG để tái lập toàn run.

    Returns
    -------
    dict
        ``weights (K,), means (K,D), covs (K,D,D), ll_history, n_iter,
        converged, mean_ll``. History bắt đầu tại ``Init`` (sau khởi tạo) và
        ghi mean LL sau mỗi M-step; ``n_iter`` là số M-step đã thực hiện.
    """
    X = _as_matrix(X)
    if isinstance(n_init, bool) or not isinstance(n_init, (int, np.integer)) or n_init < 1:
        raise ValueError("n_init phải là số nguyên dương")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter phải là số nguyên dương")
    if not np.isscalar(tol) or not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol phải là số hữu hạn dương")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= X.shape[0]:
        raise ValueError(f"k phải là số nguyên trong [1, N={X.shape[0]}]")

    rng = np.random.RandomState(seed)
    best = None
    for _ in range(n_init):
        gamma = kmeans_init(X, k, rng)
        weights, means, covs = m_step(X, gamma, reg_covar)
        init_ll, gamma = e_step(X, weights, means, covs)
        history = [init_ll]
        converged = False
        n_iter = 0

        # STEP 1: M-step updates parameters from current γ; E-step scores the updated parameters.
        for iteration in range(1, max_iter + 1):
            weights, means, covs = m_step(X, gamma, reg_covar)
            current_ll, gamma = e_step(X, weights, means, covs)
            history.append(current_ll)
            n_iter = iteration

            # STEP 2: Dừng theo hai mean LL sau cập nhật liên tiếp; không ép history tăng.
            if abs(current_ll - history[-2]) < tol:
                converged = True
                break

        result = {
            "weights": weights,
            "means": means,
            "covs": covs,
            "ll_history": history,
            "n_iter": n_iter,
            "converged": converged,
            "mean_ll": history[-1],
        }
        if best is None or result["mean_ll"] > best["mean_ll"]:
            best = result
    return best

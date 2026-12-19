"""Factories và tiện ích dùng chung cho GMM/K-Means và ánh xạ thứ tự cụm."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.utils.validation import check_is_fitted

import config


def _positive_integer(value, name):
    """Kiểm tra tham số số lượng phải là số nguyên dương, không nhận bool."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} phải là số nguyên dương")
    return int(value)


def make_gmm(k: int, cov_type: str = "full", n_init: int | None = None,
             seed: int | None = None, **overrides) -> GaussianMixture:
    """Tạo GaussianMixture chưa fit theo cấu hình đã duyệt.

    Parameters
    ----------
    k : int
        Số thành phần K, phải dương.
    cov_type : str
        Một trong ``full``, ``tied``, ``diag``, ``spherical``.
    n_init : int | None
        Số khởi tạo; None dùng ``config.N_INIT``.
    seed : int | None
        Seed; None dùng ``config.SEED``.
    **overrides
        Tham số GaussianMixture cần điều chỉnh rõ ràng trong thí nghiệm.

    Returns
    -------
    sklearn.mixture.GaussianMixture
        Estimator chưa huấn luyện.
    """
    k = _positive_integer(k, "k")
    valid_cov_types = {"full", "tied", "diag", "spherical"}
    if cov_type not in valid_cov_types:
        raise ValueError(f"cov_type phải thuộc {sorted(valid_cov_types)}")
    actual_n_init = config.N_INIT if n_init is None else _positive_integer(n_init, "n_init")
    actual_seed = config.SEED if seed is None else seed
    if isinstance(actual_seed, (bool, np.bool_)) or not isinstance(actual_seed, (int, np.integer)):
        raise ValueError("seed phải là số nguyên hoặc None")

    # STEP 1: Tập trung cấu hình dùng chung để các bước không lệch hyperparameter.
    params = dict(
        n_components=k,
        covariance_type=cov_type,
        n_init=actual_n_init,
        init_params=config.INIT_PARAMS,
        reg_covar=config.REG_COVAR,
        tol=config.TOL,
        max_iter=config.MAX_ITER,
        random_state=int(actual_seed),
    )
    params.update(overrides)
    return GaussianMixture(**params)


def make_kmeans(k: int, n_init: int = 10, seed: int | None = None) -> KMeans:
    """Tạo KMeans chưa fit cho baseline hoặc đối chứng.

    Parameters
    ----------
    k : int
        Số cụm K, phải dương.
    n_init : int
        Số khởi tạo K-Means, phải dương.
    seed : int | None
        Seed; None dùng ``config.SEED``.

    Returns
    -------
    sklearn.cluster.KMeans
        Estimator chưa huấn luyện.
    """
    k = _positive_integer(k, "k")
    n_init = _positive_integer(n_init, "n_init")
    actual_seed = config.SEED if seed is None else seed
    if isinstance(actual_seed, (bool, np.bool_)) or not isinstance(actual_seed, (int, np.integer)):
        raise ValueError("seed phải là số nguyên hoặc None")
    return KMeans(n_clusters=k, n_init=n_init, random_state=int(actual_seed))


def sort_by_feature(model: GaussianMixture, scaler, feat_idx: int = 1) -> tuple[GaussianMixture, np.ndarray]:
    """Tạo permutation cụm theo trung bình feature gốc tăng dần mà không sửa model.

    Parameters
    ----------
    model : sklearn.mixture.GaussianMixture
        GMM đã fit; thứ tự thành phần bên trong estimator được giữ nguyên.
    scaler : object
        Transformer đã fit, có ``inverse_transform`` trên các trung bình (K,D).
    feat_idx : int
        Vị trí feature trong ma trận gốc dùng để sắp xếp.

    Returns
    -------
    tuple[GaussianMixture, numpy.ndarray]
        Trả lại chính estimator không mutate và ``order`` shape (K,), là các
        chỉ số sklearn theo thứ tự hiển thị tăng dần. Ví dụ vị trí ``j`` trong
        thứ tự hiển thị lấy từ component sklearn ``order[j]``.

    Raises
    ------
    ValueError
        Nếu model chưa fit, transformer/feature không khớp hoặc index ngoài range.
    """
    check_is_fitted(model, attributes=["means_"])
    means = np.asarray(model.means_, dtype=float)
    if means.ndim != 2 or not np.isfinite(means).all():
        raise ValueError("model.means_ phải là ma trận hữu hạn (K, D)")
    if isinstance(feat_idx, (bool, np.bool_)) or not isinstance(feat_idx, (int, np.integer)):
        raise ValueError("feat_idx phải là số nguyên không âm")
    if not 0 <= feat_idx < means.shape[1]:
        raise ValueError(f"feat_idx phải nằm trong [0, {means.shape[1] - 1}]")
    if not callable(getattr(scaler, "inverse_transform", None)):
        raise ValueError("scaler phải cung cấp inverse_transform")

    # STEP 1: Chuyển tâm sang đơn vị gốc chỉ để xác định thứ tự; không hoán vị estimator.
    means_original = np.asarray(scaler.inverse_transform(means), dtype=float)
    if means_original.shape != means.shape or not np.isfinite(means_original).all():
        raise ValueError("scaler.inverse_transform phải trả ma trận hữu hạn cùng shape với means_")
    order = np.argsort(means_original[:, feat_idx], kind="stable")
    return model, order


def icl_map(model: GaussianMixture, Z) -> float:
    """Tính ICL-MAP = BIC − 2 Σᵢ log(maxₖ γᵢₖ), thấp hơn tốt hơn.

    Parameters
    ----------
    model : sklearn.mixture.GaussianMixture
        GMM đã fit trên cùng hệ đo với Z.
    Z : array-like, shape (N, D)
        Dữ liệu dùng tính BIC và posterior responsibility.

    Returns
    -------
    float
        ICL-MAP theo quy ước của Master Prompt; K=1 có correction bằng 0.
    """
    observations = np.asarray(Z, dtype=float)
    if observations.ndim != 2 or 0 in observations.shape or not np.isfinite(observations).all():
        raise ValueError("Z phải là ma trận hữu hạn, không rỗng, shape (N, D)")
    check_is_fitted(model, attributes=["weights_"])
    probabilities = np.asarray(model.predict_proba(observations), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[0] != observations.shape[0]:
        raise ValueError("predict_proba phải trả ma trận (N, K) khớp với Z")

    # STEP 1: Dùng posterior MAP correction đúng dấu; chặn log(0) do sai số số học.
    max_gamma = probabilities.max(axis=1)
    correction = -2.0 * np.log(np.maximum(max_gamma, 1e-300)).sum()
    return float(model.bic(observations) + correction)

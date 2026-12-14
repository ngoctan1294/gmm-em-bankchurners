"""Hàm dựng mô hình dùng chung: mọi lần tạo GMM và K-Means đi qua đây để không lệch cấu hình giữa các bước."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

import config


def make_gmm(k, cov_type="full", n_init=None, seed=None, **overrides):
    """GaussianMixture với cấu hình lấy từ config. overrides để đổi tol, reg_covar… trong thí nghiệm."""
    params = dict(
        n_components=k,
        covariance_type=cov_type,
        n_init=config.N_INIT if n_init is None else n_init,
        init_params=config.INIT_PARAMS,
        reg_covar=config.REG_COVAR,
        tol=config.TOL,
        max_iter=config.MAX_ITER,
        random_state=config.SEED if seed is None else seed,
    )
    params.update(overrides)
    return GaussianMixture(**params)


def make_kmeans(k, n_init=10, seed=None):
    """KMeans dùng cho baseline và đối chứng Z-score."""
    return KMeans(n_clusters=k, n_init=n_init, random_state=config.SEED if seed is None else seed)


def sort_by_feature(model, scaler, feat_idx=1):
    """Sắp các thành phần theo trung bình biến feat_idx (đơn vị gốc) tăng dần. Trả về (model, order).

    EM có K! nghiệm tương đương (Bishop tr. 434–435); cố định thứ tự để nhãn cụm 1–4 nhất quán
    trên mọi bảng và hình. Phải hoán vị cả precisions_cholesky_, nếu không predict_proba sai.
    """
    means_orig = scaler.inverse_transform(model.means_)
    order = np.argsort(means_orig[:, feat_idx])
    model.weights_ = model.weights_[order]
    model.means_ = model.means_[order]
    if model.covariance_type != "tied":          # tied: một ma trận dùng chung
        model.covariances_ = model.covariances_[order]
        model.precisions_ = model.precisions_[order]
        model.precisions_cholesky_ = model.precisions_cholesky_[order]
    return model, order


def icl_map(model, Z):
    """ICL = BIC − 2·Σᵢ ln(maxₖ γᵢₖ) (Biernacki, Celeux & Govaert 2000; như mclust). Thấp hơn tốt hơn."""
    max_gamma = model.predict_proba(Z).max(axis=1)
    return float(model.bic(Z) - 2.0 * np.log(np.maximum(max_gamma, 1e-300)).sum())

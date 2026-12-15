"""2A · Lưới Σ × k: mỗi ô là một lần chạy EM, rồi tính BIC/AIC/ICL."""
import pandas as pd

import config
from src.shared.models import icl_map, make_gmm

from .criteria import cv_loglik


def count_params(k, d, cov_type):
    """Số tham số tự do p = (k − 1) + k·d + p_Σ.

    Args:
        k (int): số cụm.
        d (int): số chiều.
        cov_type (str): "full" | "tied" | "diag" | "spherical".

    Returns:
        int: p (full k=4, d=2 → 23).
    """
    p_cov = {"full": k * d * (d + 1) // 2, "tied": d * (d + 1) // 2, "diag": k * d, "spherical": k}[cov_type]
    return (k - 1) + k * d + p_cov


def grid_bic(Z_train, n_init):
    """Lưới Σ × k: mỗi ô fit một GMM rồi tính BIC, AIC, ICL-MAP (backup B4).

    CV chỉ chạy ở cv_by_cov (k = K_CHOSEN), không chạy cho cả 32 ô.

    Args:
        Z_train (ndarray n×d): Train đã chuẩn hóa.
        n_init (int): số lần khởi tạo mỗi ô.

    Returns:
        DataFrame 32 dòng: cov, k, p, ll_total, bic, aic, icl, converged, n_iter.
    """
    n, d = Z_train.shape
    rows = []
    for cov in config.COV_TYPES:
        for k in config.K_RANGE:
            g = make_gmm(k, cov, n_init).fit(Z_train)
            rows.append({"cov": cov, "k": k, "p": count_params(k, d, cov), "ll_total": g.score(Z_train) * n,
                         "bic": g.bic(Z_train), "aic": g.aic(Z_train), "icl": icl_map(g, Z_train),
                         "converged": g.converged_, "n_iter": g.n_iter_})
    return pd.DataFrame(rows)


def cv_by_cov(X_train, k, n_init):
    """CV log-likelihood 5-fold của 4 kiểu Σ tại một k (Checklist #5).

    Args:
        X_train (ndarray n×d): Train, đơn vị gốc (scaler fit lại trong từng fold).
        k (int): số cụm.
        n_init (int): số lần khởi tạo.

    Returns:
        dict: {cov_type: (mean, std)}.
    """
    return {cov: cv_loglik(X_train, k, cov, n_init) for cov in config.COV_TYPES}

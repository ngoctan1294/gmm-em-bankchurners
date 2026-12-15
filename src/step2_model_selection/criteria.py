"""2B · Các tiêu chí theo k (Σ = full)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import config
from src.shared.models import icl_map, make_gmm


def cv_loglik(X_train_raw, k, cov_type, n_init):
    """5-fold CV log-likelihood; scaler fit lại trong TỪNG fold để không rò rỉ.

    Args:
        X_train_raw (ndarray n×d): Train, đơn vị gốc.
        k (int): số cụm.
        cov_type (str): kiểu Σ.
        n_init (int): số lần khởi tạo.

    Returns:
        tuple: (mean, std) của LL trung bình mỗi mẫu trên 5 fold kiểm định (std với ddof = 0).
    """
    scores = []
    for tr, va in KFold(config.CV_FOLDS, shuffle=True, random_state=config.SEED).split(X_train_raw):
        sc = StandardScaler().fit(X_train_raw[tr])
        g = make_gmm(k, cov_type, n_init).fit(sc.transform(X_train_raw[tr]))
        scores.append(g.score(sc.transform(X_train_raw[va])))
    return float(np.mean(scores)), float(np.std(scores))


def assignment_certainty(model, Z):
    """Đo mức chắc chắn khi gán cụm từ xác suất hậu nghiệm.

    Args:
        model (GaussianMixture): mô hình đã fit.
        Z (ndarray n×d): dữ liệu đã chuẩn hóa.

    Returns:
        dict: uncertainty = mean(1 − max γ), p10 = phân vị 10 của max γ,
        pct_below_08 = % điểm có max γ < config.BORDER_THRESHOLD, min_cluster_size,
        entropy_norm = entropy trung bình chia ln K.
    """
    P = model.predict_proba(Z)
    c = P.max(axis=1)
    k = P.shape[1]
    entropy = -(P * np.log(np.maximum(P, 1e-300))).sum(axis=1)
    return {
        "uncertainty": float(np.mean(1 - c)),
        "p10": float(np.percentile(c, 10)),
        "pct_below_08": float(np.mean(c < config.BORDER_THRESHOLD) * 100),
        "min_cluster_size": int(np.bincount(P.argmax(1), minlength=k).min()),
        "entropy_norm": float(entropy.mean() / np.log(k)) if k > 1 else 0.0,
    }


def criteria_table(X_train, Z_train, n_init):
    """Bảng tiêu chí theo k = 1…8 (Σ = full).

    Args:
        X_train (ndarray n×d): Train, đơn vị gốc (cho CV).
        Z_train (ndarray n×d): Train đã chuẩn hóa.
        n_init (int): số lần khởi tạo.

    Returns:
        DataFrame 8 dòng: k, bic, aic, icl, cv_mean, cv_std, uncertainty, p10, pct_below_08,
        min_cluster_size, entropy_norm, dbic_prev (= BIC(k−1) − BIC(k)), dbic_prev_pct, dbic_min (= BIC − min BIC).
    """
    rows = []
    for k in config.K_RANGE:
        g = make_gmm(k, "full", n_init).fit(Z_train)
        cv_mean, cv_std = cv_loglik(X_train, k, "full", n_init)
        rows.append({"k": k, "bic": g.bic(Z_train), "aic": g.aic(Z_train), "icl": icl_map(g, Z_train),
                     "cv_mean": cv_mean, "cv_std": cv_std,
                     **assignment_certainty(g, Z_train)})
    t = pd.DataFrame(rows)
    t["dbic_prev"] = t["bic"].shift(1) - t["bic"]              # dương = cải thiện so với k − 1
    t["dbic_prev_pct"] = 100 * t["dbic_prev"] / t["bic"].shift(1)
    t["dbic_min"] = t["bic"] - t["bic"].min()
    return t

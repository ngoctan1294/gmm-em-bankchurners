"""Refit mô hình chốt trên toàn bộ Train."""
import numpy as np
import pandas as pd

import config
from src.shared.models import make_gmm, sort_by_feature


def fit_final(Z_train, scaler, n_init):
    """Fit mô hình chốt GaussianMixture(K_CHOSEN, COV_CHOSEN) trên toàn bộ Train; sắp cụm theo Amt tăng dần.

    Args:
        Z_train (ndarray n×d): Train đã chuẩn hóa.
        scaler (StandardScaler): scaler của Train (để sắp theo đơn vị gốc).
        n_init (int): số lần khởi tạo.

    Returns:
        tuple: (model, order) — model đã fit và sắp; order là thứ tự cũ của các thành phần.
    """
    model = make_gmm(config.K_CHOSEN, config.COV_CHOSEN, n_init).fit(Z_train)
    return sort_by_feature(model, scaler, feat_idx=1)


def params_table(model, scaler):
    """Bảng tham số mỗi cụm.

    Args:
        model (GaussianMixture): mô hình chốt đã sắp.
        scaler (StandardScaler): để đổi tâm về đơn vị gốc.

    Returns:
        DataFrame K dòng: cluster, pi, mu_z_ct, mu_z_amt, mu_ct, mu_amt, var_ct, var_amt, cov, corr, det
        (Σ ở không gian chuẩn hóa).
    """
    means_orig = scaler.inverse_transform(model.means_)
    rows = []
    for j in range(model.n_components):
        S = model.covariances_[j]
        rows.append({"cluster": j + 1, "pi": model.weights_[j],
                     "mu_z_ct": model.means_[j, 0], "mu_z_amt": model.means_[j, 1],
                     "mu_ct": means_orig[j, 0], "mu_amt": means_orig[j, 1],
                     "var_ct": S[0, 0], "var_amt": S[1, 1], "cov": S[0, 1],
                     "corr": S[0, 1] / np.sqrt(S[0, 0] * S[1, 1]), "det": np.linalg.det(S)})
    return pd.DataFrame(rows)

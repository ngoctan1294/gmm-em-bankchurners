"""Kiểm tra n_init đủ chưa (backup B8)."""
import math

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

import config
from src.shared.models import icl_map, make_gmm

STUCK_GAP = 0.002      # chênh LL trung bình > ngưỡng này so với nghiệm tốt nhất → coi là kẹt


def double_check(Z_train, n_init):
    """Kiểm n_init đủ chưa: chạy lại với n_init gấp đôi (cùng seed).

    Args:
        Z_train (ndarray n×d): Train đã chuẩn hóa.
        n_init (int): n_init đang dùng.

    Returns:
        dict: ll_gap (LL trung bình của 2·n_init trừ của n_init), ari (giữa hai bộ nhãn).
    """
    a = make_gmm(config.K_CHOSEN, config.COV_CHOSEN, n_init).fit(Z_train)
    b = make_gmm(config.K_CHOSEN, config.COV_CHOSEN, 2 * n_init).fit(Z_train)
    return {"ll_gap": float(b.score(Z_train) - a.score(Z_train)),
            "ari": float(adjusted_rand_score(a.predict(Z_train), b.predict(Z_train)))}


def stuck_evidence(X, n_small=10, n_big=50, seeds=(42, 0, 1, 2, 3), split_seed=1):
    """Bằng chứng n_init nhỏ có thể kẹt nghiệm, trên một split khác Train chính (chỉ để minh họa, B8).

    Args:
        X (ndarray N×d): toàn bộ dữ liệu, đơn vị gốc.
        n_small (int), n_big (int): hai mức n_init so sánh.
        seeds (iterable): các random_state thử.
        split_seed (int): seed hoán vị để tạo split minh họa.

    Returns:
        tuple: (table, icl)
            table (DataFrame): seed, ll_small, ll_big, stuck_small, stuck_big (kẹt = thấp hơn LL tốt nhất > STUCK_GAP).
            icl (dict): {n_init: {k: ICL}} với k = K_CHOSEN và K_CHOSEN + 1, seed mặc định.
    """
    perm = np.random.RandomState(split_seed).permutation(len(X))
    Z = StandardScaler().fit_transform(X[perm[math.ceil(config.TEST_SIZE * len(X)):]])
    k = config.K_CHOSEN
    rows = []
    for s in seeds:
        rows.append({"seed": s,
                     "ll_small": make_gmm(k, n_init=n_small, seed=s).fit(Z).score(Z),
                     "ll_big": make_gmm(k, n_init=n_big, seed=s).fit(Z).score(Z)})
    t = pd.DataFrame(rows)
    best = max(t["ll_small"].max(), t["ll_big"].max())
    t["stuck_small"] = best - t["ll_small"] > STUCK_GAP
    t["stuck_big"] = best - t["ll_big"] > STUCK_GAP
    icl = {n: {kk: icl_map(make_gmm(kk, n_init=n).fit(Z), Z) for kk in (k, k + 1)} for n in (n_small, n_big)}
    return t, icl

"""Chia Train/Test 80/20 trước mọi phép học."""
import math

import numpy as np
from sklearn.model_selection import train_test_split

import config


def split(X, y):
    """Chia Train/Test theo config (TEST_SIZE, SEED, STRATIFY).

    Không stratify: hoán vị ngẫu nhiên với RandomState(SEED), n_test = ceil(TEST_SIZE·N),
    giống code gốc của nhóm để tái lập số đã kiểm chứng (8.101 / 2.026).
    Stratify: train_test_split(..., stratify=y); nhãn churn chỉ dùng để cân tỷ lệ, không vào mô hình.

    Args:
        X (ndarray N×d): dữ liệu.
        y (ndarray N): nhãn churn (chỉ dùng khi STRATIFY=True).

    Returns:
        tuple: (idx_train, idx_test) — mảng chỉ số dòng.
    """
    n = len(X)
    if config.STRATIFY:
        idx_train, idx_test = train_test_split(np.arange(n), test_size=config.TEST_SIZE,
                                               random_state=config.SEED, stratify=y)
        return np.sort(idx_train), np.sort(idx_test)
    perm = np.random.RandomState(config.SEED).permutation(n)
    n_test = math.ceil(config.TEST_SIZE * n)
    return perm[n_test:], perm[:n_test]

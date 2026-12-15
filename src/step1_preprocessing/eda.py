"""Khám phá dữ liệu trên Train: tương quan, độ lệch, mật độ biên và các đỉnh."""
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde, pearsonr, skew, spearmanr

import config


def correlation(X_train):
    """Pearson r và Spearman ρ giữa hai biến (chỉ để mô tả; tương quan cao không chứng minh cần Σ 'full').

    Args:
        X_train (ndarray n×2): Train, đơn vị gốc.

    Returns:
        dict: pearson (float), spearman (float).
    """
    x, y = X_train[:, 0], X_train[:, 1]
    return {"pearson": float(pearsonr(x, y)[0]), "spearman": float(spearmanr(x, y)[0])}


def skewness(X_train):
    """Độ lệch từng biến: mean(((x − x̄)/s)³), s chia N (scipy.stats.skew, bias=True). Kỳ vọng Amt ≈ 2,05.

    Args:
        X_train (ndarray n×2): Train, đơn vị gốc.

    Returns:
        dict: {tên biến: độ lệch (float)}.
    """
    return {name: float(skew(X_train[:, j])) for j, name in enumerate(config.FEATURES)}


def kde_peaks(X_train, grid_size=512):
    """KDE một chiều (bandwidth Scott) cho từng biến và vị trí các đỉnh. Kỳ vọng Amt có 4 đỉnh.

    Args:
        X_train (ndarray n×2): Train, đơn vị gốc.
        grid_size (int): số điểm lưới để tính mật độ.

    Returns:
        dict: {tên biến: {"grid" (ndarray), "density" (ndarray), "peaks" (ndarray vị trí đỉnh), "bandwidth" (float)}}.
    """
    out = {}
    for j, name in enumerate(config.FEATURES):
        x = X_train[:, j]
        kde = gaussian_kde(x)
        grid = np.linspace(x.min(), x.max(), grid_size)
        dens = kde(grid)
        idx, _ = find_peaks(dens)
        out[name] = {"grid": grid, "density": dens, "peaks": grid[idx], "bandwidth": float(kde.factor * x.std(ddof=1))}
    return out


def describe(X_train):
    """Thống kê mô tả của Train (slide 20).

    Args:
        X_train (ndarray n×2): Train, đơn vị gốc.

    Returns:
        dict: {tên biến: {"mean", "std", "min", "median", "max"}}.
    """
    return {name: {"mean": float(X_train[:, j].mean()), "std": float(X_train[:, j].std()),
                   "min": float(X_train[:, j].min()), "median": float(np.median(X_train[:, j])),
                   "max": float(X_train[:, j].max())}
            for j, name in enumerate(config.FEATURES)}

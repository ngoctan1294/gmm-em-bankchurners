"""Vẽ EDA và các thang đo từ dữ liệu B1 đã tính."""

import numpy as np
import matplotlib.pyplot as plt

import config
from src.shared import style


def plot_eda(X_train):
    """Vẽ histogram và scatter của X_train ở đơn vị gốc."""
    values = np.asarray(X_train, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(config.FEATURES) or not len(values):
        raise ValueError("X_train phải là ma trận N×D đúng FEATURES và không rỗng")
    if not np.isfinite(values).all():
        raise ValueError("X_train phải chỉ chứa giá trị hữu hạn")
    style.setup()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    for j, feature in enumerate(config.FEATURES):
        label = style.FEATURE_LABELS.get(feature, feature)
        axes[j].hist(values[:, j], bins="fd", color=style.SERIES, alpha=0.82, edgecolor="white")
        axes[j].set(title=f"Phân phối {label}", xlabel=label, ylabel="Số khách hàng")
    axes[2].scatter(values[:, 0], values[:, 1], s=10, alpha=0.28, color=style.SERIES, linewidths=0)
    axes[2].set(title="Hai feature trên Train",
                xlabel=style.FEATURE_LABELS.get(config.FEATURES[0], config.FEATURES[0]),
                ylabel=style.FEATURE_LABELS.get(config.FEATURES[1], config.FEATURES[1]))
    fig.suptitle(f"EDA trên Train · N={len(values):,} · đơn vị gốc", fontsize=14, fontweight="bold")
    return style.save_fig(fig, 21, "eda")


def plot_scalers(X_train, transformed):
    """Vẽ scatter Raw và ba scaler trên cùng quan sát Train.

    Trục của từng panel giữ hệ đơn vị riêng; figure so sánh tác động thang đo
    lên hình học, không biểu diễn nhãn cụm hay chất lượng GMM.
    """
    values = np.asarray(X_train, dtype=np.float64)
    methods = ("raw", "standard", "minmax", "robust")
    if values.ndim != 2 or values.shape[1] != len(config.FEATURES) or not len(values):
        raise ValueError("X_train phải là ma trận N×D đúng FEATURES và không rỗng")
    if not np.isfinite(values).all() or not isinstance(transformed, dict):
        raise ValueError("X_train/transformed không hợp lệ")
    checked = {"raw": values}
    for method in methods[1:]:
        data = np.asarray(transformed.get(method), dtype=np.float64)
        if data.shape != values.shape or not np.isfinite(data).all():
            raise ValueError(f"Kết quả {method} phải hữu hạn và cùng shape với X_train")
        checked[method] = data
    style.setup()
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for ax, method in zip(axes.ravel(), methods):
        data = checked[method]
        ax.scatter(data[:, 0], data[:, 1], s=9, alpha=0.25, color=style.SERIES, linewidths=0)
        suffix = "đơn vị gốc" if method == "raw" else "đã biến đổi"
        ax.set(title=method, xlabel=f"{config.FEATURES[0]} ({suffix})",
               ylabel=f"{config.FEATURES[1]} ({suffix})")
    fig.suptitle(f"So sánh hình học sau preprocessing · cùng Train, N={len(values):,}")
    fig.text(0.5, -0.01, "Mỗi panel dùng hệ trục riêng. StandardScaler không làm dữ liệu thành Gaussian.",
             ha="center", fontsize=9, color=style.INK_2)
    return style.save_fig(fig, 22, "preprocessing")

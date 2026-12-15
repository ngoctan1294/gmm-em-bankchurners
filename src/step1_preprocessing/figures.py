"""Hình của bước 1 (slide 21, 22). Mỗi hình chỉ có một chuỗi dữ liệu nên dùng một màu, không cần chú giải."""
import matplotlib.pyplot as plt

import config
from src.shared import style
from src.shared.numbers import fmt_vn

CT, AMT = config.FEATURES
LABEL_CT, LABEL_AMT = style.FEATURE_LABELS[CT], style.FEATURE_LABELS[AMT]


def plot_eda(X_train, corr, skews):
    """Histogram hai biến + scatter Ct × Amt trên Train (slide 21).

    Args:
        X_train (ndarray n×2): Train, đơn vị gốc.
        corr (dict): kết quả eda.correlation.
        skews (dict): kết quả eda.skewness.

    Returns:
        Path: file s21_eda.png.
    """
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, j, label, name in ((axes[0], 0, LABEL_CT, CT), (axes[1], 1, LABEL_AMT, AMT)):
        ax.hist(X_train[:, j], bins=50, color=style.SERIES, edgecolor="white", linewidth=0.4)
        ax.set_xlabel(label)
        ax.set_ylabel("Số khách hàng")
        ax.set_title(f"Độ lệch = {fmt_vn(skews[name], 2)}")
    axes[2].scatter(X_train[:, 0], X_train[:, 1], s=4, alpha=0.2, color=style.SERIES, linewidths=0)
    axes[2].set_xlabel(LABEL_CT)
    axes[2].set_ylabel(LABEL_AMT)
    axes[2].set_title(f"Pearson r = {fmt_vn(corr['pearson'], 3)} · Spearman ρ = {fmt_vn(corr['spearman'], 3)}")
    fig.suptitle(f"Dữ liệu Train (n = {fmt_vn(len(X_train), 0)})", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return style.save_fig(fig, 21, "eda")


def plot_kde(peaks):
    """Đường KDE của tổng giá trị giao dịch, đánh dấu và ghi giá trị các đỉnh (slide 21).

    Args:
        peaks (dict): kết quả eda.kde_peaks.

    Returns:
        Path: file s21_kde_amt.png.
    """
    p = peaks[AMT]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(p["grid"], p["density"], color=style.SERIES, lw=2)
    ymax = p["density"].max()
    for x in p["peaks"]:
        y = p["density"][abs(p["grid"] - x).argmin()]
        ax.plot([x], [y], marker="o", ms=8, color=style.ACCENT, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(fmt_vn(x, 0) + " $", (x, y), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=10, color=style.INK_2)
    ax.set_ylim(0, ymax * 1.18)
    ax.set_xlabel(LABEL_AMT)
    ax.set_ylabel("Mật độ")
    ax.set_title(f"Mật độ biên của tổng giá trị giao dịch: {len(p['peaks'])} đỉnh", loc="left")
    ax.text(0.99, 0.95, f"KDE, bandwidth Scott ≈ {fmt_vn(p['bandwidth'], 0)} $", transform=ax.transAxes,
            ha="right", va="top", fontsize=9, color=style.MUTED)
    fig.tight_layout()
    return style.save_fig(fig, 21, "kde_amt")


def plot_zscore(X_train, Z_train):
    """Trước và sau chuẩn hóa Z-score; ô "trước" hai trục cùng khoảng để thấy chênh lệch thang đo (slide 22).

    Args:
        X_train (ndarray n×2): Train, đơn vị gốc.
        Z_train (ndarray n×2): Train đã chuẩn hóa.

    Returns:
        Path: file s22_zscore.png.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].scatter(X_train[:, 0], X_train[:, 1], s=4, alpha=0.2, color=style.SERIES, linewidths=0)
    lim = X_train.max() * 1.05                    # hai trục cùng khoảng [0, lim]: Ct bị ép sát trục tung
    axes[0].set_xlim(0, lim)
    axes[0].set_ylim(0, lim)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_title("Trước chuẩn hóa (cùng tỉ lệ hai trục)", loc="left")
    axes[0].set_xlabel(LABEL_CT)
    axes[0].set_ylabel(LABEL_AMT)
    axes[1].scatter(Z_train[:, 0], Z_train[:, 1], s=4, alpha=0.2, color=style.SERIES, linewidths=0)
    axes[1].set_aspect("equal", adjustable="datalim")
    axes[1].set_title("Sau Z-score: z = (x − μ) / σ", loc="left")
    axes[1].set_xlabel("z · " + LABEL_CT)
    axes[1].set_ylabel("z · tổng giá trị giao dịch")
    fig.tight_layout()
    return style.save_fig(fig, 22, "zscore")

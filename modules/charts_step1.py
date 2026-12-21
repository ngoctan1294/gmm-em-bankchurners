"""Các hàm vẽ biểu đồ cho Chương 1 (Step 1: EDA, Scalers, Z-score, KDE Peaks, Contrast).

Mọi hàm chỉ nhận dữ liệu/kết quả đã tính từ notebook, không fit mô hình bên trong.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde

from .chart_style import (
    ACCENT,
    FEATURE_LABELS,
    FEATURES,
    INK,
    INK_2,
    SERIES,
    component_markers,
    component_palette,
    setup_chart_style,
)


def plot_eda(X_train, eda, corr_pearson, save_path):
    """Hình 1.3 — Histogram (Freedman-Diaconis) và Scatter 2D của X_train ở đơn vị gốc."""
    setup_chart_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9), constrained_layout=True)

    for j, feat in enumerate(FEATURES):
        label = FEATURE_LABELS[feat]
        axes[j].hist(X_train[:, j], bins="fd", color=SERIES, alpha=0.82, edgecolor="white", linewidth=0.5)
        axes[j].axvline(
            eda.loc[feat, "mean"], color=ACCENT, linestyle="--", lw=1.6,
            label=f"Mean = {eda.loc[feat, 'mean']:,.1f}",
        )
        axes[j].axvline(
            eda.loc[feat, "50%"], color=INK, linestyle=":", lw=1.5,
            label=f"Median = {eda.loc[feat, '50%']:,.1f}",
        )
        axes[j].set(title=f"Phân phối {label}", xlabel=label, ylabel="Số khách hàng")
        axes[j].legend(fontsize=9)

    r_val = float(corr_pearson.iloc[0, 1])
    axes[2].scatter(X_train[:, 0], X_train[:, 1], s=10, alpha=0.28, color=SERIES, linewidths=0, rasterized=True)
    axes[2].set(
        title=f"Hai feature trên Train (Pearson r = {r_val:.3f})",
        xlabel=FEATURE_LABELS[FEATURES[0]],
        ylabel=FEATURE_LABELS[FEATURES[1]],
    )

    fig.suptitle(f"Hình 1.3 — EDA trên Train · N={len(X_train):,} · đơn vị gốc", fontsize=13.5, fontweight="bold")
    fig.text(
        0.5, -0.02,
        "Histogram dùng quy tắc Freedman–Diaconis (bins='fd'). Dữ liệu Test không tham gia EDA; tương quan không chứng minh nhân quả.",
        ha="center", fontsize=9, color=INK_2,
    )
    fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_scalers(transformed_dict, n_train, save_path):
    """Hình 1.4 — So sánh hình học Raw, Standard, MinMax, Robust (mỗi panel hệ trục riêng)."""
    setup_chart_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.0), constrained_layout=True)

    for (name, z), ax in zip(transformed_dict.items(), axes.flat):
        ax.scatter(z[:, 0], z[:, 1], s=9, alpha=0.25, color=SERIES, linewidths=0, rasterized=True)
        suffix = "đơn vị gốc" if name == "Raw" else f"đã biến đổi · {name}"
        ax.set(
            title=f"{name} (hệ trục riêng)",
            xlabel=f"{FEATURE_LABELS[FEATURES[0]]} ({suffix})",
            ylabel=f"{FEATURE_LABELS[FEATURES[1]]} ({suffix})",
        )

    fig.suptitle(f"Hình 1.4 — So sánh hình học sau preprocessing · cùng Train, N={n_train:,}", fontsize=13.5, fontweight="bold")
    fig.text(
        0.5, -0.015,
        "Lưu ý: Mỗi panel dùng hệ trục riêng theo đơn vị của phép biến đổi. StandardScaler không làm dữ liệu thành Gaussian; hình chỉ minh họa thang đo, không quyết định scaler.",
        ha="center", fontsize=9, color=INK_2,
    )
    fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_before_after_equal_scale(X_train, Z_train, save_path):
    """Hình 1.5A — Trước và Sau Z-score với cùng tỉ lệ hai trục (aspect='equal')."""
    setup_chart_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), constrained_layout=True)

    axes[0].scatter(X_train[:, 0], X_train[:, 1], s=8, alpha=0.24, color=SERIES, linewidths=0, rasterized=True)
    max_raw = float(max(X_train[:, 0].max(), X_train[:, 1].max()) * 1.04)
    axes[0].set(
        title="Trước chuẩn hóa (cùng tỉ lệ hai trục · đơn vị gốc)",
        xlabel=FEATURE_LABELS["Total_Trans_Ct"],
        ylabel=FEATURE_LABELS["Total_Trans_Amt"],
        xlim=(-max_raw * 0.02, max_raw),
        ylim=(-max_raw * 0.02, max_raw),
        aspect="equal",
    )

    axes[1].scatter(Z_train[:, 0], Z_train[:, 1], s=8, alpha=0.24, color=SERIES, linewidths=0, rasterized=True)
    z_min = float(min(Z_train[:, 0].min(), Z_train[:, 1].min()) - 0.5)
    z_max = float(max(Z_train[:, 0].max(), Z_train[:, 1].max()) + 0.5)
    axes[1].set(
        title="Sau Z-score: z = (x − μ) / σ (cùng tỉ lệ hai trục)",
        xlabel="z · Số lượt giao dịch (standard)",
        ylabel="z · Tổng giá trị giao dịch (standard)",
        xlim=(z_min, z_max),
        ylim=(z_min, z_max),
        aspect="equal",
    )

    fig.suptitle(f"Hình 1.5A — Ảnh hưởng thang đo Trước & Sau Z-score · Train, N={len(X_train):,}", fontsize=13.5, fontweight="bold")
    fig.text(
        0.5, -0.02,
        "Trước chuẩn hóa (cùng tỉ lệ hai trục), dữ liệu bị ép thành vạch đứng vì Amt có thang đo lớn hơn rất nhiều. Sau Z-score hai biến cùng thang, hình dạng các nhóm hiện rõ.",
        ha="center", fontsize=9, color=INK_2,
    )
    fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_after_zscore_distribution(Z_train, corr_z_val, save_path):
    """Hình 1.5B — Lưới 1x3 phân phối (Freedman-Diaconis) và Scatter 2D sau chuẩn hóa StandardScaler (Z-score)."""
    setup_chart_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), constrained_layout=True)

    xl = "z · Số lượt giao dịch"
    yl = "z · Tổng giá trị giao dịch"
    for j, col_name in enumerate(FEATURES):
        axes[j].hist(Z_train[:, j], bins="fd", color=SERIES, alpha=0.82, edgecolor="white", linewidth=0.45)
        mu_val = float(Z_train[:, j].mean())
        sd_val = float(Z_train[:, j].std(ddof=0))
        axes[j].axvline(mu_val, color=ACCENT, linestyle="--", lw=1.6, label=f"μ={mu_val:,.2f}, σ={sd_val:,.2f}")
        axes[j].set(
            title=f"After · StandardScaler (Z-score)\n{FEATURE_LABELS[col_name]}",
            xlabel=xl if j == 0 else yl,
            ylabel="Số khách hàng",
        )
        axes[j].legend(fontsize=8.5)

    axes[2].scatter(Z_train[:, 0], Z_train[:, 1], s=8, alpha=0.24, color=SERIES, linewidths=0, rasterized=True)
    axes[2].set(title=f"After · StandardScaler (Z-score)\n2D Scatter (r = {corr_z_val:.4f})", xlabel=xl, ylabel=yl)

    fig.suptitle(f"Hình 1.5B — Phân phối Sau chuẩn hóa StandardScaler (Z-score) · Train, N={len(Z_train):,}", fontsize=13.5, fontweight="bold")
    fig.text(
        0.5, -0.025,
        "StandardScaler đưa hai biến về μ = 0, σ = 1 nhưng bảo toàn nguyên vẹn hình dạng phân phối, skewness và tương quan — không biến dữ liệu thành Gaussian.",
        ha="center", fontsize=9, color=INK_2,
    )
    fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def _plot_kde_peaks_panel(ax, values, xlabel, title, is_standardized=False):
    kde = gaussian_kde(values, bw_method="scott")
    bw = float(kde.factor * np.std(values, ddof=1))
    x_grid = np.linspace(float(values.min()) - 3.0 * bw, float(values.max()) + 3.0 * bw, 800)
    y_grid = kde(x_grid)

    peaks, _ = find_peaks(y_grid, prominence=0.05 * float(y_grid.max()))

    ax.plot(x_grid, y_grid, color=SERIES, lw=2.2, label="KDE Scott", zorder=3)
    ax.scatter(x_grid[peaks], y_grid[peaks], color=ACCENT, s=46, label="Peak (prominence 5%)", zorder=5)

    y_offset = float(y_grid.max()) * 0.032
    for pk in peaks:
        xv, yv = float(x_grid[pk]), float(y_grid[pk])
        lbl = f"{xv:+.2f}" if is_standardized else f"{xv:,.0f}"
        ax.text(xv, yv + y_offset, lbl, ha="center", va="bottom", fontsize=9, color=INK)

    ax.set_ylim(-float(y_grid.max()) * 0.04, float(y_grid.max()) * 1.14)
    ax.set(title=title, xlabel=xlabel, ylabel="Mật độ")
    ax.legend(loc="upper right", fontsize=9)
    return [float(x_grid[pk]) for pk in peaks], bw


def plot_kde_peaks_after_zscore(Z_train, save_path_z):
    """Hình 1.5D — Mật độ biên KDE Scott x 1 & peak prominence 5% sau chuẩn hóa StandardScaler (Z-score)."""
    setup_chart_style()

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2), constrained_layout=True)
    pk_z_ct, bw_z_ct = _plot_kde_peaks_panel(
        axes[0], Z_train[:, 0],
        xlabel="z · Số lượt giao dịch (StandardScaler)",
        title=f"KDE z · {FEATURE_LABELS['Total_Trans_Ct']} · N={len(Z_train):,}",
        is_standardized=True,
    )
    pk_z_amt, bw_z_amt = _plot_kde_peaks_panel(
        axes[1], Z_train[:, 1],
        xlabel="z · Tổng giá trị giao dịch (StandardScaler)",
        title=f"KDE z · Tổng giá trị giao dịch · N={len(Z_train):,}",
        is_standardized=True,
    )
    fig.suptitle("Hình 1.5D — Mật độ Train sau Z-score và các peak KDE · Scott × 1 (Sau chuẩn hóa StandardScaler)", fontsize=13.5, fontweight="bold")
    fig.text(
        0.5, -0.025,
        "KDE băng thông Scott × 1, ngưỡng peak prominence = 5% đỉnh cao nhất (chỉ dùng trên Train để quan sát hình thái đa đỉnh sau chuẩn hóa, không quyết định K ở Bước 2).",
        ha="center", fontsize=9, color=INK_2,
    )
    fig.savefig(save_path_z, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    return {
        "pk_z_ct": pk_z_ct, "bw_z_ct": bw_z_ct,
        "pk_z_amt": pk_z_amt, "bw_z_amt": bw_z_amt,
    }


def plot_preprocessing_contrast(X_train, trial_labels, save_path):
    """Hình 3.5 — Minh họa ảnh hưởng thang đo tại K đã chọn trên Train."""
    setup_chart_style()
    col_specs = [
        ("KMeans_raw", "K-Means · Fit Raw"),
        ("KMeans_std", "K-Means · Fit Standard"),
        ("GMM_raw", "GMM · Fit Raw"),
        ("GMM_std", "GMM · Fit Standard"),
    ]
    k_list = sorted(trial_labels.keys())
    fig, axes = plt.subplots(len(k_list), 4, figsize=(17.5, 4.2 * len(k_list)), sharex=True, sharey=True, constrained_layout=True)
    axes = np.asarray(axes, dtype=object).reshape(len(k_list), 4)

    for r_idx, k in enumerate(k_list):
        colors_k = component_palette(k)
        markers_k = component_markers(k)
        for c_idx, (key, title) in enumerate(col_specs):
            ax = axes[r_idx, c_idx]
            lb = trial_labels[k][key]
            means_amt = [X_train[lb == c, 1].mean() if np.any(lb == c) else -1.0 for c in range(k)]
            order = np.argsort(means_amt, kind="stable")
            for rank, orig_c in enumerate(order):
                mask = lb == orig_c
                ax.scatter(
                    X_train[mask, 0], X_train[mask, 1],
                    marker=markers_k[rank], s=6, alpha=0.26,
                    color=colors_k[rank], linewidths=0, rasterized=True,
                )
            if r_idx == 0:
                ax.set_title(title)
            if c_idx == 0:
                ax.set_ylabel(f"K = {k}\n{FEATURE_LABELS['Total_Trans_Amt']}")
            if r_idx == len(k_list) - 1:
                ax.set_xlabel(FEATURE_LABELS["Total_Trans_Ct"])

    fig.suptitle(
        f"Hình 3.5 — Ảnh hưởng thang đo lên K-Means và GMM tại K đã chọn · Train, N={len(X_train):,} (hiển thị đơn vị gốc)",
        fontsize=13.5, fontweight="bold",
    )
    fig.text(
        0.5, -0.01,
        "Cả bốn cấu hình chỉ fit trên Train và dùng cùng K; đối chứng minh họa tác động của thang đo, không tham gia chọn K hoặc covariance.",
        ha="center", fontsize=9, color=INK_2,
    )
    fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)

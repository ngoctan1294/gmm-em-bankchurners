"""Vẽ EDA, so sánh thang đo và trực quan hóa Trước/Sau StandardScaler từ dữ liệu B1 đã tính."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde

import config
from src.shared import style


def _validate_train_matrix(values, name="X_train"):
    """Kiểm tra ma trận Train N×D hữu hạn trước khi vẽ; không fit model bên trong hàm vẽ."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(config.FEATURES) or not len(arr):
        raise ValueError(f"{name} phải là ma trận N×D đúng FEATURES và không rỗng")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} phải chỉ chứa giá trị hữu hạn")
    return arr


def plot_eda(X_train):
    """Vẽ histogram (Freedman–Diaconis) và scatter của X_train ở đơn vị gốc."""
    values = _validate_train_matrix(X_train, "X_train")
    style.setup()
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9), constrained_layout=True)
    for j, feature in enumerate(config.FEATURES):
        label = style.FEATURE_LABELS.get(feature, feature)
        axes[j].hist(values[:, j], bins="fd", color=style.SERIES, alpha=0.82,
                     edgecolor="white", linewidth=0.45)
        axes[j].set(title=f"Phân phối {label}", xlabel=label, ylabel="Số khách hàng")
    axes[2].scatter(values[:, 0], values[:, 1], s=10, alpha=0.28, color=style.SERIES,
                    linewidths=0, rasterized=True)
    axes[2].set(
        title="Hai feature trên Train",
        xlabel=style.FEATURE_LABELS.get(config.FEATURES[0], config.FEATURES[0]),
        ylabel=style.FEATURE_LABELS.get(config.FEATURES[1], config.FEATURES[1]),
    )
    fig.suptitle(f"EDA trên Train · N={len(values):,} · đơn vị gốc", fontsize=14, fontweight="bold")
    fig.text(
        0.5, -0.02,
        "Histogram dùng quy tắc Freedman–Diaconis (bins='fd'). Dữ liệu Test không tham gia EDA; tương quan không chứng minh nhân quả.",
        ha="center", fontsize=9, color=style.INK_2,
    )
    return style.save_fig(fig, 21, "eda")


def plot_scalers(X_train, transformed):
    """Vẽ scatter Raw và ba scaler trên cùng quan sát Train.

    Trục của từng panel giữ hệ đơn vị riêng; figure so sánh tác động thang đo
    lên hình học, không biểu diễn nhãn cụm hay chất lượng GMM.
    """
    values = _validate_train_matrix(X_train, "X_train")
    methods = ("raw", "standard", "minmax", "robust")
    if not isinstance(transformed, dict):
        raise ValueError("X_train/transformed không hợp lệ")
    checked = {"raw": values}
    for method in methods[1:]:
        data = np.asarray(transformed.get(method), dtype=np.float64)
        if data.shape != values.shape or not np.isfinite(data).all():
            raise ValueError(f"Kết quả {method} phải hữu hạn và cùng shape với X_train")
        checked[method] = data

    display_names = {
        "raw": "Raw (đơn vị gốc)",
        "standard": "StandardScaler (Z-score)",
        "minmax": "MinMaxScaler [0, 1]",
        "robust": "RobustScaler (median / IQR)",
    }
    style.setup()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.0), constrained_layout=True)
    for ax, method in zip(axes.ravel(), methods):
        data = checked[method]
        ax.scatter(data[:, 0], data[:, 1], s=9, alpha=0.25, color=style.SERIES,
                   linewidths=0, rasterized=True)
        suffix = "đơn vị gốc" if method == "raw" else f"đã biến đổi · {method}"
        ax.set(
            title=f"{display_names[method]} — hệ trục riêng",
            xlabel=f"{style.FEATURE_LABELS.get(config.FEATURES[0], config.FEATURES[0])} ({suffix})",
            ylabel=f"{style.FEATURE_LABELS.get(config.FEATURES[1], config.FEATURES[1])} ({suffix})",
        )
    fig.suptitle(f"So sánh hình học sau preprocessing · cùng Train, N={len(values):,}",
                 fontsize=13.5, fontweight="bold")
    fig.text(
        0.5, -0.015,
        "Mỗi panel dùng hệ trục riêng. StandardScaler chỉ chuẩn hóa thang đo, không làm dữ liệu thành Gaussian và không tự quyết định K.",
        ha="center", fontsize=9, color=style.INK_2,
    )
    return style.save_fig(fig, 22, "preprocessing")


def plot_before_after_equal_scale(X_train, Z_train):
    """Vẽ scatter Trước và Sau Z-score với cùng tỉ lệ hai trục (aspect='equal').

    Minh họa hiệu ứng ép thành vạch đứng khi Total_Trans_Amt có thang đo lớn hơn
    rất nhiều so với Total_Trans_Ct, và hình dạng cụm cân bằng sau StandardScaler.
    """
    raw = _validate_train_matrix(X_train, "X_train")
    std = _validate_train_matrix(Z_train, "Z_train")
    if raw.shape != std.shape:
        raise ValueError("X_train và Z_train phải có cùng shape")

    style.setup()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), constrained_layout=True)

    # Panel trái: Trước chuẩn hóa (cùng tỉ lệ hai trục)
    axes[0].scatter(raw[:, 0], raw[:, 1], s=8, alpha=0.24, color=style.SERIES,
                    linewidths=0, rasterized=True)
    max_raw = float(max(raw[:, 0].max(), raw[:, 1].max()) * 1.04)
    min_raw = float(min(raw[:, 0].min(), raw[:, 1].min()))
    raw_low = min(-max_raw * 0.02, min_raw - max_raw * 0.02)
    axes[0].set(
        title="Trước chuẩn hóa (cùng tỉ lệ hai trục · đơn vị gốc)",
        xlabel=style.FEATURE_LABELS.get(config.FEATURES[0], config.FEATURES[0]),
        ylabel=style.FEATURE_LABELS.get(config.FEATURES[1], config.FEATURES[1]),
        xlim=(raw_low, max_raw),
        ylim=(raw_low, max_raw),
        aspect="equal",
    )

    # Panel phải: Sau Z-score (cùng tỉ lệ hai trục)
    axes[1].scatter(std[:, 0], std[:, 1], s=8, alpha=0.24, color=style.SERIES,
                    linewidths=0, rasterized=True)
    z_min = float(min(std[:, 0].min(), std[:, 1].min()) - 0.5)
    z_max = float(max(std[:, 0].max(), std[:, 1].max()) + 0.5)
    axes[1].set(
        title="Sau Z-score: z = (x − μ) / σ (cùng tỉ lệ hai trục)",
        xlabel=f"z · {style.FEATURE_LABELS.get(config.FEATURES[0], config.FEATURES[0])} (standard)",
        ylabel=f"z · {style.FEATURE_LABELS.get(config.FEATURES[1], config.FEATURES[1])} (standard)",
        xlim=(z_min, z_max),
        ylim=(z_min, z_max),
        aspect="equal",
    )

    fig.suptitle(
        f"Ảnh hưởng thang đo Trước & Sau Z-score (cùng tỉ lệ hai trục) · Train, N={len(raw):,}",
        fontsize=13.5, fontweight="bold",
    )
    fig.text(
        0.5, -0.02,
        "Trước chuẩn hóa (aspect='equal'), dữ liệu bị ép thành vạch đứng do chênh lệch thang đo giữa hai biến. Sau Z-score hai trục cân bằng thang đo; StandardScaler không làm dữ liệu thành Gaussian.",
        ha="center", fontsize=9, color=style.INK_2,
    )
    return style.save_fig(fig, 22, "before_after_equal_scale")


def plot_before_after_distributions(X_train, Z_train):
    """Vẽ lưới 2×3 histogram (Freedman–Diaconis) và scatter Trước & Sau StandardScaler."""
    raw = _validate_train_matrix(X_train, "X_train")
    std = _validate_train_matrix(Z_train, "Z_train")
    if raw.shape != std.shape:
        raise ValueError("X_train và Z_train phải có cùng shape")

    corr_raw = float(np.corrcoef(raw[:, 0], raw[:, 1])[0, 1])
    corr_std = float(np.corrcoef(std[:, 0], std[:, 1])[0, 1])

    style.setup()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), constrained_layout=True)
    ct_label = style.FEATURE_LABELS.get(config.FEATURES[0], config.FEATURES[0])
    amt_label = style.FEATURE_LABELS.get(config.FEATURES[1], config.FEATURES[1])
    row_specs = [
        ("Trước · Raw (đơn vị gốc)", raw, ct_label, amt_label, corr_raw),
        ("Sau · StandardScaler (Z-score)", std, f"z · {ct_label}", f"z · {amt_label}", corr_std),
    ]

    for i, (row_label, data_mat, xl, yl, r_val) in enumerate(row_specs):
        for j, feature in enumerate(config.FEATURES):
            axes[i, j].hist(data_mat[:, j], bins="fd", color=style.SERIES, alpha=0.82,
                            edgecolor="white", linewidth=0.45)
            mu_val = float(data_mat[:, j].mean())
            sd_val = float(data_mat[:, j].std(ddof=0))
            axes[i, j].axvline(mu_val, color=style.ACCENT, linestyle="--", lw=1.6,
                               label=f"μ={mu_val:,.2f}, σ={sd_val:,.2f}")
            axes[i, j].set(
                title=f"{row_label}\n{style.FEATURE_LABELS.get(feature, feature)}",
                xlabel=xl if j == 0 else yl,
                ylabel="Số khách hàng",
            )
            axes[i, j].legend(fontsize=8.5)
        axes[i, 2].scatter(data_mat[:, 0], data_mat[:, 1], s=8, alpha=0.24,
                           color=style.SERIES, linewidths=0, rasterized=True)
        axes[i, 2].set(title=f"{row_label}\nScatter 2D (r = {r_val:.4f})", xlabel=xl, ylabel=yl)

    fig.suptitle(f"Phân phối Trước & Sau StandardScaler · Train, N={len(raw):,}",
                 fontsize=13.5, fontweight="bold")
    fig.text(
        0.5, -0.015,
        "Mỗi hàng dùng hệ trục riêng. StandardScaler bảo toàn hình dạng phân phối, skewness và tương quan — không biến dữ liệu thành Gaussian.",
        ha="center", fontsize=9, color=style.INK_2,
    )
    return style.save_fig(fig, 22, "before_after_distributions")


def compute_kde_1d(values, *, bw_factor=1.0, prominence_fraction=0.05,
                   grid_bandwidths=None, grid_size=None):
    """Tính đường mật độ KDE Scott × bw_factor và các peak theo prominence trên một biến 1D.

    Chỉ dùng để hỗ trợ quan sát hình thái ở Bước 1; không phải tiêu chí chọn K ở Bước 2.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) < 3 or not np.isfinite(arr).all():
        raise ValueError("Vector đầu vào cho KDE phải 1D hữu hạn với ít nhất 3 quan sát")
    if np.ptp(arr) == 0.0:
        raise ValueError("Không thể tính KDE trên biến hằng số")
    bw_pad = float(getattr(config, "KDE_GRID_BANDWIDTHS", 3.0) if grid_bandwidths is None else grid_bandwidths)
    n_grid = int(getattr(config, "KDE_GRID_SIZE", 512) if grid_size is None else grid_size)
    n_grid = max(n_grid, 512)

    kde = gaussian_kde(arr, bw_method="scott")
    if float(bw_factor) != 1.0:
        kde.set_bandwidth(bw_method=kde.factor * float(bw_factor))
    bw = float(kde.factor * np.std(arr, ddof=1))
    x_grid = np.linspace(float(arr.min()) - bw_pad * bw, float(arr.max()) + bw_pad * bw, n_grid)
    y_grid = kde(x_grid)
    peaks, _ = find_peaks(y_grid, prominence=float(prominence_fraction) * float(y_grid.max()))
    return {
        "x_grid": x_grid,
        "y_grid": y_grid,
        "peaks_idx": peaks,
        "peak_positions": [float(x_grid[idx]) for idx in peaks],
        "peak_densities": [float(y_grid[idx]) for idx in peaks],
        "bandwidth": bw,
    }


def summarize_kde_peaks(X_train, Z_train, *, prominence_fraction=0.05):
    """Tóm tắt vị trí peak KDE (Scott × 1, prominence 5%) cho cả 2 biến trước & sau Z-score."""
    raw = _validate_train_matrix(X_train, "X_train")
    std = _validate_train_matrix(Z_train, "Z_train")
    if raw.shape != std.shape:
        raise ValueError("X_train và Z_train phải có cùng shape")
    summary = {}
    for j, feature in enumerate(config.FEATURES):
        raw_kde = compute_kde_1d(raw[:, j], bw_factor=1.0, prominence_fraction=prominence_fraction)
        std_kde = compute_kde_1d(std[:, j], bw_factor=1.0, prominence_fraction=prominence_fraction)
        summary[feature] = {
            "raw_peaks": raw_kde["peak_positions"],
            "raw_bandwidth": raw_kde["bandwidth"],
            "std_peaks": std_kde["peak_positions"],
            "std_bandwidth": std_kde["bandwidth"],
        }
    return summary


def plot_kde_peaks(data, *, standardized=False, prominence_fraction=0.05):
    """Vẽ mật độ biên KDE Scott × 1 kèm Peak (prominence 5%, đuôi ±3×bw) cho cả 2 biến Train.

    Caption ghi rõ KDE chỉ dùng để quan sát hình thái ở Bước 1, không quyết định K ở Bước 2.
    """
    values = _validate_train_matrix(data, "Z_train" if standardized else "X_train")
    style.setup()
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2), constrained_layout=True)

    for j, feature in enumerate(config.FEATURES):
        ax = axes[j]
        base_label = style.FEATURE_LABELS.get(feature, feature)
        xlabel = f"z · {base_label} (StandardScaler)" if standardized else base_label
        title = (
            f"KDE z · {base_label} · N={len(values):,}"
            if standardized
            else f"KDE {base_label} · N={len(values):,}"
        )
        kde_info = compute_kde_1d(values[:, j], bw_factor=1.0, prominence_fraction=prominence_fraction)
        x_grid = kde_info["x_grid"]
        y_grid = kde_info["y_grid"]
        peaks = kde_info["peaks_idx"]

        ax.plot(x_grid, y_grid, color=style.SERIES, lw=2.2, label="KDE Scott × 1", zorder=3)
        ax.scatter(x_grid[peaks], y_grid[peaks], color=style.ACCENT, s=46,
                   label=f"Peak (prominence {int(round(prominence_fraction * 100))}%)", zorder=5)

        y_max = float(y_grid.max())
        y_offset = y_max * 0.035
        for pk in peaks:
            xv, yv = float(x_grid[pk]), float(y_grid[pk])
            lbl = f"{xv:+.2f}" if standardized else f"{xv:,.0f}"
            ax.text(xv, yv + y_offset, lbl, ha="center", va="bottom", fontsize=9, color=style.INK)

        ax.set_ylim(-y_max * 0.04, y_max * 1.15)
        ax.set(title=title, xlabel=xlabel, ylabel="Mật độ")
        ax.legend(loc="upper right", fontsize=9)

    if standardized:
        suptitle = "Mật độ biên Train sau Z-score và các peak KDE · Scott × 1 (Sau chuẩn hóa StandardScaler)"
        caption = (
            "Đuôi mở ±3 × bandwidth, prominence = 5% đỉnh cao nhất. Sau StandardScaler, số lượng peak và hình thái phân phối "
            "được bảo toàn nguyên vẹn. KDE chỉ để quan sát hình thái ở Bước 1, không quyết định K ở Bước 2."
        )
        slide, name = 22, "kde_peaks_standardized"
    else:
        suptitle = "Mật độ biên Train và các peak KDE · Scott × 1 (Trước chuẩn hóa · đơn vị gốc)"
        caption = (
            "KDE băng thông Scott × 1, đuôi mượt ±3 × bandwidth, ngưỡng peak prominence = 5% đỉnh cao nhất. "
            "KDE chỉ để quan sát hình thái ở Bước 1, không quyết định K ở Bước 2."
        )
        slide, name = 21, "kde_peaks_raw"

    fig.suptitle(suptitle, fontsize=13.5, fontweight="bold")
    fig.text(0.5, -0.025, caption, ha="center", fontsize=9, color=style.INK_2)
    return style.save_fig(fig, slide, name)

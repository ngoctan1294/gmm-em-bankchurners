"""Vẽ EDA, KDE và đối chứng thang đo từ dữ liệu/kết quả B1 đã tính."""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

import config
from src.shared import style


def plot_eda(X_train):
    """Vẽ histogram từng feature và scatter Train ở đơn vị gốc.

    Parameters
    ----------
    X_train : array-like, shape (N, D)
        Ma trận feature Train hữu hạn theo thứ tự ``config.FEATURES``.

    Returns
    -------
    pathlib.Path
        Đường dẫn hình ``s21_eda.png`` trong output mode active.

    Raises
    ------
    ValueError
        Nếu input không phải ma trận hữu hạn đúng số feature hoặc rỗng.
    """
    # STEP 1: Kiểm tra shape và finite để figure phản ánh đúng một tập Train hợp lệ.
    values = np.asarray(X_train, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != len(config.FEATURES):
        raise ValueError(
            f"X_train phải có shape (N, {len(config.FEATURES)}) với N > 0; nhận {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("X_train phải chỉ chứa giá trị hữu hạn")

    # STEP 2: Áp dụng theme dùng chung và tạo ba panel cùng lấy dữ liệu từ một sample.
    style.setup()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    for feature_index, feature_name in enumerate(config.FEATURES):
        label = style.FEATURE_LABELS.get(feature_name, feature_name)
        axes[feature_index].hist(
            values[:, feature_index], bins="fd", color=style.SERIES, alpha=0.82, edgecolor="white"
        )
        axes[feature_index].set_title(f"Phân phối {label}")
        axes[feature_index].set_xlabel(label)
        axes[feature_index].set_ylabel("Số khách hàng")

    # STEP 3: Scatter dùng đơn vị gốc để nhìn quan hệ hình học trước preprocessing.
    axes[2].scatter(values[:, 0], values[:, 1], s=10, alpha=0.28, color=style.SERIES, linewidths=0)
    axes[2].set_title("Hai feature trên Train")
    axes[2].set_xlabel(style.FEATURE_LABELS.get(config.FEATURES[0], config.FEATURES[0]))
    axes[2].set_ylabel(style.FEATURE_LABELS.get(config.FEATURES[1], config.FEATURES[1]))
    fig.suptitle(f"EDA trên Train · N={len(values):,}", fontsize=14, fontweight="bold")

    # STEP 4: Lưu theo mapping slide hiện có và trả đường dẫn artifact.
    return style.save_fig(fig, 21, "eda")


def plot_kde(X_train, peak_table):
    """Vẽ KDE đơn biến và đánh dấu peak của cấu hình Scott × prominence 5%.

    Parameters
    ----------
    X_train : array-like, shape (N, D)
        Ma trận feature Train hữu hạn theo thứ tự ``config.FEATURES``.
    peak_table : pandas.DataFrame
        Kết quả thật do ``eda.kde_peaks`` trả về, có các cột feature,
        bandwidth_factor, prominence_fraction, peak_value, density, status.

    Returns
    -------
    pathlib.Path
        Đường dẫn hình ``s21_kde.png`` trong output mode active.

    Raises
    ------
    ValueError
        Nếu input sai shape/finite hoặc bảng peak thiếu schema cần để đánh dấu.

    Notes
    -----
    Đường mật độ được tính lại bằng chính bandwidth/grid đã duyệt để vẽ đường
    cong; vị trí peak lấy từ kết quả ``peak_table`` để marker khớp bảng sensitivity.
    Hàm không fit GMM/K-Means và không lựa chọn số cụm.
    """
    required_columns = {
        "feature", "bandwidth_factor", "prominence_fraction", "peak_value", "status"
    }
    values = np.asarray(X_train, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] != len(config.FEATURES):
        raise ValueError(
            f"X_train phải có shape (N, {len(config.FEATURES)}) với N >= 2; nhận {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("X_train phải chỉ chứa giá trị hữu hạn")
    if not required_columns.issubset(peak_table.columns):
        raise ValueError(f"peak_table thiếu cột: {sorted(required_columns - set(peak_table.columns))}")

    # STEP 1: Lọc cấu hình chính trong sensitivity; không tự tìm hay thay peak trong figure.
    primary = peak_table[
        (peak_table["bandwidth_factor"] == 1.0)
        & (peak_table["prominence_fraction"] == 0.05)
        & (peak_table["status"] == "ok")
    ]

    # STEP 2: Vẽ mỗi feature riêng, dùng Scott và grid giống logic của eda.kde_peaks.
    style.setup()
    fig, axes = plt.subplots(1, len(config.FEATURES), figsize=(12, 4.8), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for feature_index, feature_name in enumerate(config.FEATURES):
        column = values[:, feature_index]
        label = style.FEATURE_LABELS.get(feature_name, feature_name)
        if np.ptp(column) == 0.0:
            axes[feature_index].axvline(column[0], color=style.ACCENT, linestyle="--", label="Feature hằng")
            axes[feature_index].set_title(f"KDE {label} · hằng số")
            axes[feature_index].set_xlabel(label)
            axes[feature_index].set_ylabel("Mật độ")
            continue

        # STEP 3: Tái tạo KDE Scott chỉ để lấy đường cong; peak values vẫn lấy từ bảng đã tính.
        kde = gaussian_kde(column, bw_method="scott")
        bandwidth = float(kde.factor * np.std(column, ddof=1))
        grid = np.linspace(
            float(column.min() - config.KDE_GRID_BANDWIDTHS * bandwidth),
            float(column.max() + config.KDE_GRID_BANDWIDTHS * bandwidth),
            num=config.KDE_GRID_SIZE,
        )
        density = kde(grid)
        axes[feature_index].plot(grid, density, color=style.SERIES, linewidth=2.0, label="KDE Scott")

        # STEP 4: Dùng marker của bảng sensitivity để đảm bảo figure không suy ra peak mới.
        feature_peaks = primary[primary["feature"] == feature_name]
        if not feature_peaks.empty:
            axes[feature_index].scatter(
                feature_peaks["peak_value"],
                feature_peaks["density"],
                color=style.ACCENT,
                edgecolor="white",
                linewidth=0.8,
                s=55,
                zorder=3,
                label="Peak (prominence 5%)",
            )
            for peak in feature_peaks.itertuples(index=False):
                axes[feature_index].annotate(
                    f"{peak.peak_value:,.0f}",
                    (peak.peak_value, peak.density),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
        axes[feature_index].set_title(f"KDE {label} · N={len(values):,}")
        axes[feature_index].set_xlabel(label)
        axes[feature_index].set_ylabel("Mật độ")
        axes[feature_index].legend()

    fig.suptitle("Mật độ Train và các peak KDE · Scott × 1", fontsize=14, fontweight="bold")
    return style.save_fig(fig, 21, "kde")


def plot_zscore(X_train, contrast):
    """So sánh hình học và nhãn GMM của bốn phép biến đổi trên cùng Train.

    Parameters
    ----------
    X_train : array-like, shape (N, D)
        Ma trận feature Train gốc theo thứ tự ``config.FEATURES``.
    contrast : dict
        Kết quả ``scale.zscore_contrast`` gồm transformed arrays, fitted GMM,
        scaler và ma trận ARI.

    Returns
    -------
    pathlib.Path
        Đường dẫn hình ``s22_preprocessing.png`` trong output mode active.

    Raises
    ------
    ValueError
        Nếu contrast thiếu method/kết quả cần vẽ hoặc row shape không khớp.

    Notes
    -----
    Màu/marker hiển thị GMM MAP labels, được đánh lại thứ tự theo trung bình
    ``Total_Trans_Amt`` gốc tăng dần trong từng panel. Mỗi panel dùng toàn bộ
    cùng Train; churn không được dùng làm màu/nhãn.
    """
    values = np.asarray(X_train, dtype=np.float64)
    methods = ("raw", "standard", "minmax", "robust")
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != len(config.FEATURES):
        raise ValueError(
            f"X_train phải có shape (N, {len(config.FEATURES)}) với N > 0; nhận {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("X_train phải chỉ chứa giá trị hữu hạn")
    if not isinstance(contrast, dict) or not {"transformed", "gmm", "scalers", "ari_gmm", "ari_kmeans"}.issubset(contrast):
        raise ValueError("contrast thiếu transformed, gmm, scalers hoặc ma trận ARI")
    if any(method not in contrast["transformed"] or method not in contrast["gmm"] for method in methods):
        raise ValueError("contrast phải có kết quả cho raw/standard/minmax/robust")

    # STEP 1: Tạo panel 2×2; mọi panel sử dụng cùng N quan sát theo row order.
    style.setup()
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    for ax, method in zip(axes.ravel(), methods):
        transformed = np.asarray(contrast["transformed"][method], dtype=np.float64)
        labels = np.asarray(contrast["gmm"][method]["labels"], dtype=np.int64)
        if transformed.shape != values.shape or labels.shape != (values.shape[0],):
            raise ValueError(f"Kết quả contrast {method!r} không khớp số hàng/feature của X_train")
        model = contrast["gmm"][method]["model"]
        scaler = contrast["scalers"][method]
        means_original = model.means_ if scaler is None else scaler.inverse_transform(model.means_)
        if means_original.shape != (4, len(config.FEATURES)):
            raise ValueError(f"GMM {method!r} phải có means shape (4, D)")

        # STEP 2: Chuẩn hóa nhãn hiển thị theo Amt tăng dần, không mutate estimator.
        component_order = np.argsort(means_original[:, 1], kind="stable")
        display_ids = np.empty(4, dtype=np.int64)
        display_ids[component_order] = np.arange(4, dtype=np.int64)
        display_labels = display_ids[labels]
        for cluster_id in range(4):
            selected = display_labels == cluster_id
            ax.scatter(
                transformed[selected, 0],
                transformed[selected, 1],
                s=9,
                alpha=0.35,
                color=style.CLUSTER_COLORS[cluster_id],
                marker=style.CLUSTER_MARKERS[cluster_id],
                linewidths=0,
                label=f"Cụm {cluster_id + 1}",
            )

        # STEP 3: Tiêu đề báo ARI so raw; GMM và K-Means là hai đối chứng tách biệt.
        gmm_raw_ari = float(contrast["ari_gmm"].loc["raw", method])
        kmeans_raw_ari = float(contrast["ari_kmeans"].loc["raw", method])
        ax.set_title(
            f"{method} · ARI raw: GMM={gmm_raw_ari:.3f}, K-Means={kmeans_raw_ari:.3f}"
        )
        if method == "raw":
            ax.set_xlabel(style.FEATURE_LABELS.get(config.FEATURES[0], config.FEATURES[0]))
            ax.set_ylabel(style.FEATURE_LABELS.get(config.FEATURES[1], config.FEATURES[1]))
        else:
            ax.set_xlabel(f"{config.FEATURES[0]} (đã biến đổi)")
            ax.set_ylabel(f"{config.FEATURES[1]} (đã biến đổi)")
        ax.legend(title="GMM MAP", markerscale=1.4, ncol=2, fontsize=8)

    fig.suptitle(f"Hình học và phân cụm trên cùng Train · N={len(values):,}", fontsize=14, fontweight="bold")
    fig.text(
        0.5, -0.01,
        "Màu là nhãn GMM MAP, sắp theo mean Total_Trans_Amt gốc; không biểu thị churn.",
        ha="center", fontsize=9, color=style.INK_2,
    )
    return style.save_fig(fig, 22, "preprocessing")


def plot_zscore_ellipses(X_train, contrast):
    """Vẽ tâm và ellipse 2σ của GMM đối chứng trên bốn hệ tọa độ.

    Parameters
    ----------
    X_train : array-like, shape (N, 2)
        Feature Train gốc theo thứ tự config.FEATURES.
    contrast : dict
        Kết quả zscore_contrast, gồm transformed, scalers và gmm đã fit.

    Returns
    -------
    pathlib.Path
        Đường dẫn s22_preprocessing_ellipses.png theo output mode active.

    Notes
    -----
    Ellipse lấy từ covariance full của từng thành phần. Tâm và ellipse nằm
    trong hệ tọa độ của từng method. Hàm dùng kết quả đã có và không fit lại.
    """
    values = np.asarray(X_train, dtype=np.float64)
    methods = ("raw", "standard", "minmax", "robust")
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("X_train phải có shape (N, 2) và giá trị hữu hạn")
    if not isinstance(contrast, dict) or not {"transformed", "gmm", "scalers"}.issubset(contrast):
        raise ValueError("contrast thiếu transformed, gmm hoặc scalers")

    # STEP 1: Kiểm tra kết quả trước khi tạo hình để tránh hình dở khi input sai.
    panels = []
    for method in methods:
        if any(method not in contrast[key] for key in ("transformed", "gmm", "scalers")):
            raise ValueError(f"contrast thiếu kết quả {method}")
        transformed = np.asarray(contrast["transformed"][method], dtype=np.float64)
        result = contrast["gmm"][method]
        labels = np.asarray(result["labels"], dtype=np.int64)
        model = result["model"]
        if (transformed.shape != values.shape or labels.shape != (len(values),)
                or not np.isfinite(transformed).all() or model.means_.shape != (4, 2)
                or model.covariances_.shape != (4, 2, 2) or np.any((labels < 0) | (labels >= 4))):
            raise ValueError(f"Kết quả GMM {method} phải có K=4/full và khớp Train")
        scaler = contrast["scalers"][method]
        original_means = model.means_ if scaler is None else scaler.inverse_transform(model.means_)
        order = np.argsort(original_means[:, 1], kind="stable")
        panels.append((method, transformed, labels, model, order))

    # STEP 2: Dùng eigenvalue/eigenvector của covariance để vẽ ellipse qua style.
    style.setup()
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    for ax, (method, transformed, labels, model, order) in zip(axes.ravel(), panels):
        for display_id, component in enumerate(order):
            color = style.CLUSTER_COLORS[display_id]
            selected = labels == component
            ax.scatter(transformed[selected, 0], transformed[selected, 1], s=9, alpha=0.25,
                       color=color, marker=style.CLUSTER_MARKERS[display_id],
                       linewidths=0, label=f"Cụm {display_id + 1}")
            center = model.means_[component]
            style.draw_ellipse(ax, center, model.covariances_[component], color, n_std=2)
            ax.scatter(*center, s=95, color=color, marker="X", edgecolor="black", zorder=5)
        suffix = "đơn vị gốc" if method == "raw" else "đã biến đổi"
        ax.set(title=method, xlabel=f"{config.FEATURES[0]} ({suffix})",
               ylabel=f"{config.FEATURES[1]} ({suffix})")
        ax.legend(ncol=2, fontsize=8)
    fig.suptitle("GMM đối chứng · tâm và ellipse 2σ · K=4/full")
    return style.save_fig(fig, 22, "preprocessing_ellipses")

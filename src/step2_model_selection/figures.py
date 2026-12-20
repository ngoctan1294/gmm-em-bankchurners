"""Hình B2 từ kết quả Train đã tính, không fit model trong hàm vẽ."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src.shared import style


def _criteria_values(criteria, columns):
    """Kiểm tra bảng tiêu chí và sắp theo K để các trục dùng cùng thứ tự."""
    if not isinstance(criteria, pd.DataFrame) or not {"K", "covariance_type", *columns}.issubset(criteria.columns):
        raise ValueError("Bảng criteria thiếu cột cần vẽ")
    values = criteria.sort_values(["covariance_type", "K"])
    if values.empty or values.duplicated(["K", "covariance_type"]).any():
        raise ValueError("Bảng criteria phải có cặp K/covariance không trùng và không rỗng")
    return values


def _cov_style(covariance_type):
    """Màu và marker nhất quán cho từng loại covariance từ style.py."""
    return (
        style.COV_COLORS.get(covariance_type, style.SERIES),
        style.COV_MARKERS.get(covariance_type, "o"),
    )


def plot_bic_grid(grid):
    """Vẽ BIC theo K cho từng covariance từ bảng grid 2A."""
    if not isinstance(grid, dict) or not isinstance(grid.get("table"), pd.DataFrame):
        raise ValueError("grid phải chứa table của grid_bic")
    table = grid["table"]
    if not {"K", "covariance_type", "bic_manual", "valid"}.issubset(table.columns) or table.empty:
        raise ValueError("Bảng grid thiếu cột BIC hoặc trạng thái")
    # STEP 1: Chỉ nối điểm hợp lệ; candidate lỗi được giữ như khoảng trống trên đường.
    style.setup()
    fig, ax = plt.subplots(figsize=(8.6, 5.2), constrained_layout=True)
    for covariance, group in table.groupby("covariance_type", sort=False):
        group = group.sort_values("K")
        color, marker = _cov_style(str(covariance))
        scores = group["bic_manual"].where(group["valid"])
        ax.plot(group["K"], scores, marker=marker, color=color, lw=1.8, label=covariance)
    valid = table[table["valid"] & np.isfinite(table["bic_manual"])]
    if not valid.empty:
        best = valid.loc[valid["bic_manual"].idxmin()]
        ax.scatter([best["K"]], [best["bic_manual"]], marker="*", s=160, color=style.ACCENT,
                   edgecolor="white", linewidth=0.6, zorder=5,
                   label=f"Min quan sát K={int(best['K'])}/{best['covariance_type']}")
    ax.set(title="BIC theo K và covariance trên Train", xlabel="Số thành phần K", ylabel="BIC")
    ax.set_xticks(sorted(table["K"].unique()))
    ax.legend(title="Covariance")
    fig.text(
        0.5, -0.02,
        "Điểm không hợp lệ để trống. Dấu sao chỉ đánh dấu BIC nhỏ nhất trong grid hiện tại, không tự duyệt mô hình.",
        ha="center", fontsize=8.5, color=style.INK_2,
    )
    return style.save_fig(fig, 24, "bic_grid")


def plot_dbic(criteria):
    """Vẽ ΔBIC(K)=BIC(K−1)−BIC(K) riêng cho từng covariance."""
    values = _criteria_values(criteria, ["delta_bic_prev"])
    # STEP 1: K=1 không có K trước; bỏ các giá trị NA khỏi biểu đồ.
    style.setup()
    fig, ax = plt.subplots(figsize=(9.2, 5.2), constrained_layout=True)
    for covariance, group in values.groupby("covariance_type", sort=False):
        group = group.dropna(subset=["delta_bic_prev"])
        color, marker = _cov_style(str(covariance))
        ax.plot(group["K"], group["delta_bic_prev"], marker=marker, color=color, lw=1.8, label=covariance)
    ax.axhline(0, color=style.INK_2, linewidth=1.0, linestyle="--")
    ax.set(title="ΔBIC theo K trong cùng covariance · Train", xlabel="Số thành phần K",
           ylabel="ΔBIC(K) = BIC(K−1) − BIC(K)")
    ax.set_xticks(sorted(values["K"].unique()))
    ax.legend(title="Covariance")
    fig.text(
        0.5, -0.02,
        "ΔBIC tính riêng trong từng covariance (dương = cải thiện BIC so với K−1); K=1 để NA không vẽ.",
        ha="center", fontsize=8.5, color=style.INK_2,
    )
    return style.save_fig(fig, 24, "delta_bic")


def plot_bic_vs_icl(criteria):
    """Vẽ BIC và ICL-MAP theo K, hai panel thang riêng với đường riêng cho mỗi covariance."""
    values = _criteria_values(criteria, ["bic", "icl_map", "valid"])
    style.setup()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), constrained_layout=True)
    # STEP 1: Mỗi tiêu chí có thang riêng; chỉ dùng candidate hợp lệ.
    for ax, column, label in zip(axes, ("bic", "icl_map"), ("BIC", "ICL-MAP")):
        for covariance, group in values.groupby("covariance_type", sort=False):
            color, marker = _cov_style(str(covariance))
            scores = group[column].where(group["valid"])
            ax.plot(group["K"], scores, marker=marker, color=color, lw=1.8, label=covariance)
        valid = values[values["valid"] & values[column].notna() & np.isfinite(values[column])]
        if not valid.empty:
            best = valid.loc[valid[column].idxmin()]
            ax.scatter([best["K"]], [best[column]], marker="*", s=160, color=style.ACCENT,
                       edgecolor="white", linewidth=0.6,
                       label=f"Min K={int(best['K'])}/{best['covariance_type']}", zorder=5)
        ax.set(title=f"{label} theo K (thang riêng)", xlabel="Số thành phần K", ylabel=label)
        ax.set_xticks(sorted(values["K"].unique()))
        ax.legend(title="Covariance", fontsize=8.5)
    fig.suptitle("So sánh BIC và ICL-MAP trên Train · toàn grid", fontsize=13.5, fontweight="bold")
    fig.text(
        0.5, -0.02,
        "Hai panel dùng thang đo riêng; điểm lỗi để trống. Dấu sao chỉ đánh dấu minimum thực tế từng tiêu chí, không tự duyệt quyết định.",
        ha="center", fontsize=8.5, color=style.INK_2,
    )
    return style.save_fig(fig, 17, "bic_vs_icl")


def plot_cov_types():
    """Minh họa hình học covariance 2D bằng các ma trận xác định dương (Schematic).

    Các tâm và ma trận dưới đây dùng để minh họa định nghĩa, không lấy từ
    khách hàng hoặc model đã fit. Tied dùng cùng ma trận cho hai thành phần.
    """
    style.setup()
    fig, axes = plt.subplots(1, 4, figsize=(14.4, 4.3), constrained_layout=True)
    centers = (np.array([-1.0, -0.5]), np.array([1.0, 0.5]))
    covariances = {
        "spherical": (np.eye(2) * 0.45, np.eye(2) * 0.45),
        "diag": (np.diag([0.65, 0.25]), np.diag([0.25, 0.65])),
        "tied": (np.array([[0.6, 0.28], [0.28, 0.5]]),) * 2,
        "full": (np.array([[0.65, 0.3], [0.3, 0.45]]), np.array([[0.4, -0.22], [-0.22, 0.7]])),
    }
    # STEP 1: Vẽ cùng mức 2 độ lệch chuẩn và cùng giới hạn trục để so hình học.
    for ax, (name, matrices) in zip(axes, covariances.items()):
        for index, (center, covariance) in enumerate(zip(centers, matrices)):
            color = style.CLUSTER_COLORS[index]
            style.draw_ellipse_parametric(ax, center, covariance, color, n_std=2.0, lw=1.6, alpha_fill=0.10)
            ax.scatter(*center, marker=style.CLUSTER_MARKERS[index], color=color, s=48,
                       edgecolor="white", linewidth=0.6, zorder=4, label=f"C{index + 1}")
            ax.annotate(f"C{index + 1}", center, xytext=(5, 5), textcoords="offset points",
                        fontsize=8.5, fontweight="bold", color=style.INK)
        ax.set(title=f"{name} (schematic)", xlabel="Trục 1", xlim=(-3.2, 3.2), ylim=(-2.5, 2.5), aspect="equal")
    axes[0].set_ylabel("Trục 2")
    axes[-1].legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Hình học 4 cấu trúc covariance 2D · Schematic minh họa (2σ)", fontsize=13.5, fontweight="bold")
    fig.text(
        0.5, -0.03,
        "Schematic minh họa định nghĩa toán học (tâm và ma trận giả định), KHÔNG lấy từ dữ liệu BankChurners hay model đã fit.",
        ha="center", fontsize=8.5, color=style.INK_2,
    )
    return style.save_fig(fig, 18, "cov_types")


def plot_selection_metrics(criteria):
    """Vẽ AIC, CV mean ± sample SD (ddof=1) và mean uncertainty (K ≥ 2) trên toàn bộ candidate."""
    values = _criteria_values(criteria, ["aic", "cv_mean_ll", "cv_std_ll", "cv_valid", "valid", "mean_uncertainty"])
    style.setup()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), constrained_layout=True)
    # STEP 1: CV SD là độ phân tán mẫu giữa folds (ddof=1), không gọi là SE.
    for covariance, group in values.groupby("covariance_type", sort=False):
        color, marker = _cov_style(str(covariance))
        axes[0].plot(group["K"], group["aic"].where(group["valid"]), marker=marker, color=color,
                     lw=1.7, label=covariance)
        cv = group[group["cv_valid"] & group["cv_mean_ll"].notna() & group["cv_std_ll"].notna()]
        axes[1].errorbar(cv["K"], cv["cv_mean_ll"], yerr=cv["cv_std_ll"], marker=marker, color=color,
                         lw=1.5, capsize=3, label=covariance)
        axes[2].plot(group["K"], group["mean_uncertainty"].where(group["K"] >= 2),
                     marker=marker, color=color, lw=1.7, label=covariance)
    for ax, title, ylabel in zip(
        axes,
        ("AIC (nhỏ hơn tốt hơn)", "5-Fold CV · mean LL ± sample SD", "Mean uncertainty (chỉ K ≥ 2)"),
        ("AIC", "Mean validation log-likelihood", "mean(1 − max γ)"),
    ):
        ax.set(title=title, xlabel="Số thành phần K", ylabel=ylabel)
        ax.set_xticks(sorted(values["K"].unique()))
        ax.legend(title="Covariance", fontsize=8)
    fig.suptitle("Tiêu chí bổ sung trên Train · toàn grid", fontsize=13.5, fontweight="bold")
    fig.text(
        0.5, -0.02,
        "Thanh sai số CV biểu thị sample SD giữa các folds (ddof=1), KHÔNG phải SE. Mean uncertainty không xếp hạng K=1.",
        ha="center", fontsize=8.5, color=style.INK_2,
    )
    return style.save_fig(fig, "B4", "selection_metrics")


def _model_covariance(model, covariance_type, component):
    """Trả covariance 2D của một component từ estimator đã fit."""
    if covariance_type == "full":
        covariance = model.covariances_[component]
    elif covariance_type == "tied":
        covariance = model.covariances_
    elif covariance_type == "diag":
        covariance = np.diag(model.covariances_[component])
    elif covariance_type == "spherical":
        covariance = np.eye(2) * model.covariances_[component]
    else:
        raise ValueError(f"Covariance không hỗ trợ: {covariance_type}")
    covariance = np.asarray(covariance, dtype=np.float64)
    if covariance.shape != (2, 2) or not np.isfinite(covariance).all():
        raise ValueError("Covariance của component phải là ma trận 2×2 hữu hạn")
    eigenvalues = np.linalg.eigvalsh(covariance)
    if np.any(eigenvalues <= 0):
        raise ValueError("Covariance của component phải xác định dương")
    return covariance


def _display_components(model):
    """Sắp thứ tự hiển thị theo trung bình feature cuối, không đổi component model."""
    means = np.asarray(model.means_, dtype=np.float64)
    if means.ndim != 2 or means.shape[1] != 2 or not np.isfinite(means).all():
        raise ValueError("Means của model phải có shape (K, 2) và hữu hạn")
    # Thứ tự component của GMM tùy ý; xếp theo feature cuối để màu/nhãn dễ đọc.
    return np.argsort(means[:, -1], kind="stable")


def _component_palette(k):
    """Dùng màu theme cho bốn cụm, mở rộng bằng bảng màu phân loại khi K lớn hơn."""
    return style.component_palette(k)


def _component_markers(k):
    """Marker shapes là kênh phân biệt thứ hai khi nhiều component đứng chung panel."""
    return style.component_markers(k)


def _transform_component_params(mean_z, cov_z, scaler=None):
    """Chuyển mean và covariance từ Standardized Space về Original Space bằng S @ cov @ S."""
    mean_vec = np.asarray(mean_z, dtype=np.float64).reshape(2)
    cov_mat = np.asarray(cov_z, dtype=np.float64)
    if scaler is None:
        return mean_vec, cov_mat
    if not hasattr(scaler, "scale_") or not callable(getattr(scaler, "inverse_transform", None)):
        raise ValueError("scaler phải là StandardScaler đã fit có scale_ và inverse_transform")
    scale_vec = np.asarray(scaler.scale_, dtype=np.float64).reshape(2)
    if not np.isfinite(scale_vec).all() or np.any(scale_vec <= 0):
        raise ValueError("scaler.scale_ phải gồm các số thực dương hữu hạn")
    mean_orig = np.asarray(scaler.inverse_transform(mean_vec[None, :]), dtype=np.float64).reshape(2)
    scale_diag = np.diag(scale_vec)
    cov_orig = scale_diag @ cov_mat @ scale_diag
    return mean_orig, cov_orig


def _model_plot_bounds(observations, model_entries, *, scaler=None, n_std=2.0):
    """Tạo giới hạn chung bao phủ Train và các ellipse 2σ để so sánh panel công bằng."""
    lower = np.min(observations, axis=0).astype(np.float64)
    upper = np.max(observations, axis=0).astype(np.float64)
    for model, covariance_type in model_entries:
        order = _display_components(model)
        for component in order:
            mean = np.asarray(model.means_[component], dtype=np.float64)
            covariance = _model_covariance(model, covariance_type, int(component))
            mean, covariance = _transform_component_params(mean, covariance, scaler=scaler)
            radius = n_std * np.sqrt(np.diag(covariance))
            lower = np.minimum(lower, mean - radius)
            upper = np.maximum(upper, mean + radius)
    span = upper - lower
    padding = np.where(span > 0, span * 0.04, 0.5)
    return lower - padding, upper + padding


def _resolve_space_inputs(Z_train, *, X_train=None, scaler=None, space="standardized"):
    """Xác thực lựa chọn không gian vẽ (standardized vs original) và dữ liệu tương ứng."""
    if space not in ("standardized", "original"):
        raise ValueError("space phải là 'standardized' hoặc 'original'")
    z_obs = np.asarray(Z_train, dtype=np.float64)
    if z_obs.ndim != 2 or z_obs.shape[1] != 2 or len(z_obs) == 0 or not np.isfinite(z_obs).all():
        raise ValueError("Z_train phải là ma trận N×2 hữu hạn và không rỗng")
    if space == "standardized":
        return z_obs, z_obs, None
    if X_train is None or scaler is None:
        raise ValueError("Vẽ trên Original Space cần truyền đồng thời X_train và scaler đã fit")
    x_obs = np.asarray(X_train, dtype=np.float64)
    if x_obs.shape != z_obs.shape or not np.isfinite(x_obs).all():
        raise ValueError("X_train phải hữu hạn và cùng shape với Z_train")
    return z_obs, x_obs, scaler


def _plot_fitted_model(ax, z_observations, plot_observations, model, covariance_type,
                       lower, upper, title, *, scaler=None, highlight=False,
                       show_xlabel=True, show_ylabel=True):
    """Vẽ phân công MAP và ellipse 2σ tham số của model thực tế đã fit trên Train."""
    labels = np.asarray(model.predict(z_observations), dtype=np.int64)
    order = _display_components(model)
    colors = _component_palette(len(order))
    markers = _component_markers(len(order))
    original = scaler is not None

    for rank, component in enumerate(order):
        mean_z = np.asarray(model.means_[component], dtype=np.float64)
        cov_z = _model_covariance(model, covariance_type, int(component))
        mean, covariance = _transform_component_params(mean_z, cov_z, scaler=scaler)
        color = colors[rank]
        cluster = labels == component
        ax.scatter(plot_observations[cluster, 0], plot_observations[cluster, 1],
                   marker=markers[rank], color=color, s=5, alpha=0.24,
                   linewidths=0, rasterized=True, zorder=1)
        style.draw_ellipse_parametric(ax, mean, covariance, color, n_std=2.0, lw=1.25, alpha_fill=0.07)
        ax.scatter([mean[0]], [mean[1]], marker="X", s=44, color=color,
                   edgecolor="white", linewidth=0.8, zorder=4)
        ax.annotate(f"C{rank + 1}", mean, xytext=(4, 4), textcoords="offset points",
                    fontsize=8, fontweight="bold", color=style.INK,
                    bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "alpha": 0.85,
                          "edgecolor": "none"}, zorder=5)

    feature_labels = [style.FEATURE_LABELS.get(name, name) for name in config.FEATURES]
    scale_label = str(config.SCALER_CHOSEN)
    ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
    if not original:
        ax.set_aspect("equal")
    ax.set_title(
        title,
        fontsize=9.8,
        color=style.ACCENT if highlight else style.INK,
        fontweight="bold" if highlight else "normal",
    )
    if show_xlabel:
        ax.set_xlabel(feature_labels[0] if original else f"{feature_labels[0]} ({scale_label})", fontsize=9)
    if show_ylabel:
        ax.set_ylabel(feature_labels[1] if original else f"{feature_labels[1]} ({scale_label})", fontsize=9)
    if highlight:
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(style.ACCENT)
            spine.set_linewidth(2.2)
    ax.grid(True, alpha=0.45)


def _validate_model_plot_inputs(Z_train, grid):
    """Kiểm tra dữ liệu Train và model cache trước khi dựng hình fitted GMM."""
    observations = np.asarray(Z_train, dtype=np.float64)
    if (observations.ndim != 2 or observations.shape[1] != 2 or len(observations) == 0
            or not np.isfinite(observations).all()):
        raise ValueError("Z_train phải là ma trận N×2 hữu hạn và không rỗng")
    if (not isinstance(grid, dict) or not isinstance(grid.get("table"), pd.DataFrame)
            or not isinstance(grid.get("models"), dict)):
        raise ValueError("grid phải chứa table và models từ grid_bic")
    table = grid["table"]
    required = {"K", "covariance_type", "valid"}
    if not required.issubset(table.columns) or table.empty:
        raise ValueError("grid.table thiếu K, covariance_type hoặc valid")
    if table.duplicated(["K", "covariance_type"]).any():
        raise ValueError("grid.table không được có candidate trùng")
    return observations, table, grid["models"]


def plot_fitted_k_grid(Z_train, grid, covariance_type="full", *,
                       X_train=None, scaler=None, space="standardized", highlight_k=None):
    """Vẽ K-grid từ model cache trên Standardized Space hoặc Original Space.

    Mọi model đã fit trên cùng Z_train (không refit trong hàm vẽ). Màu, marker và
    nhãn C1…CK sắp theo trung bình feature cuối chỉ để hiển thị; ellipse là contour
    2σ tham số, không phải ranh giới phân lớp hay quy tắc chọn K.
    """
    _, table, models = _validate_model_plot_inputs(Z_train, grid)
    z_obs, plot_obs, active_scaler = _resolve_space_inputs(
        Z_train, X_train=X_train, scaler=scaler, space=space
    )
    candidates = table.loc[table["covariance_type"].eq(covariance_type)].sort_values("K")
    if candidates.empty:
        raise ValueError(f"Không có candidate covariance={covariance_type}")
    entries = []
    for row in candidates.itertuples(index=False):
        model = models.get((covariance_type, int(row.K))) if bool(row.valid) else None
        if model is not None:
            entries.append((model, covariance_type))
    if not entries:
        raise ValueError(f"Không có model hợp lệ cho covariance={covariance_type}")
    lower, upper = _model_plot_bounds(plot_obs, entries, scaler=active_scaler)

    ncols = min(5, len(candidates))
    nrows = int(np.ceil(len(candidates) / ncols))
    style.setup()
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows),
                             constrained_layout=True, squeeze=False, sharex=True, sharey=True)
    for idx, (ax, row) in enumerate(zip(axes.ravel(), candidates.itertuples(index=False))):
        k_val = int(row.K)
        model = models.get((covariance_type, k_val)) if bool(row.valid) else None
        is_highlight = highlight_k is not None and k_val == int(highlight_k)
        if model is None:
            ax.text(0.5, 0.5, "Candidate không hợp lệ", ha="center", va="center",
                    transform=ax.transAxes, color=style.INK_2)
            ax.set(title=f"K={k_val} · {covariance_type}", xlim=(lower[0], upper[0]),
                   ylim=(lower[1], upper[1]))
            if active_scaler is None:
                ax.set_aspect("equal")
            continue
        subtitle_bits = []
        if hasattr(row, "bic_manual") and pd.notna(row.bic_manual):
            subtitle_bits.append(f"BIC: {float(row.bic_manual):,.0f}")
        if hasattr(row, "icl_map") and pd.notna(row.icl_map):
            subtitle_bits.append(f"ICL: {float(row.icl_map):,.0f}")
        tag = " · Đã duyệt" if is_highlight else ""
        panel_title = f"K={k_val} · {covariance_type}{tag}"
        if subtitle_bits:
            panel_title += "\n" + " | ".join(subtitle_bits)
        _plot_fitted_model(
            ax, z_obs, plot_obs, model, covariance_type, lower, upper, panel_title,
            scaler=active_scaler, highlight=is_highlight,
            show_xlabel=(idx >= (nrows - 1) * ncols), show_ylabel=(idx % ncols == 0),
        )
    for ax in axes.ravel()[len(candidates):]:
        ax.set_visible(False)

    space_label = "Original Space · đơn vị gốc" if active_scaler is not None else "Standardized Space · Z-score, aspect=equal"
    fig.suptitle(
        f"GMM fitted trên cùng Train ({space_label}) · minh họa K, không phải tiêu chí chọn K",
        fontsize=13.5, fontweight="bold",
    )
    fig.text(
        0.5, -0.01,
        "Điểm: nhãn MAP · X: mean component · ellipse: contour 2σ tham số mô tả covariance (không phải biên phân lớp). "
        "Màu/marker/C-label xếp theo mean feature cuối chỉ để hiển thị.",
        ha="center", fontsize=9, color=style.INK_2,
    )
    suffix = "_original" if active_scaler is not None else ""
    return style.save_fig(fig, 24, f"fitted_gmm_k_grid_{covariance_type}{suffix}")


def plot_fitted_covariance_comparison(Z_train, grid, k, *,
                                      X_train=None, scaler=None, space="standardized",
                                      highlight_cov=None):
    """So sánh fit thực tế của các covariance tại cùng K trên Standardized hoặc Original Space."""
    _, table, models = _validate_model_plot_inputs(Z_train, grid)
    z_obs, plot_obs, active_scaler = _resolve_space_inputs(
        Z_train, X_train=X_train, scaler=scaler, space=space
    )
    k = int(k)
    candidates = table.loc[table["K"].eq(k)].set_index("covariance_type", drop=False)
    if candidates.empty:
        raise ValueError(f"Không có candidate tại K={k}")
    entries = []
    for covariance_type in config.COV_TYPES:
        if covariance_type not in candidates.index:
            continue
        row = candidates.loc[covariance_type]
        model = models.get((covariance_type, k)) if bool(row["valid"]) else None
        if model is not None:
            entries.append((covariance_type, model))
    if not entries:
        raise ValueError(f"Không có model hợp lệ tại K={k}")
    lower, upper = _model_plot_bounds(
        plot_obs, [(model, cov) for cov, model in entries], scaler=active_scaler
    )

    style.setup()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2), constrained_layout=True,
                             sharex=True, sharey=True)
    for idx, (ax, covariance_type) in enumerate(zip(axes.ravel(), config.COV_TYPES)):
        is_highlight = highlight_cov is not None and covariance_type == str(highlight_cov)
        if covariance_type not in candidates.index:
            ax.text(0.5, 0.5, "Không có candidate", ha="center", va="center", transform=ax.transAxes)
            ax.set(title=covariance_type, xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
            continue
        row = candidates.loc[covariance_type]
        model = models.get((covariance_type, k)) if bool(row["valid"]) else None
        if model is None:
            reason = str(row.get("reason", "Candidate không hợp lệ"))
            ax.text(0.5, 0.5, reason[:90], ha="center", va="center", transform=ax.transAxes,
                    color=style.INK_2, wrap=True)
            ax.set(title=covariance_type, xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
            continue
        tag = " · Đã duyệt" if is_highlight else ""
        panel_title = f"{covariance_type} · K={k}{tag}"
        if "bic_manual" in row and pd.notna(row["bic_manual"]) and "icl_map" in row and pd.notna(row["icl_map"]):
            panel_title += f"\nBIC: {float(row['bic_manual']):,.0f} | ICL-MAP: {float(row['icl_map']):,.0f}"
        _plot_fitted_model(
            ax, z_obs, plot_obs, model, covariance_type, lower, upper, panel_title,
            scaler=active_scaler, highlight=is_highlight,
            show_xlabel=(idx >= 2), show_ylabel=(idx % 2 == 0),
        )

    space_label = "Original Space · đơn vị gốc" if active_scaler is not None else "Standardized Space · Z-score, aspect=equal"
    fig.suptitle(f"Covariance fitted thực tế trên cùng Train ({space_label}) · K={k}",
                 fontsize=13.5, fontweight="bold")
    fig.text(
        0.5, -0.015,
        "Điểm: nhãn MAP riêng của từng model · X: mean component · ellipse: contour 2σ tham số (không phải biên phân lớp). "
        "Màu/marker/C-label xếp theo mean feature cuối trong từng panel.",
        ha="center", fontsize=9, color=style.INK_2,
    )
    suffix = "_original" if active_scaler is not None else ""
    return style.save_fig(fig, 18, f"fitted_covariance_k{k}{suffix}")

"""Hình B2 từ kết quả Train đã tính, không fit model trong hàm vẽ."""
import numpy as np
import pandas as pd

import config
from src.shared import style
import matplotlib.pyplot as plt


def _criteria_values(criteria, columns):
    """Kiểm tra bảng tiêu chí và sắp theo K để các trục dùng cùng thứ tự."""
    if not isinstance(criteria, pd.DataFrame) or not {"K", "covariance_type", *columns}.issubset(criteria.columns):
        raise ValueError("Bảng criteria thiếu cột cần vẽ")
    values = criteria.sort_values(["covariance_type", "K"])
    if values.empty or values.duplicated(["K", "covariance_type"]).any():
        raise ValueError("Bảng criteria phải có cặp K/covariance không trùng và không rỗng")
    return values


def plot_bic_grid(grid):
    """Vẽ BIC theo K cho từng covariance từ bảng grid 2A."""
    if not isinstance(grid, dict) or not isinstance(grid.get("table"), pd.DataFrame):
        raise ValueError("grid phải chứa table của grid_bic")
    table = grid["table"]
    if not {"K", "covariance_type", "bic_manual", "valid"}.issubset(table.columns) or table.empty:
        raise ValueError("Bảng grid thiếu cột BIC hoặc trạng thái")
    # STEP 1: Chỉ nối điểm hợp lệ; candidate lỗi được giữ như khoảng trống trên đường.
    style.setup()
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for covariance, group in table.groupby("covariance_type", sort=False):
        group = group.sort_values("K")
        scores = group["bic_manual"].where(group["valid"])
        ax.plot(group["K"], scores, marker="o", label=covariance)
    valid = table[table["valid"] & np.isfinite(table["bic_manual"])]
    if not valid.empty:
        best = valid.loc[valid["bic_manual"].idxmin()]
        ax.scatter([best["K"]], [best["bic_manual"]], marker="*", s=150, color=style.ACCENT,
                   zorder=5, label=f"Thấp nhất K={int(best['K'])}/{best['covariance_type']}")
    ax.set(title="BIC theo K và covariance trên Train", xlabel="Số thành phần K", ylabel="BIC")
    ax.set_xticks(sorted(table["K"].unique()))
    ax.legend()
    return style.save_fig(fig, 24, "bic_grid")


def plot_dbic(criteria):
    """Vẽ ΔBIC(K)=BIC(K−1)−BIC(K) riêng cho từng covariance."""
    values = _criteria_values(criteria, ["delta_bic_prev"])
    # STEP 1: K=1 không có K trước; bỏ các giá trị NA khỏi biểu đồ.
    style.setup()
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for covariance, group in values.groupby("covariance_type", sort=False):
        group = group.dropna(subset=["delta_bic_prev"])
        ax.plot(group["K"], group["delta_bic_prev"], marker="o", label=covariance)
    ax.axhline(0, color=style.INK_2, linewidth=1)
    ax.set(title="ΔBIC theo K trong cùng covariance", xlabel="Số thành phần K",
           ylabel="BIC(K−1) − BIC(K)")
    ax.set_xticks(sorted(values["K"].unique()))
    ax.legend(title="Covariance")
    return style.save_fig(fig, 24, "delta_bic")


def plot_bic_vs_icl(criteria):
    """Vẽ BIC và ICL-MAP theo K, với đường riêng cho mỗi covariance."""
    values = _criteria_values(criteria, ["bic", "icl_map", "valid"])
    style.setup()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    # STEP 1: Mỗi tiêu chí có thang riêng; chỉ dùng candidate hợp lệ.
    for ax, column, label in zip(axes, ("bic", "icl_map"), ("BIC", "ICL-MAP")):
        for covariance, group in values.groupby("covariance_type", sort=False):
            scores = group[column].where(group["valid"])
            ax.plot(group["K"], scores, marker="o", label=covariance)
        valid = values[values["valid"] & values[column].notna() & np.isfinite(values[column])]
        if not valid.empty:
            best = valid.loc[valid[column].idxmin()]
            ax.scatter([best["K"]], [best[column]], marker="*", s=150, color=style.ACCENT,
                       label=f"Min K={int(best['K'])}/{best['covariance_type']}", zorder=5)
        ax.set(title=f"{label} theo K", xlabel="Số thành phần K", ylabel=label)
        ax.set_xticks(sorted(values["K"].unique()))
        ax.legend(title="Covariance")
    return style.save_fig(fig, 17, "bic_vs_icl")


def plot_cov_types():
    """Minh họa hình học covariance 2D bằng các ma trận xác định dương.

    Các tâm và ma trận dưới đây dùng để minh họa định nghĩa, không lấy từ
    khách hàng hoặc model đã fit. Tied dùng cùng ma trận cho hai thành phần.
    """
    style.setup()
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), constrained_layout=True)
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
            style.draw_ellipse(ax, center, covariance, color, n_std=2)
            ax.scatter(*center, marker=style.CLUSTER_MARKERS[index], color=color, label=f"Cụm {index + 1}")
        ax.set(title=name, xlabel="Trục 1", xlim=(-3.2, 3.2), ylim=(-2.5, 2.5), aspect="equal")
    axes[0].set_ylabel("Trục 2")
    axes[-1].legend(loc="upper right")
    fig.suptitle("Hình học covariance 2D · minh họa")
    return style.save_fig(fig, 18, "cov_types")


def plot_selection_metrics(criteria):
    """Vẽ AIC, CV mean ± SD và uncertainty trên toàn bộ candidate."""
    values = _criteria_values(criteria, ["aic", "cv_mean_ll", "cv_std_ll", "cv_valid", "valid", "mean_uncertainty"])
    style.setup()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    # STEP 1: CV SD là độ phân tán giữa folds (ddof=1), không phải SE.
    for covariance, group in values.groupby("covariance_type", sort=False):
        axes[0].plot(group["K"], group["aic"].where(group["valid"]), marker="o", label=covariance)
        cv = group[group["cv_valid"] & group["cv_mean_ll"].notna() & group["cv_std_ll"].notna()]
        axes[1].errorbar(cv["K"], cv["cv_mean_ll"], yerr=cv["cv_std_ll"], marker="o",
                         capsize=3, label=covariance)
        axes[2].plot(group["K"], group["mean_uncertainty"].where(group["K"] >= 2),
                     marker="o", label=covariance)
    for ax, title, ylabel in zip(axes, ("AIC", "CV mean LL ± SD", "Mean uncertainty"),
                                ("AIC", "Mean log-likelihood", "Uncertainty")):
        ax.set(title=title, xlabel="Số thành phần K", ylabel=ylabel)
        ax.set_xticks(sorted(values["K"].unique()))
        ax.legend(title="Covariance", fontsize=8)
    fig.suptitle("Tiêu chí bổ sung trên Train · toàn grid")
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
    if k <= len(style.CLUSTER_COLORS):
        return list(style.CLUSTER_COLORS[:k])
    cmap = plt.get_cmap("tab10", k)
    return [cmap(index) for index in range(k)]


def _component_markers(k):
    """Marker shapes are a second channel when many components share one panel."""
    markers = ("o", "s", "^", "D", "v", "P", "X", "*", "<", ">")
    return [markers[index % len(markers)] for index in range(k)]


def _model_plot_bounds(observations, model_entries, n_std=2.0):
    """Tạo giới hạn chung bao phủ Train và các ellipse để so sánh panel công bằng."""
    lower = np.min(observations, axis=0).astype(np.float64)
    upper = np.max(observations, axis=0).astype(np.float64)
    for model, covariance_type in model_entries:
        order = _display_components(model)
        for component in order:
            mean = np.asarray(model.means_[component], dtype=np.float64)
            covariance = _model_covariance(model, covariance_type, int(component))
            radius = n_std * np.sqrt(np.diag(covariance))
            lower = np.minimum(lower, mean - radius)
            upper = np.maximum(upper, mean + radius)
    span = upper - lower
    padding = np.where(span > 0, span * 0.04, 0.5)
    return lower - padding, upper + padding


def _plot_fitted_model(ax, observations, model, covariance_type, lower, upper, title):
    """Vẽ phân công MAP và ellipse 2σ của model thực tế đã fit trên Train."""
    labels = np.asarray(model.predict(observations), dtype=np.int64)
    order = _display_components(model)
    colors = _component_palette(len(order))
    markers = _component_markers(len(order))

    for rank, component in enumerate(order):
        mean = np.asarray(model.means_[component], dtype=np.float64)
        covariance = _model_covariance(model, covariance_type, int(component))
        color = colors[rank]
        cluster = labels == component
        ax.scatter(observations[cluster, 0], observations[cluster, 1], marker=markers[rank],
                   color=color, s=5, alpha=0.24, linewidths=0, rasterized=True, zorder=1)
        style.draw_ellipse(ax, mean, covariance, color, n_std=2.0, lw=1.25, alpha_fill=0.07)
        ax.scatter([mean[0]], [mean[1]], marker="X", s=42, color=color,
                   edgecolor="white", linewidth=0.8, zorder=4)
        ax.annotate(f"C{rank + 1}", mean, xytext=(4, 4), textcoords="offset points",
                    fontsize=8, fontweight="bold", color=style.INK,
                    bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "alpha": 0.85,
                          "edgecolor": "none"}, zorder=5)

    labels = [style.FEATURE_LABELS.get(name, name) for name in config.FEATURES]
    scale_label = str(config.SCALER_CHOSEN)
    ax.set(title=title, xlabel=f"{labels[0]} ({scale_label})", ylabel=f"{labels[1]} ({scale_label})",
           xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), aspect="equal")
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


def plot_fitted_k_grid(Z_train, grid, covariance_type="full"):
    """Vẽ K-grid từ model cache; hình hỗ trợ review, không chọn K tự động.

    Mọi model đã fit trên cùng Z_train. Màu và nhãn C1…CK chỉ dành cho hình,
    sắp theo trung bình feature cuối; ellipse là contour 2σ, không phải ranh giới MAP.
    """
    observations, table, models = _validate_model_plot_inputs(Z_train, grid)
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
    lower, upper = _model_plot_bounds(observations, entries)

    ncols = min(5, len(candidates))
    nrows = int(np.ceil(len(candidates) / ncols))
    style.setup()
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.7 * nrows),
                             constrained_layout=True, squeeze=False, sharex=True, sharey=True)
    for ax, row in zip(axes.ravel(), candidates.itertuples(index=False)):
        model = models.get((covariance_type, int(row.K))) if bool(row.valid) else None
        if model is None:
            ax.text(0.5, 0.5, "Candidate không hợp lệ", ha="center", va="center",
                    transform=ax.transAxes, color=style.INK_2)
            ax.set(title=f"K={int(row.K)} · {covariance_type}", xlim=(lower[0], upper[0]),
                   ylim=(lower[1], upper[1]), aspect="equal")
            continue
        _plot_fitted_model(ax, observations, model, covariance_type, lower, upper,
                           f"K={int(row.K)} · {covariance_type}")
    for ax in axes.ravel()[len(candidates):]:
        ax.set_visible(False)
    fig.suptitle("GMM fitted trên cùng Train · minh họa K, không phải tiêu chí chọn K", fontsize=14,
                 fontweight="bold")
    fig.text(0.5, -0.008,
             "Điểm: nhãn MAP · X: mean component · ellipse: 2σ covariance (không phải biên phân lớp). "
             "Màu/marker/C-label xếp theo mean feature cuối, chỉ để hiển thị.",
             ha="center", fontsize=9, color=style.INK_2)
    return style.save_fig(fig, 24, f"fitted_gmm_k_grid_{covariance_type}")


def plot_fitted_covariance_comparison(Z_train, grid, k):
    """So sánh fit thực tế của các covariance tại cùng K và cùng Train."""
    observations, table, models = _validate_model_plot_inputs(Z_train, grid)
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
    lower, upper = _model_plot_bounds(observations, [(model, cov) for cov, model in entries])

    style.setup()
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True,
                             sharex=True, sharey=True)
    for ax, covariance_type in zip(axes.ravel(), config.COV_TYPES):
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
        _plot_fitted_model(ax, observations, model, covariance_type, lower, upper,
                           f"{covariance_type} · K={k}")
    fig.suptitle(f"Covariance fitted thực tế trên cùng Train · K={k}", fontsize=14, fontweight="bold")
    fig.text(0.5, -0.01,
             "Điểm: nhãn MAP riêng của từng model · X: mean component · ellipse: 2σ covariance. "
             "Màu/marker/C-label xếp theo mean feature cuối trong từng panel.",
             ha="center", fontsize=9, color=style.INK_2)
    return style.save_fig(fig, 18, f"fitted_covariance_k{k}")

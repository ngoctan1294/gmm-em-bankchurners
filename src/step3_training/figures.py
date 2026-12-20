"""Hình B3 từ trace đã xác minh và model cuối đã fit; không fit trong hàm vẽ."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from sklearn.utils.validation import check_is_fitted

import config
from src.shared import style


ELLIPSE_N_STD = 2.0


def plot_em_snapshots(trace_result):
    """Vẽ snapshot Init/mốc EM/Final và đường đi tâm của winning restart.

    Parameters
    ----------
    trace_result : dict
        Trace sklearn đã xác minh, được pipeline bổ sung
        ``selected_sample_coordinates``, ``display_order`` và ``axis_limits``.
        Gamma/label của 10 điểm phải lấy từ đúng snapshot tương ứng.

    Returns
    -------
    dict[str, object]
        ``panel`` và ``mean_trajectory`` là đường dẫn PNG; ``snapshots`` ánh xạ
        iteration/phase sang từng PNG được lưu.

    Raises
    ------
    TypeError, ValueError, RuntimeError
        Nếu trace winner, snapshot, posterior hoặc plot context chưa được xác minh.
    """
    # STEP 1: Xác minh trace và phần context hình trước khi tạo figure.
    snapshots, sample_xy, display_order, limits, covariance_type = _validate_plot_trace(trace_result)
    selected = _milestone_snapshots(snapshots)
    n_components = np.asarray(selected[0][0]["means"]).shape[0]
    colors, markers = _component_styles(n_components)

    # STEP 2: Vẽ từng snapshot với cùng 10 mẫu, cùng trục và covariance thật tại mốc.
    individual_paths = {}
    for snapshot, label, key in selected:
        style.setup()
        fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
        _draw_snapshot(ax, snapshot, sample_xy, display_order, colors, markers, covariance_type)
        _set_axes(ax, limits)
        ax.set_title(f"{label} · actual mean LL={float(snapshot['mean_ll']):.6g}")
        individual_paths[key] = str(style.save_fig(fig, 14, f"em_snapshot_{key}"))

    # STEP 3: Tạo panel chung; mọi ô có cùng sample và giới hạn trục.
    style.setup()
    columns = 3
    rows = int(np.ceil(len(selected) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(15, 4.8 * rows), constrained_layout=True)
    axes = np.asarray(axes, dtype=object).reshape(-1)
    for ax, (snapshot, label, _) in zip(axes, selected):
        _draw_snapshot(ax, snapshot, sample_xy, display_order, colors, markers, covariance_type)
        _set_axes(ax, limits)
        ax.set_title(f"{label} · mean LL={float(snapshot['mean_ll']):.6g}")
    for ax in axes[len(selected):]:
        ax.set_visible(False)
    fig.suptitle("Winning restart sklearn · snapshot cùng trục và cùng 10 mẫu Train",
                 fontsize=13.5, fontweight="bold")
    fig.text(
        0.5, -0.015,
        "Mọi panel dùng chung giới hạn trục (aspect='equal') và cùng 10 mẫu cố định. Ellipse 2σ mô tả hiệp phương sai tại mốc, không phải biên phân lớp.",
        ha="center", fontsize=9, color=style.INK_2,
    )
    panel_path = str(style.save_fig(fig, 14, "em_snapshots"))

    # STEP 4: Vẽ mean path theo component identity gốc, màu lấy theo thứ tự cuối.
    style.setup()
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    _draw_mean_trajectory(ax, snapshots, display_order, colors, markers)
    _set_axes(ax, limits)
    ax.set_title("Đường đi tâm theo iteration · winning restart sklearn")
    fig.text(
        0.5, -0.015,
        "Mũi tên nối tâm thành phần qua từng M-step thực từ Init đến Final; màu và nhãn C1..CK theo thứ tự cuối (order).",
        ha="center", fontsize=8.5, color=style.INK_2,
    )
    trajectory_path = str(style.save_fig(fig, 14, "em_mean_trajectory"))
    return {
        "panel": panel_path,
        "mean_trajectory": trajectory_path,
        "snapshots": individual_paths,
        "ellipse_level_sigma": ELLIPSE_N_STD,
        "selected_iterations": [int(item[0]["iteration"]) for item in selected],
    }


def plot_ll_curve(trace_result):
    """Vẽ actual mean LL và lower bound sklearn thành hai đại lượng riêng.

    Parameters
    ----------
    trace_result : dict
        History Init/post-M-step của winning restart đã được xác minh.

    Returns
    -------
    str
        Đường dẫn PNG actual mean LL theo iteration.

    Raises
    ------
    TypeError, ValueError, RuntimeError
        Nếu trace hoặc dãy likelihood sai shape/không hữu hạn.
    """
    # STEP 1: Chỉ đọc likelihood đã ghi trong trace; không gọi estimator để fit/predict.
    snapshots = _validated_snapshots(trace_result)
    iterations = np.asarray([row["iteration"] for row in snapshots], dtype=np.int64)
    mean_ll = np.asarray([row["mean_ll"] for row in snapshots], dtype=np.float64)
    if not np.isfinite(mean_ll).all() or np.any(np.diff(iterations) <= 0):
        raise ValueError("Iteration phải tăng và actual mean LL phải hữu hạn")

    # STEP 2: Lower bound được vẽ nét đứt riêng, kèm đúng semantics của hook sklearn.
    bound_iterations, lower_bounds = [], []
    for row in snapshots:
        value = row.get("sklearn_lower_bound")
        if value is not None and np.isfinite(float(value)):
            bound_iterations.append(int(row["iteration"]))
            lower_bounds.append(float(value))

    # STEP 3: Đánh dấu iteration hội tụ thực tế; không tạo thêm điểm cuối giả.
    style.setup()
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(iterations, mean_ll, marker="o", color=style.SERIES, label="Actual mean LL · model.score")
    if lower_bounds:
        ax.plot(bound_iterations, lower_bounds, marker="x", linestyle="--", color=style.ACCENT,
                label="sklearn lower_bound · E-step trước M-step kế")
    if bool(trace_result.get("converged")):
        n_iter = int(trace_result["n_iter"])
        ax.axvline(n_iter, color=style.INK_2, linestyle=":", label=f"Hội tụ sau {n_iter} M-step")
    ax.set(title="Likelihood theo iteration · winning restart sklearn",
           xlabel="Iteration (Init = 0; mỗi vòng là một M-step)", ylabel="Log-likelihood trung bình")
    ax.legend()
    fig.text(
        0.5, -0.02,
        "Actual mean LL (model.score trên toàn Z_train) được tách riêng khỏi sklearn lower_bound_ (đo tại E-step trước M-step kế).",
        ha="center", fontsize=8.5, color=style.INK_2,
    )
    return str(style.save_fig(fig, 14, "em_ll_curve"))


def plot_clusters(model, Z_train):
    """Vẽ dự đoán MAP cuối, tâm và covariance trên toàn bộ Train.

    Parameters
    ----------
    model : sklearn.mixture.GaussianMixture đã fit
        Model B3; estimator không bị mutate.
    Z_train : array-like, shape (N, 2)
        Toàn bộ Train trong không gian đã preprocessing; không chứa Test.

    Returns
    -------
    str
        Đường dẫn PNG scatter/ellipse/tâm của model cuối.

    Raises
    ------
    TypeError, ValueError
        Nếu model chưa fit hoặc Z_train không phải ma trận hữu hạn hai feature.
    """
    # STEP 1: Kiểm tra model và input; labels/probabilities lấy từ estimator đã fit.
    check_is_fitted(model, attributes=["weights_", "means_", "covariances_"])
    observations = np.asarray(Z_train, dtype=np.float64)
    if (observations.ndim != 2 or observations.shape[1] != 2
            or observations.shape[0] == 0 or not np.isfinite(observations).all()):
        raise ValueError("Z_train phải là ma trận hữu hạn, không rỗng, shape (N,2)")
    if observations.shape[1] != model.means_.shape[1]:
        raise ValueError("Số feature của Z_train không khớp model")
    labels = np.asarray(model.predict(observations), dtype=np.int64)
    order = np.argsort(np.asarray(model.means_, dtype=np.float64)[:, 1], kind="stable")
    colors, markers = _component_styles(model.n_components)
    display_rank = {int(component): rank for rank, component in enumerate(order)}

    # STEP 2: Mọi điểm Train dùng nhãn MAP thật; màu/marker map qua thứ tự mean feature 1.
    style.setup()
    fig, ax = plt.subplots(figsize=(9, 7.2), constrained_layout=True)
    for rank, component in enumerate(order):
        component = int(component)
        mask = labels == component
        color, marker = colors[rank], markers[rank]
        display_label = rank + 1
        ax.scatter(observations[mask, 0], observations[mask, 1], s=8, alpha=0.35,
                   color=color, marker=marker, linewidths=0, rasterized=True, zorder=1,
                   label=f"C{display_label} · n={int(mask.sum()):,}")

    # STEP 3: Elip 2σ tham số theo eigenvectors/eigenvalues, tâm X và nhãn trực tiếp C1..CK.
    covariances = _full_covariances(model)
    for rank, component in enumerate(order):
        component = int(component)
        color = colors[rank]
        mean = model.means_[component]
        style.draw_ellipse_parametric(ax, mean, covariances[component], color,
                                      n_std=ELLIPSE_N_STD, lw=1.8, alpha_fill=0.09)
        ax.scatter(*mean, marker="X", s=105, color=color,
                   edgecolor="white", linewidth=0.9, zorder=5,
                   label=f"Tâm C{rank + 1}")
        ax.annotate(
            f"C{rank + 1}", mean, xytext=(6, 6), textcoords="offset points",
            fontsize=9.5, fontweight="bold", color=style.INK,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "alpha": 0.88,
                  "edgecolor": color, "linewidth": 0.8},
            zorder=6,
        )

    # STEP 4: Trục cùng tỉ lệ (aspect='equal') ghi rõ hai feature chuẩn hóa và giới hạn diễn giải.
    feature_labels = [style.FEATURE_LABELS.get(config.FEATURES[index], config.FEATURES[index]) for index in range(2)]
    ax.set(
        title=f"Phân cụm cuối trên Train · K={model.n_components}, covariance={model.covariance_type}, N={len(observations):,}",
        xlabel=f"{feature_labels[0]} (đã chuẩn hóa)",
        ylabel=f"{feature_labels[1]} (đã chuẩn hóa)",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.legend(ncol=2, fontsize=8.5, loc="upper left")
    fig.text(
        0.5, -0.02,
        "Điểm: nhãn MAP trên toàn Z_train · X: tâm cụm · Ellipse = 2σ covariance (không phải biên phân lớp hay 95% xác suất). "
        "Nhãn C1..CK sắp theo mean Total_Trans_Amt tăng dần (không mutate model).",
        ha="center", fontsize=8.5, color=style.INK_2,
    )
    return str(style.save_fig(fig, 25, "final_clusters"))


def _validated_snapshots(trace_result):
    """Kiểm tra chuỗi snapshot Init/post-M-step từ đúng winning restart."""
    # STEP 1: Không cho trace K=2 hoặc history chưa xác minh được dùng làm trajectory chính.
    if not isinstance(trace_result, dict):
        raise TypeError("trace_result phải là dict")
    snapshots = trace_result.get("snapshots")
    if trace_result.get("winning_restart_verified") is not True or not isinstance(snapshots, list):
        raise RuntimeError("Cần trace winning restart đã xác minh")
    if not snapshots or snapshots[0].get("phase") != "init":
        raise ValueError("Snapshot đầu tiên phải là Init")
    n_iter = int(trace_result.get("n_iter", -1))
    if len(snapshots) != n_iter + 1:
        raise ValueError("Trace phải có Init và đúng số snapshot M-step")
    iterations = [int(row.get("iteration", -1)) for row in snapshots]
    if iterations != list(range(n_iter + 1)):
        raise ValueError("Iteration trace phải liên tục từ Init=0 đến Final")
    return snapshots


def _validate_plot_trace(trace_result):
    """Kiểm tra tọa độ mẫu, posterior và trục chung trước khi vẽ snapshots."""
    # STEP 1: Dùng chung validation winner/iterations với đồ thị LL.
    snapshots = _validated_snapshots(trace_result)
    sample_xy = np.asarray(trace_result.get("selected_sample_coordinates"), dtype=np.float64)
    sample_ids = np.asarray(trace_result.get("selected_sample_ids"), dtype=np.int64)
    n_components = np.asarray(snapshots[0].get("means"), dtype=np.float64).shape[0]
    display_order = np.asarray(trace_result.get("display_order"), dtype=np.int64)
    limits = np.asarray(trace_result.get("axis_limits"), dtype=np.float64)
    if sample_xy.ndim != 2 or sample_xy.shape[1] != 2 or len(sample_xy) != len(sample_ids):
        raise ValueError("selected_sample_coordinates phải khớp selected_sample_ids và có 2 feature")
    if display_order.shape != (n_components,) or not np.array_equal(
        np.sort(display_order), np.arange(n_components)
    ):
        raise ValueError("display_order phải là permutation component hợp lệ")
    if limits.shape != (2, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("axis_limits phải có hai cặp min/max hữu hạn tăng dần")

    # STEP 2: Gamma/label từng snapshot phải là posterior thật cùng các tọa độ được vẽ.
    for row in snapshots:
        means = np.asarray(row.get("means"), dtype=np.float64)
        gamma = np.asarray(row.get("sample_gamma"), dtype=np.float64)
        labels = np.asarray(row.get("sample_labels"), dtype=np.int64)
        ids = np.asarray(row.get("selected_sample_ids"), dtype=np.int64)
        if (means.shape != (n_components, 2) or gamma.shape != (len(sample_ids), n_components)
                or labels.shape != (len(sample_ids),) or not np.array_equal(ids, sample_ids)):
            raise ValueError("Snapshot means/gamma/labels không khớp mẫu cố định")
        if (not np.isfinite(means).all() or not np.isfinite(gamma).all()
                or not np.allclose(gamma.sum(axis=1), 1.0, rtol=1e-8, atol=1e-10)
                or np.any(labels < 0) or np.any(labels >= n_components)):
            raise ValueError("Means/gamma/labels snapshot không hợp lệ")
        covariance_type = trace_result.get("covariance_type")
        covariances = _full_covariances_from_snapshot(row, n_components, covariance_type)
        if not np.isfinite(covariances).all():
            raise ValueError("Covariance snapshot phải hữu hạn")
    if not np.isfinite(sample_xy).all():
        raise ValueError("Tọa độ mẫu cố định phải hữu hạn")
    covariance_type = trace_result.get("covariance_type")
    if covariance_type not in {"full", "tied", "diag", "spherical"}:
        raise ValueError("Trace phải ghi covariance_type của estimator thắng")
    return snapshots, sample_xy, display_order, limits, covariance_type


def _milestone_snapshots(snapshots):
    """Chọn Init, mốc có thật 1/2/3/5/10 và Final, bỏ trùng iteration."""
    # STEP 1: Giữ đúng snapshot tồn tại; không dựng iteration vượt quá trace thực tế.
    by_iteration = {int(row["iteration"]): row for row in snapshots}
    n_iter = max(by_iteration)
    selected_iterations = [0, *(value for value in (1, 2, 3, 5, 10) if value in by_iteration), n_iter]
    selected_iterations = list(dict.fromkeys(selected_iterations))
    result = []
    for iteration in selected_iterations:
        row = by_iteration[iteration]
        final = iteration == n_iter
        label = "Init" if iteration == 0 else f"Iteration {iteration}"
        if final and iteration != 0:
            label += " · Final"
        key = "init" if iteration == 0 else f"iter_{iteration:02d}" + ("_final" if final else "")
        result.append((row, label, key))
    return result


def _draw_snapshot(ax, snapshot, sample_xy, display_order, colors, markers, covariance_type):
    """Vẽ elip và 10 mẫu theo posterior/label của đúng snapshot."""
    # STEP 1: Map component nội bộ sang màu cụm theo order cuối, giữ identity giữa các vòng.
    rank_by_component = {int(component): rank for rank, component in enumerate(display_order)}
    covariances = _full_covariances_from_snapshot(snapshot, len(display_order), covariance_type)
    for component in range(len(display_order)):
        rank = rank_by_component[component]
        color = colors[rank]
        mean = snapshot["means"][component]
        style.draw_ellipse_parametric(ax, mean, covariances[component], color,
                                      n_std=ELLIPSE_N_STD, lw=1.5, alpha_fill=0.08)
        ax.scatter(*mean, marker="X", s=75, color=color,
                   edgecolor="white", linewidth=0.7, zorder=5,
                   label=f"Tâm C{rank + 1}")
        ax.annotate(
            f"C{rank + 1}", mean, xytext=(4, 4), textcoords="offset points",
            fontsize=8, fontweight="bold", color=style.INK,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
            zorder=6,
        )

    # STEP 2: Mẫu được tô theo MAP thật; alpha và nhãn số biểu diễn posterior max thật.
    gamma = np.asarray(snapshot["sample_gamma"], dtype=np.float64)
    labels = np.asarray(snapshot["sample_labels"], dtype=np.int64)
    for position, (point, component) in enumerate(zip(sample_xy, labels)):
        rank = rank_by_component[int(component)]
        confidence = float(gamma[position].max())
        rgba = to_rgba(colors[rank], alpha=0.30 + 0.70 * confidence)
        ax.scatter(point[0], point[1], color=[rgba], marker=markers[rank], s=54,
                   edgecolor=style.INK, linewidth=0.45, zorder=6)
        ax.annotate(f"{confidence:.2f}", point, xytext=(3, 3), textcoords="offset points",
                    fontsize=7, color=style.INK_2)
    ax.text(0.01, 0.01, "Ellipse = 2σ · số cạnh điểm = max posterior γ",
            transform=ax.transAxes, fontsize=8, color=style.INK_2)
    ax.legend(fontsize=8, ncol=2)


def _draw_mean_trajectory(ax, snapshots, display_order, colors, markers):
    """Vẽ mũi tên từ tâm qua các trạng thái liên tục của từng component."""
    # STEP 1: Mỗi dãy theo index nội bộ; màu/legend theo permutation của model cuối.
    for rank, component in enumerate(display_order):
        points = np.asarray([row["means"][component] for row in snapshots], dtype=np.float64)
        color, marker = colors[rank], markers[rank]
        ax.plot(points[:, 0], points[:, 1], color=color, linewidth=1.8,
                marker=marker, markersize=4, label=f"Cụm cuối {rank + 1}")
        for start, end in zip(points[:-1], points[1:]):
            ax.annotate("", xy=end, xytext=start,
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 1.2})
        ax.annotate("Init", points[0], xytext=(4, 4), textcoords="offset points", fontsize=8)
        ax.annotate(f"Final · {len(snapshots) - 1}", points[-1],
                    xytext=(4, -10), textcoords="offset points", fontsize=8)
    ax.legend()


def _set_axes(ax, limits):
    """Áp dụng giới hạn chung tính từ toàn Train và mọi ellipse snapshot."""
    # STEP 1: Trục x/y dùng chung để khác biệt hình học không do autoscale.
    ax.set_xlim(float(limits[0, 0]), float(limits[0, 1]))
    ax.set_ylim(float(limits[1, 0]), float(limits[1, 1]))
    ct_label = style.FEATURE_LABELS.get(config.FEATURES[0], config.FEATURES[0])
    amt_label = style.FEATURE_LABELS.get(config.FEATURES[1], config.FEATURES[1])
    ax.set_xlabel(f"{ct_label} (đã chuẩn hóa)")
    ax.set_ylabel(f"{amt_label} (đã chuẩn hóa)")
    ax.set_aspect("equal", adjustable="box")


def _component_styles(n_components):
    """Cấp màu/marker cho mọi component, tối thiểu giữ mapping style bốn cụm."""
    # STEP 1: Bốn màu/marker chuẩn được dùng trước; K lớn hơn thì bổ sung palette tab10.
    palette = list(style.CLUSTER_COLORS)
    markers = list(style.CLUSTER_MARKERS)
    if n_components > len(palette):
        cmap = plt.get_cmap("tab10")
        palette.extend([cmap(index % 10) for index in range(n_components - len(palette))])
        markers.extend(["o", "s", "^", "D", "v", "P", "X", "*", "+", "<"])
    return palette[:n_components], markers[:n_components]


def _full_covariances(model):
    """Chuẩn hóa covariance sklearn sang (K,D,D) để vẽ mà không sửa estimator."""
    # STEP 1: Chuyển từng loại covariance về ma trận đối xứng full.
    k, d = model.means_.shape
    covariance = np.asarray(model.covariances_, dtype=np.float64)
    if model.covariance_type == "full" and covariance.shape == (k, d, d):
        return covariance
    if model.covariance_type == "tied" and covariance.shape == (d, d):
        return np.broadcast_to(covariance, (k, d, d))
    if model.covariance_type == "diag" and covariance.shape == (k, d):
        full = np.zeros((k, d, d), dtype=np.float64)
        diagonal = np.arange(d)
        full[:, diagonal, diagonal] = covariance
        return full
    if model.covariance_type == "spherical" and covariance.shape == (k,):
        return covariance[:, None, None] * np.eye(d, dtype=np.float64)[None, :, :]
    raise ValueError("covariances_ không đúng shape với covariance_type")


def _full_covariances_from_snapshot(snapshot, n_components, covariance_type):
    """Chuyển covariance trace sang ma trận full theo loại đã ghi trong trace."""
    # STEP 1: Đọc representation theo đúng loại covariance đã dùng khi fit.
    covariance = np.asarray(snapshot.get("covariances"), dtype=np.float64)
    means = np.asarray(snapshot.get("means"), dtype=np.float64)
    if means.ndim != 2 or means.shape[0] != n_components:
        raise ValueError("means snapshot phải có shape (K,D)")
    k, d = means.shape
    if covariance_type == "full" and covariance.shape == (k, d, d):
        result = covariance
    elif covariance_type == "tied" and covariance.shape == (d, d):
        result = np.broadcast_to(covariance, (k, d, d))
    elif covariance_type == "diag" and covariance.shape == (k, d):
        result = np.zeros((k, d, d), dtype=np.float64)
        diagonal = np.arange(d)
        result[:, diagonal, diagonal] = covariance
    elif covariance_type == "spherical" and covariance.shape == (k,):
        result = covariance[:, None, None] * np.eye(d, dtype=np.float64)[None, :, :]
    else:
        raise ValueError("covariances snapshot không đúng shape sklearn")
    for matrix in result:
        if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
            raise ValueError("Covariance snapshot phải đối xứng để vẽ ellipse")
        if float(np.linalg.eigvalsh(matrix).min()) <= 0.0:
            raise ValueError("Covariance snapshot phải xác định dương")
    return result

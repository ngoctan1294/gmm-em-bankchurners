"""Các hàm vẽ biểu đồ cho Chương 4 (Step 4: Winning-Restart Trace & model cuối).

Chỉ tiêu thụ `b3_trace` và `b3_model` đã xác minh, KHÔNG fit mô hình bên trong.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba

from .chart_style import (
    ACCENT,
    FEATURES,
    INK,
    INK_2,
    SERIES,
    component_markers,
    component_palette,
    draw_cov_ellipse_parametric,
    full_covariances_array,
    setup_chart_style,
    snapshot_covariances_array,
)


def _trace_axis_bounds(Z_train, snapshots, covariance_type, n_std=2.0):
    all_means = np.concatenate([np.asarray(s["means"], dtype=np.float64) for s in snapshots], axis=0)
    all_covs = [snapshot_covariances_array(s, covariance_type) for s in snapshots]
    all_radii = np.concatenate(
        [n_std * np.sqrt(np.maximum(np.linalg.eigvalsh(cov), 0.0))[:, -1:] for cov in all_covs],
        axis=0,
    )
    lo = np.minimum(Z_train.min(axis=0), (all_means - all_radii).min(axis=0))
    hi = np.maximum(Z_train.max(axis=0), (all_means + all_radii).max(axis=0))
    pad = np.maximum((hi - lo) * 0.04, 0.05)
    return (float(lo[0] - pad[0]), float(hi[0] + pad[0])), (float(lo[1] - pad[1]), float(hi[1] + pad[1]))


def plot_winning_restart_trajectory(Z_train, b3_model, b3_order, b3_trace, out_dir, n_std=2.0):
    """Vẽ 3 biểu đồ mục 4.5: Snapshots (4.5A), Đường đi tâm (4.5B) và Đường cong LL (4.5C)."""
    setup_chart_style()
    out_dir = Path(out_dir)
    snaps = b3_trace["snapshots"]
    sample_ids = np.asarray(b3_trace["selected_sample_ids"], dtype=np.int64)
    sample_xy = Z_train[sample_ids]
    colors = component_palette(b3_model.n_components)
    markers = component_markers(b3_model.n_components)
    rank_by_comp = {int(c): r for r, c in enumerate(b3_order)}

    xlim, ylim = _trace_axis_bounds(Z_train, snaps, b3_model.covariance_type, n_std=n_std)
    by_it = {int(s["iteration"]): s for s in snaps}
    max_it = max(by_it)
    milestones = list(dict.fromkeys([0, *(v for v in (1, 2, 3, 5, 10) if v in by_it), max_it]))

    # --- Hình 4.5A: Panel Snapshots ---
    ncols = 3
    nrows = int(np.ceil(len(milestones) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4.8 * nrows), constrained_layout=True)
    axes_flat = np.asarray(axes, dtype=object).reshape(-1)

    for ax, it in zip(axes_flat, milestones):
        snap = by_it[it]
        covs = snapshot_covariances_array(snap, b3_model.covariance_type)
        for comp in range(b3_model.n_components):
            rk = rank_by_comp[comp]
            col = colors[rk]
            draw_cov_ellipse_parametric(ax, snap["means"][comp], covs[comp], col, n_std=n_std, lw=1.5, alpha_fill=0.08)
            ax.scatter(*snap["means"][comp], marker="X", s=75, color=col, edgecolor="white", linewidth=0.7, zorder=5, label=f"Tâm C{rk + 1}")

        gamma = np.asarray(snap["sample_gamma"], dtype=np.float64)
        labels = np.asarray(snap["sample_labels"], dtype=np.int64)
        for pos, (pt, comp) in enumerate(zip(sample_xy, labels)):
            rk = rank_by_comp[int(comp)]
            conf = float(gamma[pos].max())
            ax.scatter(
                pt[0], pt[1],
                color=[to_rgba(colors[rk], alpha=0.30 + 0.70 * conf)],
                marker=markers[rk], s=54, edgecolor=INK, linewidth=0.45, zorder=6,
            )
            ax.annotate(f"{conf:.2f}", pt, xytext=(3, 3), textcoords="offset points", fontsize=7, color=INK_2)

        lbl = "Init" if it == 0 else (f"Iteration {it} · Final" if it == max_it else f"Iteration {it}")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set(
            title=f"{lbl} · mean LL = {snap['mean_ll']:.6g}",
            xlabel=f"{FEATURES[0]} (Z-score)",
            ylabel=f"{FEATURES[1]} (Z-score)",
        )
        ax.text(0.01, 0.01, "Ellipse = 2σ · số cạnh điểm = max posterior γ", transform=ax.transAxes, fontsize=8, color=INK_2)
        ax.legend(fontsize=8, ncol=2)

    for ax in axes_flat[len(milestones):]:
        ax.set_visible(False)

    fig.suptitle("Hình 4.5A — Winning restart sklearn · Snapshots cùng trục và cùng 10 mẫu Train", fontweight="bold")
    fig.savefig(out_dir / "step4_em_snapshots.png", bbox_inches="tight")
    plt.show()
    plt.close(fig)

    # --- Hình 4.5B: Đường đi tâm theo iteration ---
    fig, ax = plt.subplots(figsize=(8, 6.8), constrained_layout=True)
    for rk, comp in enumerate(b3_order):
        pts = np.asarray([s["means"][comp] for s in snaps], dtype=np.float64)
        col, mk = colors[rk], markers[rk]
        ax.plot(pts[:, 0], pts[:, 1], color=col, lw=1.8, marker=mk, markersize=4.5, label=f"Cụm cuối C{rk + 1}")
        for start, end in zip(pts[:-1], pts[1:]):
            ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": col, "lw": 1.2})
        ax.annotate("Init", pts[0], xytext=(4, 4), textcoords="offset points", fontsize=8)
        ax.annotate(f"Final · {max_it}", pts[-1], xytext=(4, -10), textcoords="offset points", fontsize=8)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set(
        title="Hình 4.5B — Đường đi tâm theo iteration (Winning restart sklearn)",
        xlabel=f"{FEATURES[0]} (Z-score)",
        ylabel=f"{FEATURES[1]} (Z-score)",
    )
    ax.legend()
    fig.savefig(out_dir / "step4_em_mean_trajectory.png", bbox_inches="tight")
    plt.show()
    plt.close(fig)

    # --- Hình 4.5C: Đường cong Actual mean LL vs sklearn lower_bound ---
    iters = np.asarray([s["iteration"] for s in snaps], dtype=np.int64)
    mean_lls = np.asarray([s["mean_ll"] for s in snaps], dtype=np.float64)
    lb_iters = [int(s["iteration"]) for s in snaps if s["sklearn_lower_bound"] is not None]
    lb_vals = [float(s["sklearn_lower_bound"]) for s in snaps if s["sklearn_lower_bound"] is not None]

    fig, ax = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)
    ax.plot(iters, mean_lls, marker="o", color=SERIES, lw=2.0, label="Actual mean LL · model.score(Z_train)")
    if lb_vals:
        ax.plot(
            lb_iters, lb_vals, marker="x", linestyle="--", color=ACCENT, lw=1.8,
            label="sklearn lower_bound · E-step trước M-step kế",
        )
    if b3_trace["converged"]:
        ax.axvline(b3_trace["n_iter"], color=INK_2, linestyle=":", lw=1.5, label=f"Hội tụ sau {b3_trace['n_iter']} M-step")
    ax.set(
        title="Hình 4.5C — Log-likelihood theo iteration (Winning restart sklearn)",
        xlabel="Iteration (Init = 0; mỗi bước là một M-step)",
        ylabel="Log-likelihood trung bình",
    )
    ax.legend()
    fig.savefig(out_dir / "step4_em_ll_curve.png", bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_final_clusters(Z_train, b3_model, b3_order, b3_train_labels, save_path, n_std=2.0):
    """Hình 4.7 — Biểu đồ phân cụm cuối trên Train, covariance phù hợp với mô hình đã khóa."""
    setup_chart_style()
    colors = component_palette(b3_model.n_components)
    markers = component_markers(b3_model.n_components)
    rank_by_comp = {int(c): r for r, c in enumerate(b3_order)}
    full_covs = full_covariances_array(b3_model)

    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    for comp in range(b3_model.n_components):
        mask = b3_train_labels == comp
        rk = rank_by_comp[comp]
        col, mk = colors[rk], markers[rk]
        ax.scatter(
            Z_train[mask, 0], Z_train[mask, 1],
            s=8, alpha=0.38, color=col, marker=mk,
            label=f"Cụm {rk + 1} · n={int(mask.sum())}", rasterized=True,
        )

    for comp in range(b3_model.n_components):
        rk = rank_by_comp[comp]
        col = colors[rk]
        draw_cov_ellipse_parametric(ax, b3_model.means_[comp], full_covs[comp], col, n_std=n_std, lw=1.8, alpha_fill=0.10)
        ax.scatter(
            *b3_model.means_[comp], marker="X", s=105, color=col,
            edgecolor="white", linewidth=0.8, zorder=5, label=f"Tâm Cụm {rk + 1}",
        )

    ax.set(
        title=f"Hình 4.7 — Phân cụm cuối trên Train · K={b3_model.n_components}, covariance={b3_model.covariance_type}, N={len(Z_train):,}",
        xlabel=f"{FEATURES[0]} (đã chuẩn hóa Z-score)",
        ylabel=f"{FEATURES[1]} (đã chuẩn hóa Z-score)",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.text(
        0.01, 0.01,
        "Ellipse = 2σ; contour mô tả hiệp phương sai, không biểu thị 95% xác suất hay biên phân lớp",
        transform=ax.transAxes, fontsize=9, color=INK_2,
    )
    ax.legend(ncol=2, fontsize=8.5)
    fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)

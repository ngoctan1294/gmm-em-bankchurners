"""Các hàm vẽ biểu đồ cho Chương 2 (Step 2: BIC/ICL, ΔBIC, CV, Schematic, Elbow, Fitted GMM).

Tuân thủ 09_CHARTS_AND_NOTEBOOK.md: chỉ nhận bảng tiêu chí & model cache đã tính, KHÔNG fit model.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .chart_style import (
    ACCENT,
    CLUSTER_COLORS,
    CLUSTER_MARKERS,
    COV_COLORS,
    COV_MARKERS,
    COV_TYPES,
    FEATURE_LABELS,
    FEATURES,
    INK,
    INK_2,
    MUTED,
    SERIES,
    component_markers,
    component_palette,
    compute_shared_bounds,
    draw_cov_ellipse_parametric,
    get_cov_2x2,
    setup_chart_style,
)


def plot_bic_vs_icl(criteria, n_train, ks, save_path):
    """Hình 2.4A — BIC và ICL-MAP (2 panel thang riêng, điểm lỗi giữ khoảng trống)."""
    setup_chart_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), constrained_layout=True)

    for ax, col, label in zip(axes, ("bic", "icl_map"), ("BIC", "ICL-MAP")):
        for cov in COV_TYPES:
            grp = criteria[criteria["covariance_type"] == cov].sort_values("K")
            scores = grp[col].where(grp["valid"])
            ax.plot(grp["K"], scores, marker=COV_MARKERS[cov], color=COV_COLORS[cov], lw=2.0, label=cov)
        v_sub = criteria[criteria["valid"] & criteria[col].notna() & np.isfinite(criteria[col])]
        if not v_sub.empty:
            best = v_sub.loc[v_sub[col].idxmin()]
            ax.scatter(
                [best["K"]], [best[col]], marker="*", s=170, color=ACCENT, edgecolor=INK,
                linewidths=0.6, zorder=6, label=f"Min K={int(best['K'])}/{best['covariance_type']}",
            )
        ax.set(title=f"{label} theo K và covariance", xlabel="Số thành phần K", ylabel=label)
        ax.set_xticks(ks)
        ax.legend(title="Covariance", fontsize=9)

    fig.suptitle(f"Hình 2.4A — BIC và ICL-MAP trên Train · N={n_train:,} (mỗi tiêu chí thang riêng)", fontsize=13.5, fontweight="bold")
    fig.text(
        0.5, -0.02,
        "Dấu sao đánh dấu cực tiểu trong grid hiện tại; chỉ hỗ trợ quan sát, không coi là quyết định đã duyệt. Candidate lỗi để trống.",
        ha="center", fontsize=9, color=INK_2,
    )
    fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_delta_bic(criteria, n_train, ks, save_path):
    """Hình 2.4B — ΔBIC(K) = BIC(K−1) − BIC(K) tính riêng trong từng covariance."""
    setup_chart_style()
    fig, ax = plt.subplots(figsize=(9.8, 4.8), constrained_layout=True)

    for cov in COV_TYPES:
        grp = criteria[criteria["covariance_type"] == cov].sort_values("K").dropna(subset=["delta_bic_prev"])
        ax.plot(grp["K"], grp["delta_bic_prev"], marker=COV_MARKERS[cov], color=COV_COLORS[cov], lw=2.0, label=cov)

    ax.axhline(0, color=INK_2, linewidth=1.1, linestyle="--")
    ax.set(
        title=f"Hình 2.4B — ΔBIC theo K trong cùng covariance · Train, N={n_train:,}",
        xlabel="Số thành phần K (K=1 là NA nên không vẽ)",
        ylabel="ΔBIC(K) = BIC(K−1) − BIC(K) (dương = cải thiện)",
    )
    ax.set_xticks(ks)
    ax.legend(title="Covariance", fontsize=9)
    fig.text(
        0.5, -0.025,
        "ΔBIC chỉ so sánh giữa K−1 và K trong cùng cấu trúc covariance; đường 0 là mốc không cải thiện.",
        ha="center", fontsize=9, color=INK_2,
    )
    fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_selection_metrics(criteria, n_train, ks, save_path):
    """Hình 2.4C — AIC, 5-Fold CV Mean LL ± Sample SD (ddof=1) và Mean Uncertainty (K >= 2)."""
    setup_chart_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8), constrained_layout=True)

    for cov in COV_TYPES:
        grp = criteria[criteria["covariance_type"] == cov].sort_values("K")
        axes[0].plot(grp["K"], grp["aic"].where(grp["valid"]), marker=COV_MARKERS[cov], color=COV_COLORS[cov], lw=1.9, label=cov)
        cv_grp = grp[grp["cv_mean_ll"].notna() & grp["cv_sd"].notna()]
        if not cv_grp.empty:
            axes[1].errorbar(
                cv_grp["K"], cv_grp["cv_mean_ll"], yerr=cv_grp["cv_sd"],
                marker=COV_MARKERS[cov], color=COV_COLORS[cov], lw=2.0, capsize=3.5, label=f"{cov} (mean ± SD)",
            )
        axes[2].plot(
            grp["K"], grp["mean_uncertainty"].where(grp["valid"] & (grp["K"] >= 2)),
            marker=COV_MARKERS[cov], color=COV_COLORS[cov], lw=1.9, label=cov,
        )

    for ax, title, ylabel in zip(
        axes,
        ("AIC theo K", "5-Fold CV Mean LL ± Sample SD", "Mean Uncertainty (K ≥ 2)"),
        ("AIC (nhỏ hơn tốt hơn)", "Mean Val Log-Likelihood", "Mean(1 − max γ)"),
    ):
        ax.set(title=title, xlabel="Số thành phần K", ylabel=ylabel)
        ax.set_xticks(ks)
        ax.legend(title="Covariance", fontsize=8.5)

    fig.suptitle(f"Hình 2.4C — Tiêu chí bổ sung trên Train · N={n_train:,}", fontsize=13.5, fontweight="bold")
    fig.text(
        0.5, -0.025,
        "CV SD là độ lệch chuẩn mẫu giữa 5 folds (ddof=1), không phải SE (CV chạy trên full: 50 lượt fit). K=1 loại khỏi xếp hạng Mean Uncertainty.",
        ha="center", fontsize=9, color=INK_2,
    )
    fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_cov_types_schematic(save_path):
    """Hình 2.4D — Minh họa hình học 4 cấu trúc Covariance 2D (Schematic, không từ dữ liệu)."""
    setup_chart_style()
    fig, axes = plt.subplots(1, 4, figsize=(14.4, 4.1), constrained_layout=True)

    centers_demo = (np.array([-1.0, -0.5]), np.array([1.0, 0.5]))
    covs_demo = {
        "spherical": (np.eye(2) * 0.45, np.eye(2) * 0.45),
        "diag": (np.diag([0.65, 0.25]), np.diag([0.25, 0.65])),
        "tied": (np.array([[0.60, 0.28], [0.28, 0.50]]),) * 2,
        "full": (np.array([[0.65, 0.30], [0.30, 0.45]]), np.array([[0.40, -0.22], [-0.22, 0.70]])),
    }

    for ax, (cname, mats) in zip(axes, covs_demo.items()):
        for idx_c, (ctr, mat) in enumerate(zip(centers_demo, mats)):
            draw_cov_ellipse_parametric(ax, ctr, mat, CLUSTER_COLORS[idx_c], n_std=2.0, lw=1.7, alpha_fill=0.10)
            ax.scatter(*ctr, marker=CLUSTER_MARKERS[idx_c], s=42, color=CLUSTER_COLORS[idx_c], label=f"Cụm {idx_c + 1}", zorder=5)
        ax.set(title=cname, xlabel="Trục 1", xlim=(-3.2, 3.2), ylim=(-2.5, 2.5), aspect="equal")

    axes[0].set_ylabel("Trục 2")
    axes[-1].legend(loc="upper right", fontsize=9)
    fig.suptitle("Hình 2.4D — Minh họa hình học 4 cấu trúc Covariance 2D (Schematic · 2σ)", fontsize=13, fontweight="bold")
    fig.text(
        0.5, -0.03,
        "Hình schematic minh họa định nghĩa hình học covariance; KHÔNG lấy từ dữ liệu BankChurners hay model đã fit.",
        ha="center", fontsize=9, color=INK_2,
    )
    fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_elbow_bic_aic(full_df, elbows, global_mins, n_train, ks, save_path):
    """Hình 2.5 — Phân tích Elbow BIC & AIC (Visual + Delta % + Maximum Distance, full only)."""
    setup_chart_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2), constrained_layout=True)

    for i, metric in enumerate(["bic", "aic"]):
        y = full_df[metric].to_numpy(dtype=float)
        k_arr = full_df["K"].to_numpy(dtype=int)
        dist = full_df[f"{metric}_distance"].to_numpy(dtype=float)
        k_elbow = int(elbows[metric])
        k_gmin = int(global_mins[metric])
        y_elbow = float(y[int(np.where(k_arr == k_elbow)[0][0])])
        y_gmin = float(y[int(np.where(k_arr == k_gmin)[0][0])])

        ax_l = axes[i, 0]
        ax_l.plot(full_df["K"], y, "-o", color=SERIES, lw=2.1, label=f"{metric.upper()} (full)")
        ax_l.plot([full_df["K"].iloc[0], full_df["K"].iloc[-1]], [y[0], y[-1]], "--", color=MUTED, lw=1.3, label="Dây cung K=1 → K=10")
        ax_l.axvline(k_elbow, color=ACCENT, linestyle="--", lw=1.5, alpha=0.85)
        ax_l.scatter([k_elbow], [y_elbow], s=150, marker="*", color=ACCENT, edgecolor=INK, linewidths=0.6, zorder=6, label=f"Elbow MaxDist (K={k_elbow})")
        ax_l.scatter([k_gmin], [y_gmin], s=80, marker="s", color="#1baf7a", zorder=5, label=f"Global Min (K={k_gmin})")
        ax_l.set(title=f"{metric.upper()} & Điểm gãy Maximum Distance (full)", xlabel="Số thành phần K", ylabel=metric.upper())
        ax_l.set_xticks(ks)
        ax_l.legend(fontsize=8.5)

        ax_r = axes[i, 1]
        delta_vals = np.nan_to_num(full_df[f"{metric}_delta_pct"].to_numpy(), nan=0.0)
        bar_cols = [ACCENT if k == k_elbow else "#9ec3ed" for k in ks]
        ax_r.bar(full_df["K"], delta_vals, color=bar_cols, alpha=0.92, label=f"Δ{metric.upper()} (%)")
        for k_val, dv in zip(ks, delta_vals):
            if k_val >= 2:
                ax_r.text(k_val, dv + max(delta_vals) * 0.02, f"{dv:.1f}%", ha="center", va="bottom", fontsize=8.5, color=INK_2)
        ax_r.set(title=f"Δ{metric.upper()} (%) & Đường cong Maximum Distance (full)", xlabel="Số thành phần K", ylabel=f"Mức cải thiện Δ{metric.upper()} (%)")
        ax_r.set_xticks(ks)

        ax_r2 = ax_r.twinx()
        ax_r2.spines["top"].set_visible(False)
        ax_r2.spines["right"].set_color(MUTED)
        ax_r2.plot(full_df["K"], dist, "-D", color=INK, lw=1.7, markersize=4.5, label="Max Distance")
        ax_r2.set_ylabel("Maximum Distance (chuẩn hóa)", color=INK)
        ax_r2.grid(False)

        h1, l1 = ax_r.get_legend_handles_labels()
        h2, l2 = ax_r2.get_legend_handles_labels()
        ax_r.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5)

    fig.suptitle(f"Hình 2.5 — Phân tích Elbow BIC & AIC · chỉ full covariance · Train, N={n_train:,}", fontsize=13.5, fontweight="bold")
    fig.text(
        0.5, -0.015,
        "Tham chiếu điểm giảm lợi ích biên: Sinha et al. (2021), Fig. 4. Maximum Distance là heuristic định lượng bổ sung; hình chỉ hỗ trợ quan sát.",
        ha="center", fontsize=9, color=INK_2,
    )
    fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def _draw_fitted_panel(ax, k, cov, X_train, Z_train, models, criteria, scaler, original, highlight, lower, upper, show_xlabel, show_ylabel):
    gmm = models.get((k, cov))
    row_info = criteria[(criteria["K"] == k) & (criteria["covariance_type"] == cov)].iloc[0]
    if gmm is None or not bool(row_info["valid"]):
        ax.text(0.5, 0.5, "Candidate không hợp lệ", ha="center", va="center", transform=ax.transAxes, color=INK_2)
        ax.set(title=f"K={k} · {cov}", xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
        return

    s_scale = np.outer(scaler.scale_, scaler.scale_)
    data_xy = X_train if original else Z_train
    labels = gmm.predict(Z_train)
    order = np.argsort(gmm.means_[:, -1], kind="stable")
    colors_k = component_palette(len(order))
    markers_k = component_markers(len(order))

    for rank, comp in enumerate(order):
        mask = labels == comp
        color = colors_k[rank]
        ax.scatter(
            data_xy[mask, 0], data_xy[mask, 1],
            marker=markers_k[rank], color=color, s=5, alpha=0.24, linewidths=0, rasterized=True, zorder=1,
        )
        mu = gmm.means_[comp]
        cov_m = get_cov_2x2(gmm, cov, comp)
        if original:
            mu = scaler.inverse_transform(mu[None, :])[0]
            cov_m = cov_m * s_scale
        draw_cov_ellipse_parametric(ax, mu, cov_m, color=color, n_std=2.0, lw=1.25, alpha_fill=0.07)
        ax.scatter([mu[0]], [mu[1]], marker="X", s=44, color=color, edgecolor="white", linewidth=0.8, zorder=4)
        ax.annotate(
            f"C{rank + 1}", mu, xytext=(4, 4), textcoords="offset points",
            fontsize=8, fontweight="bold", color=INK,
            bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
            zorder=5,
        )

    ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
    if not original:
        ax.set_aspect("equal")
    ax.grid(True, alpha=0.45)

    tag = " · Đã chốt" if highlight else ""
    ax.set_title(
        f"K={k} · {cov}{tag}\nBIC: {row_info['bic']:,.0f} | ICL-MAP: {row_info['icl_map']:,.0f}",
        fontsize=9.5,
        color=ACCENT if highlight else INK,
        fontweight="bold" if highlight else "normal",
    )

    if highlight:
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(ACCENT)
            sp.set_linewidth(2.4)

    if show_xlabel:
        ax.set_xlabel(FEATURE_LABELS[FEATURES[0]] if original else f"{FEATURE_LABELS[FEATURES[0]]} (standard)", fontsize=9)
    if show_ylabel:
        ax.set_ylabel(FEATURE_LABELS[FEATURES[1]] if original else f"{FEATURE_LABELS[FEATURES[1]]} (standard)", fontsize=9)


def plot_fitted_k_grid(X_train, Z_train, models, criteria, scaler, selected_k, ks, out_dir):
    """Hình 2.7 — Fitted GMM K=1..10 (full) trên Standardized & Original Space (tái dùng cache)."""
    setup_chart_style()
    out_dir = Path(out_dir)
    n_train = len(Z_train)
    k_entries = [(models[(k, "full")], "full") for k in ks if (k, "full") in models]

    for original, space_label, fname_main, fname_compat in [
        (False, "Standardized Space (Z-score · aspect=equal)", "K_grid_standardized.png", "K_grid_False.png"),
        (True, "Original Space (Đơn vị gốc)", "K_grid_original.png", "K_grid_True.png"),
    ]:
        obs = X_train if original else Z_train
        lower, upper = compute_shared_bounds(obs, k_entries, scaler=scaler, original=original, n_std=2.0)

        fig, axes = plt.subplots(2, 5, figsize=(21.0, 9.0), sharex=True, sharey=True, constrained_layout=True)
        for idx, (k, ax) in enumerate(zip(ks, axes.flat)):
            _draw_fitted_panel(
                ax, k=k, cov="full", X_train=X_train, Z_train=Z_train,
                models=models, criteria=criteria, scaler=scaler,
                original=original, highlight=(k == selected_k),
                lower=lower, upper=upper,
                show_xlabel=(idx >= 5), show_ylabel=(idx % 5 == 0),
            )

        fig.suptitle(
            f"Hình 2.7 ({space_label}) — GMM fitted trên cùng Train (N={n_train:,}) · minh họa K=1..10, không phải tiêu chí chọn K",
            fontsize=13.5, fontweight="bold",
        )
        fig.text(
            0.5, -0.01,
            "Điểm: nhãn MAP · X: mean component · ellipse: contour 2σ mô tả covariance (không phải biên phân lớp). Màu/marker/C-label xếp theo mean feature cuối chỉ để hiển thị.",
            ha="center", fontsize=9, color=INK_2,
        )
        fig.savefig(out_dir / fname_main, bbox_inches="tight")
        fig.savefig(out_dir / fname_compat, bbox_inches="tight")
        plt.show()
        plt.close(fig)


def plot_fitted_covariance(X_train, Z_train, models, criteria, scaler, selected_k, selected_covariance, out_dir):
    """Hình 2.8 — So sánh 4 cấu trúc Covariance tại selected_k trên cả 2 không gian (tái dùng cache)."""
    setup_chart_style()
    out_dir = Path(out_dir)
    n_train = len(Z_train)
    cov_entries = [(models[(selected_k, cov)], cov) for cov in COV_TYPES if (selected_k, cov) in models]

    for original, space_label, fname_main, fname_compat in [
        (False, "Standardized Space (Z-score · aspect=equal)", "covariance_standardized.png", "covariance_False.png"),
        (True, "Original Space (Đơn vị gốc)", "covariance_original.png", "covariance_True.png"),
    ]:
        obs = X_train if original else Z_train
        lower, upper = compute_shared_bounds(obs, cov_entries, scaler=scaler, original=original, n_std=2.0)

        fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.4), sharex=True, sharey=True, constrained_layout=True)
        for idx, (cov, ax) in enumerate(zip(COV_TYPES, axes.flat)):
            _draw_fitted_panel(
                ax, k=selected_k, cov=cov, X_train=X_train, Z_train=Z_train,
                models=models, criteria=criteria, scaler=scaler,
                original=original, highlight=(cov == selected_covariance),
                lower=lower, upper=upper,
                show_xlabel=(idx >= 2), show_ylabel=(idx % 2 == 0),
            )

        fig.suptitle(
            f"Hình 2.8 ({space_label}) — Covariance fitted thực tế trên cùng Train (N={n_train:,}) · K={selected_k}",
            fontsize=13.5, fontweight="bold",
        )
        fig.text(
            0.5, -0.012,
            "Điểm: nhãn MAP riêng của từng model · X: mean component · ellipse: contour 2σ mô tả covariance (không phải biên phân lớp). Hình chỉ hỗ trợ quan sát.",
            ha="center", fontsize=9, color=INK_2,
        )
        fig.savefig(out_dir / fname_main, bbox_inches="tight")
        fig.savefig(out_dir / fname_compat, bbox_inches="tight")
        plt.show()
        plt.close(fig)

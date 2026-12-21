"""Các hàm vẽ biểu đồ cho các bước chọn covariance và chọn K.

Tuân thủ 09_CHARTS_AND_NOTEBOOK.md: chỉ nhận bảng tiêu chí & model cache đã tính, KHÔNG fit model.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .chart_style import (
    ACCENT,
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


def plot_covariance_selection(criteria, n_train, ks, save_path):
    """Hình 2.4A — BIC, AIC và ICL-MAP trên Train, xếp ngang theo tiêu chí."""
    setup_chart_style()
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8), constrained_layout=True)
    panels = [
        (axes[0], "bic", "BIC", "BIC (nhỏ hơn tốt hơn)"),
        (axes[1], "aic", "AIC", "AIC (nhỏ hơn tốt hơn)"),
        (axes[2], "icl_map", "ICL-MAP", "ICL-MAP (nhỏ hơn tốt hơn)"),
    ]

    for ax, col, label, ylabel in panels:
        for cov in COV_TYPES:
            grp = criteria[criteria["covariance_type"] == cov].sort_values("K")
            valid_col = grp[col].where(grp["valid"])
            ax.plot(grp["K"], valid_col, marker=COV_MARKERS[cov], color=COV_COLORS[cov], lw=1.8, label=cov)
        v_sub = criteria[criteria["valid"] & criteria[col].notna() & np.isfinite(criteria[col])]
        if not v_sub.empty:
            best = v_sub.loc[v_sub[col].idxmin()]
            ax.scatter(
                [best["K"]], [best[col]], marker="*", s=170, color=ACCENT, edgecolor=INK,
                linewidths=0.6, zorder=6,
                label=f"Min K={int(best['K'])}/{best['covariance_type']}",
            )
        ax.set(title=f"{label} theo K và covariance", xlabel="Số thành phần K", ylabel=ylabel)
        ax.set_xticks(ks)
        ax.legend(title="Covariance", fontsize=8.5)

    fig.suptitle(f"Hình 2.4A — BIC/AIC/ICL-MAP trên Train · N={n_train:,}", fontsize=13.5, fontweight="bold")
    fig.text(0.5, -0.015, "Ba tiêu chí được tính trên cùng tập Train; giá trị nhỏ hơn là tốt hơn.",
             ha="center", fontsize=9, color=INK_2)
    fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_cv_log_density(criteria, ks, save_path, cv_folds=5):
    """Hình 2.4B — CV log-density mean ± sample SD từ bảng CV theo K và covariance."""
    setup_chart_style()
    fig, ax = plt.subplots(figsize=(14.0, 5.4), constrained_layout=True)
    for cov in COV_TYPES:
        grp = criteria[criteria["covariance_type"] == cov].sort_values("K")
        cv_grp = grp[
            grp["valid"]
            & (grp["valid_folds"].fillna(0).astype(int) >= 2)
            & grp["cv_mean_ll"].notna()
            & np.isfinite(grp["cv_mean_ll"])
        ]
        if cv_grp.empty:
            continue
        fold_counts = cv_grp["valid_folds"].astype(int)
        fold_total = int(cv_folds)
        if fold_counts.nunique() == 1:
            fold_label = f"{int(fold_counts.iloc[0])}/{fold_total} folds"
        else:
            fold_label = f"{int(fold_counts.min())}–{int(fold_counts.max())}/{fold_total} folds"
        ax.errorbar(
            cv_grp["K"], cv_grp["cv_mean_ll"], yerr=cv_grp["cv_sd"],
            marker=COV_MARKERS[cov], color=COV_COLORS[cov], lw=1.9,
            capsize=3, label=f"{cov} ({fold_label})",
        )

    cv_valid = criteria[
        criteria["valid"]
        & (criteria["valid_folds"].fillna(0).astype(int) == int(cv_folds))
        & criteria["cv_mean_ll"].notna()
        & np.isfinite(criteria["cv_mean_ll"])
    ]
    if not cv_valid.empty:
        best_cv = cv_valid.loc[cv_valid["cv_mean_ll"].idxmax()]
        ax.scatter(
            [best_cv["K"]], [best_cv["cv_mean_ll"]], marker="*", s=190,
            color=ACCENT, edgecolor=INK, linewidths=0.6, zorder=6,
            label=f"Max K={int(best_cv['K'])}/{best_cv['covariance_type']}",
        )
    ax.set(
        title="CV log-density · mean validation ± sample SD",
        xlabel="Số thành phần K",
        ylabel="Mean validation log-density",
    )
    ax.set_xticks(ks)
    ax.legend(title="Covariance · số fold hợp lệ", fontsize=9, ncol=2, loc="upper left")
    fig.suptitle("Hình 2.4B — CV log-density trên validation folds", fontsize=13.5, fontweight="bold")
    fig.text(0.5, -0.025, "Error bar là sample SD (`ddof=1`); mean log-density cao hơn là tốt hơn.",
             ha="center", fontsize=9, color=INK_2)
    fig.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_elbow_bic_aic(step3_df, elbows, global_mins, selected_covariance, n_train, ks, save_path):
    """Hình 3.2 — Elbow BIC/AIC và cột ΔBIC/ΔAIC cho covariance đã khóa."""
    setup_chart_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6), constrained_layout=True)

    for i, metric in enumerate(["bic", "aic"]):
        y = step3_df[metric].to_numpy(dtype=float)
        k_arr = step3_df["K"].to_numpy(dtype=int)
        dist = step3_df[f"{metric}_distance"].to_numpy(dtype=float)
        k_elbow = int(elbows[metric])
        k_gmin = int(global_mins[metric])
        y_elbow = float(y[int(np.where(k_arr == k_elbow)[0][0])])
        y_gmin = float(y[int(np.where(k_arr == k_gmin)[0][0])])

        ax_l = axes[i, 0]
        ax_l.plot(step3_df["K"], y, "-o", color=SERIES, lw=2.1, label=f"{metric.upper()} ({selected_covariance})")
        ax_l.plot([step3_df["K"].iloc[0], step3_df["K"].iloc[-1]], [y[0], y[-1]], "--", color=MUTED, lw=1.3, label="Dây cung K=1 → K=10")
        ax_l.axvline(k_elbow, color=ACCENT, linestyle="--", lw=1.5, alpha=0.85)
        ax_l.scatter([k_elbow], [y_elbow], s=150, marker="*", color=ACCENT, edgecolor=INK, linewidths=0.6, zorder=6, label=f"Elbow MaxDist (K={k_elbow})")
        ax_l.scatter([k_gmin], [y_gmin], s=80, marker="s", color="#1baf7a", zorder=5, label=f"Global Min (K={k_gmin})")
        ax_l.set(title=f"{metric.upper()} & điểm gãy Maximum Distance ({selected_covariance})", xlabel="Số thành phần K", ylabel=metric.upper())
        ax_l.set_xticks(ks)
        ax_l.legend(fontsize=8.5)

        ax_r = axes[i, 1]
        delta_vals = step3_df[f"{metric}_delta"].to_numpy(dtype=float)
        shown_k = step3_df["K"].to_numpy(dtype=int)
        bar_cols = [ACCENT if k == k_elbow else "#9ec3ed" for k in shown_k]
        ax_r.bar(shown_k, delta_vals, color=bar_cols, alpha=0.92)
        ax_r.axhline(0, color=INK_2, linewidth=1.0, linestyle="--")
        ax_r.set(title=f"Δ{metric.upper()} theo K ({selected_covariance})", xlabel="Số thành phần K", ylabel=f"Δ{metric.upper()}(K) = {metric.upper()}(K−1) − {metric.upper()}(K)")
        ax_r.set_xticks(ks)

    fig.suptitle(f"Hình 3.2 — Elbow và mức cải thiện biên · {selected_covariance} covariance · Train, N={n_train:,}", fontsize=13.5, fontweight="bold")
    fig.text(
        0.5, -0.012,
        "ΔBIC(K) = BIC(K−1) − BIC(K); giá trị dương là mức giảm BIC khi tăng K từ K−1 lên K. Maximum Distance là heuristic bổ sung.",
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


def plot_fitted_k_grid(X_train, Z_train, models, criteria, scaler, selected_k, selected_covariance, ks, out_dir):
    """Hình 3.6 — Fitted GMM K=1..10 với covariance đã khóa (tái dùng cache)."""
    setup_chart_style()
    out_dir = Path(out_dir)
    n_train = len(Z_train)
    k_entries = [(models[(k, selected_covariance)], selected_covariance) for k in ks if (k, selected_covariance) in models]

    for original, space_label, fname_main, fname_compat in [
        (False, "Standardized Space (Z-score · aspect=equal)", "K_grid_standardized.png", "K_grid_False.png"),
        (True, "Original Space (Đơn vị gốc)", "K_grid_original.png", "K_grid_True.png"),
    ]:
        obs = X_train if original else Z_train
        lower, upper = compute_shared_bounds(obs, k_entries, scaler=scaler, original=original, n_std=2.0)

        fig, axes = plt.subplots(2, 5, figsize=(21.0, 9.0), sharex=True, sharey=True, constrained_layout=True)
        for idx, (k, ax) in enumerate(zip(ks, axes.flat)):
            _draw_fitted_panel(
                ax, k=k, cov=selected_covariance, X_train=X_train, Z_train=Z_train,
                models=models, criteria=criteria, scaler=scaler,
                original=original, highlight=(k == selected_k),
                lower=lower, upper=upper,
                show_xlabel=(idx >= 5), show_ylabel=(idx % 5 == 0),
            )

        fig.suptitle(
            f"Hình 3.6 ({space_label}) — GMM fitted với covariance={selected_covariance} · K=1..10 trên Train (N={n_train:,})",
            fontsize=13.5, fontweight="bold",
        )
        fig.text(
            0.5, -0.01,
            "Điểm: nhãn MAP · X: mean component · ellipse: contour 2σ mô tả covariance (không phải biên phân lớp). Màu/marker/C-label xếp theo mean feature cuối chỉ để hiển thị.",
            ha="center", fontsize=9, color=INK_2,
        )
        fig.savefig(out_dir / fname_main.replace("K_grid", "step3_K_grid"), bbox_inches="tight")
        fig.savefig(out_dir / fname_compat.replace("K_grid", "step3_K_grid"), bbox_inches="tight")
        plt.show()
        plt.close(fig)

"""Hình của bước 2 (slide 17, 24)."""
import matplotlib.pyplot as plt

import config
from src.shared import style
from src.shared.numbers import fmt_vn


def plot_bic_grid(grid):
    """BIC theo k cho 4 kiểu Σ, full nét đậm; mỗi kiểu một marker (slide 24).

    Args:
        grid (DataFrame): kết quả grid_bic.

    Returns:
        Path: file s24_bic_grid.png.
    """
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, cov in enumerate(config.COV_TYPES):
        g = grid[grid["cov"] == cov]
        ax.plot(g["k"], g["bic"], marker=style.CLUSTER_MARKERS[i], ms=6, color=style.CLUSTER_COLORS[i],
                lw=2.6 if cov == "full" else 1.4, label=cov)
    best = grid.loc[grid["bic"].idxmin()]
    ax.annotate(f"min BIC: {best['cov']}, k = {int(best['k'])}\n{fmt_vn(best['bic'], 0)}",
                (best["k"], best["bic"]), xytext=(-10, 70), textcoords="offset points", ha="center",
                fontsize=9, color=style.INK_2, arrowprops=dict(arrowstyle="-", color=style.MUTED))
    ax.set_xticks(list(config.K_RANGE))
    ax.set_xlim(0.7, max(config.K_RANGE) + 0.3)
    ax.set_xlabel("Số cụm k")
    ax.set_ylabel("BIC (thấp hơn tốt hơn)")
    ax.set_title("BIC theo k cho 4 kiểu ma trận hiệp phương sai (Train)", loc="left")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return style.save_fig(fig, 24, "bic_grid")


def plot_dbic(criteria, k_chosen):
    """Cột ΔBIC = BIC(k−1) − BIC(k), tô cam bước tới k_chosen; nhãn giá trị và % trên cột (slide 24).

    Args:
        criteria (DataFrame): kết quả criteria_table.
        k_chosen (int): k được chốt.

    Returns:
        Path: file s24_dbic.png.
    """
    t = criteria[criteria["k"] >= 2]
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = [style.ACCENT if k == k_chosen else style.SERIES for k in t["k"]]
    ax.bar(t["k"], t["dbic_prev"], color=colors, width=0.6)
    for k, v, pct in zip(t["k"], t["dbic_prev"], t["dbic_prev_pct"]):
        ax.annotate(f"{fmt_vn(v, 0)}\n({fmt_vn(pct, 1)}%)", (k, max(v, 0)), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, color=style.INK_2)
    ax.set_xticks(list(t["k"]))
    ax.set_xticklabels([f"{k - 1}→{k}" for k in t["k"]])
    ax.set_ylim(min(0, t["dbic_prev"].min() * 1.2), t["dbic_prev"].max() * 1.22)
    ax.set_xlabel("Bước tăng k")
    ax.set_ylabel("ΔBIC (dương = cải thiện)")
    ax.set_title(f"Mức giảm BIC khi thêm một cụm (Σ = full); tô cam bước {k_chosen - 1}→{k_chosen}", loc="left")
    fig.tight_layout()
    return style.save_fig(fig, 24, "dbic")


def plot_bic_vs_icl(criteria):
    """BIC và ICL theo k, hai ô riêng (không dùng 2 trục y); đánh dấu cực tiểu mỗi tiêu chí (slide 17, 24).

    Args:
        criteria (DataFrame): kết quả criteria_table.

    Returns:
        Path: file s24_bic_vs_icl.png.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    titles = {"bic": "BIC: khớp mật độ", "icl": "ICL: khớp mật độ + phạt cụm chồng lấn"}
    for ax, col in zip(axes, ("bic", "icl")):
        ax.plot(criteria["k"], criteria[col], marker="o", ms=6, color=style.SERIES, lw=2)
        best = criteria.loc[criteria[col].idxmin()]
        ax.plot([best["k"]], [best[col]], marker="o", ms=11, color=style.ACCENT,
                markeredgecolor="white", markeredgewidth=2, zorder=3)
        ax.annotate(f"min tại k = {int(best['k'])}", (best["k"], best[col]), xytext=(0, 40),
                    textcoords="offset points", ha="center", fontsize=10, color=style.INK_2,
                    arrowprops=dict(arrowstyle="-", color=style.MUTED))
        ax.set_xticks(list(config.K_RANGE))
        ax.set_xlabel("Số cụm k")
        ax.set_ylabel(f"{col.upper()} (thấp hơn tốt hơn)")
        ax.set_title(titles[col], loc="left")
    fig.tight_layout()
    return style.save_fig(fig, 24, "bic_vs_icl")

"""Hình của bước 3 (slide 25)."""
import matplotlib.pyplot as plt
import numpy as np

from src.shared import style
from src.shared.numbers import fmt_vn


def plot_clusters(model, scaler, X_train, labels, names=None):
    """Scatter các cụm ở đơn vị gốc, elip 2σ (Σ gốc = D Σ D, D = diag(σ)), tâm và nhãn cụm (slide 25).

    Args:
        model (GaussianMixture): mô hình chốt đã sắp.
        scaler (StandardScaler): scaler của Train.
        X_train (ndarray n×2): Train, đơn vị gốc.
        labels (ndarray n): nhãn cụm 0…K−1.
        names (list[str] | None): tên cụm; None → "Cụm 1…K".

    Returns:
        Path: file s25_clusters.png.
    """
    D = np.diag(scaler.scale_)
    means = scaler.inverse_transform(model.means_)
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for j in range(model.n_components):
        m = labels == j
        ax.scatter(X_train[m, 0], X_train[m, 1], s=5, alpha=0.25, color=style.CLUSTER_COLORS[j],
                   marker=style.CLUSTER_MARKERS[j], linewidths=0, label=f"Cụm {j + 1} (n = {fmt_vn(m.sum(), 0)})")
    for j in range(model.n_components):
        style.draw_ellipse(ax, means[j], D @ model.covariances_[j] @ D, style.CLUSTER_COLORS[j], alpha_fill=0.0)
        ax.plot(*means[j], marker=style.CLUSTER_MARKERS[j], ms=10, color=style.CLUSTER_COLORS[j],
                markeredgecolor="white", markeredgewidth=2)
        text = names[j] if names else f"Cụm {j + 1}"
        ax.annotate(f"{text}\nπ = {fmt_vn(model.weights_[j], 3)}", means[j], xytext=(12, 6),
                    textcoords="offset points", fontsize=10, color=style.INK, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85))
    ax.set_xlabel(style.FEATURE_LABELS["Total_Trans_Ct"])
    ax.set_ylabel(style.FEATURE_LABELS["Total_Trans_Amt"])
    ax.set_title("GMM k = 4 (Σ full) trên Train: cụm, elip 2σ và tâm", loc="left")
    ax.legend(loc="upper left", markerscale=3)
    fig.tight_layout()
    return style.save_fig(fig, 25, "clusters")

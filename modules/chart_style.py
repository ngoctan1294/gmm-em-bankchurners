"""Theme chuẩn và các helper hình học dùng chung cho toàn bộ biểu đồ Step 1–4.

Đồng bộ trực tiếp với `src/shared/style.py` và `docs/design/09_CHARTS_AND_NOTEBOOK.md`.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh

# Bảng màu & marker chuẩn cho cụm (dùng kết hợp màu + marker + nhãn C1..CK)
CLUSTER_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"]
CLUSTER_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]

COV_TYPES = ("full", "tied", "diag", "spherical")
COV_COLORS = {
    "full": "#2a78d6",
    "tied": "#eb6834",
    "diag": "#1baf7a",
    "spherical": "#e87ba4",
}
COV_MARKERS = {"full": "o", "tied": "s", "diag": "^", "spherical": "D"}

INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SERIES = "#2a78d6"
ACCENT = "#eb6834"

FEATURES = ["Total_Trans_Ct", "Total_Trans_Amt"]
FEATURE_LABELS = {
    "Total_Trans_Ct": "Số lượt giao dịch",
    "Total_Trans_Amt": "Tổng giá trị giao dịch ($)",
}


def setup_chart_style():
    """Áp dụng rcParams thống nhất cho toàn bộ biểu đồ."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelcolor": INK_2,
        "axes.edgecolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "text.color": INK,
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "legend.frameon": False,
    })


def component_palette(k):
    """Trả danh sách màu cho K thành phần (4 cụm dùng màu chuẩn, K > 4 mở rộng tab10)."""
    if k <= len(CLUSTER_COLORS):
        return list(CLUSTER_COLORS[:k])
    cmap = plt.get_cmap("tab10", k)
    return [cmap(i) for i in range(k)]


def component_markers(k):
    """Trả danh sách marker phân biệt hình dạng cho K thành phần."""
    return [CLUSTER_MARKERS[i % len(CLUSTER_MARKERS)] for i in range(k)]


def get_cov_2x2(gmm_obj, cov_name, comp_idx):
    """Trích ma trận hiệp phương sai 2x2 của một component từ estimator đã fit."""
    if cov_name == "full":
        return np.asarray(gmm_obj.covariances_[comp_idx], dtype=np.float64)
    if cov_name == "tied":
        return np.asarray(gmm_obj.covariances_, dtype=np.float64)
    if cov_name == "diag":
        return np.diag(np.asarray(gmm_obj.covariances_[comp_idx], dtype=np.float64))
    if cov_name == "spherical":
        return np.eye(2, dtype=np.float64) * float(gmm_obj.covariances_[comp_idx])
    raise ValueError(f"Covariance không hỗ trợ: {cov_name}")


def full_covariances_array(estimator):
    """Chuẩn hóa covariances_ của estimator sang shape (K, D, D) mà không mutate estimator."""
    k, d = estimator.means_.shape
    cov = np.asarray(estimator.covariances_, dtype=np.float64)
    if estimator.covariance_type == "full" and cov.shape == (k, d, d):
        return cov
    if estimator.covariance_type == "tied" and cov.shape == (d, d):
        return np.broadcast_to(cov, (k, d, d))
    if estimator.covariance_type == "diag" and cov.shape == (k, d):
        full = np.zeros((k, d, d), dtype=np.float64)
        idx = np.arange(d)
        full[:, idx, idx] = cov
        return full
    if estimator.covariance_type == "spherical" and cov.shape == (k,):
        return cov[:, None, None] * np.eye(d, dtype=np.float64)[None, :, :]
    raise FloatingPointError("covariances_ không đúng shape với covariance_type")


def snapshot_covariances_array(snapshot, covariance_type):
    """Chuẩn hóa covariance trong snapshot trace sang shape (K, D, D)."""
    cov = np.asarray(snapshot["covariances"], dtype=np.float64)
    k, d = np.asarray(snapshot["means"], dtype=np.float64).shape
    if covariance_type == "full" and cov.shape == (k, d, d):
        return cov
    if covariance_type == "tied" and cov.shape == (d, d):
        return np.broadcast_to(cov, (k, d, d))
    if covariance_type == "diag" and cov.shape == (k, d):
        full = np.zeros((k, d, d), dtype=np.float64)
        idx = np.arange(d)
        full[:, idx, idx] = cov
        return full
    if covariance_type == "spherical" and cov.shape == (k,):
        return cov[:, None, None] * np.eye(d, dtype=np.float64)[None, :, :]
    raise RuntimeError("Covariance snapshot không đúng shape với covariance_type")


def draw_cov_ellipse_parametric(ax, mean_vec, cov_mat, color, n_std=2.0, lw=1.35, alpha_fill=0.07, n_pts=160):
    """Vẽ contour n_std độ lệch chuẩn của Gaussian 2D bằng phương trình tham số."""
    cov_sym = 0.5 * (cov_mat + cov_mat.T)
    eigvals, eigvecs = eigh(cov_sym)
    assert np.min(eigvals) > 0, "Ma trận hiệp phương sai không xác định dương!"
    theta = np.linspace(0.0, 2.0 * np.pi, n_pts)
    circle = np.vstack([np.cos(theta), np.sin(theta)])
    pts = np.asarray(mean_vec, dtype=np.float64)[:, None] + n_std * (eigvecs @ np.diag(np.sqrt(eigvals)) @ circle)
    ax.fill(pts[0], pts[1], facecolor=color, alpha=alpha_fill, edgecolor="none", zorder=2)
    ax.plot(pts[0], pts[1], color=color, lw=lw, alpha=0.95, zorder=3)


def compute_shared_bounds(observations, model_entries, scaler=None, original=False, n_std=2.0):
    """Tính giới hạn trục chung bao phủ cả điểm Train và mọi ellipse n_std."""
    lower = np.min(observations, axis=0).astype(np.float64)
    upper = np.max(observations, axis=0).astype(np.float64)
    s_scale = np.outer(scaler.scale_, scaler.scale_) if (original and scaler is not None) else None
    for gmm_obj, cov_name in model_entries:
        for comp in range(gmm_obj.n_components):
            mu = np.asarray(gmm_obj.means_[comp], dtype=np.float64)
            cov_m = get_cov_2x2(gmm_obj, cov_name, comp)
            if original and scaler is not None:
                mu = scaler.inverse_transform(mu[None, :])[0]
                cov_m = cov_m * s_scale
            radius = n_std * np.sqrt(np.diag(cov_m))
            lower = np.minimum(lower, mu - radius)
            upper = np.maximum(upper, mu + radius)
    span = upper - lower
    pad = np.where(span > 0, span * 0.04, 0.5)
    return lower - pad, upper + pad

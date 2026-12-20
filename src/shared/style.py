"""Theme chung cho mọi hình: màu và marker của cụm/covariance, font, elip tham số và lưu hình."""
import matplotlib

matplotlib.use("Agg")            # vẽ không cần cửa sổ (chạy script, notebook, server)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

import config

# Màu 4 cụm theo thứ tự (cụm 1 → 4, sắp theo trung bình Amt tăng dần).
# Bốn màu này KHÔNG đạt mức phân biệt cho người mù màu khi đứng cạnh nhau trên scatter
# (cặp yếu nhất ΔE 6,1 < 8), nên mọi hình phải có thêm marker khác nhau và nhãn tên cụm
# trực tiếp; không dùng màu làm kênh duy nhất.
CLUSTER_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"]
CLUSTER_MARKERS = ["o", "s", "^", "D"]
EXTENDED_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*", "<", ">")

# Màu & marker nhất quán cho 4 cấu trúc covariance ở B2
COV_COLORS = {
    "full": "#2a78d6",
    "tied": "#eb6834",
    "diag": "#1baf7a",
    "spherical": "#e87ba4",
}
COV_MARKERS = {
    "full": "o",
    "tied": "s",
    "diag": "^",
    "spherical": "D",
}

# Mực chữ, trục, lưới (nền sáng)
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SERIES = "#2a78d6"               # màu cho hình chỉ có một chuỗi dữ liệu
ACCENT = "#eb6834"               # màu nhấn (đánh dấu đỉnh, ngưỡng)

FEATURE_LABELS = {
    "Total_Trans_Ct": "Số lượt giao dịch",
    "Total_Trans_Amt": "Tổng giá trị giao dịch ($)",
}


def setup():
    """Font, kích thước, nền, lưới mờ; gọi một lần trước khi vẽ."""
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
    """Trả bảng màu cho k thành phần; K <= 4 dùng đúng CLUSTER_COLORS của theme."""
    k = int(k)
    if k <= len(CLUSTER_COLORS):
        return list(CLUSTER_COLORS[:k])
    cmap = plt.get_cmap("tab10", k)
    return [cmap(index) for index in range(k)]


def component_markers(k):
    """Trả danh sách marker phân biệt cho k thành phần (kênh mã hóa thứ hai ngoài màu)."""
    k = int(k)
    return [EXTENDED_MARKERS[index % len(EXTENDED_MARKERS)] for index in range(k)]


def save_fig(fig, slide, name):
    """Lưu hình vào output directory của mode active với tên sNN_name.png.

    slide là số slide (ví dụ 21 → s21) hoặc nhãn backup (ví dụ ``B4`` → sB4).
    Mode mặc định là official; run_all kích hoạt mode trước khi pipeline vẽ.
    """
    figure_dir = config.output_paths().figures
    figure_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{slide:02d}" if isinstance(slide, int) else str(slide)
    path = figure_dir / f"s{tag}_{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def draw_ellipse(ax, mean, cov, color, n_std=2.0, lw=1.8, alpha_fill=0.10):
    """Vẽ elip n_std độ lệch chuẩn của một Gaussian 2D (trục theo vector riêng của cov)."""
    mean = np.asarray(mean, dtype=np.float64)
    cov_sym = 0.5 * (np.asarray(cov, dtype=np.float64) + np.asarray(cov, dtype=np.float64).T)
    vals, vecs = np.linalg.eigh(cov_sym)
    vals = np.maximum(vals, 0.0)
    angle = np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1]))
    width, height = 2 * n_std * np.sqrt(vals[::-1])
    for fill, a in ((True, alpha_fill), (False, 1.0)):
        ax.add_patch(Ellipse(mean, width, height, angle=angle, facecolor=color if fill else "none",
                             edgecolor=color, lw=0 if fill else lw, alpha=a))


def draw_ellipse_parametric(ax, mean, cov, color, n_std=2.0, lw=1.35, alpha_fill=0.07, n_pts=160):
    """Vẽ contour n_std độ lệch chuẩn bằng phương trình tham số (chính xác mọi tỉ lệ trục).

    Khi vẽ ở Original Space (nơi trục X và trục Y chênh lệch hàng trăm lần), phương trình
    tham số ``mu + n_std * V @ diag(sqrt(lambda)) @ [cos(theta), sin(theta)]`` đảm bảo đường
    biên elip chính xác tuyệt đối theo hệ tọa độ dữ liệu mà không bị lệch góc hiển thị.
    """
    mean_vec = np.asarray(mean, dtype=np.float64).reshape(2)
    cov_mat = np.asarray(cov, dtype=np.float64)
    if cov_mat.shape != (2, 2) or not np.isfinite(cov_mat).all() or not np.isfinite(mean_vec).all():
        raise ValueError("mean phải shape (2,) và cov phải là ma trận 2×2 hữu hạn")
    cov_sym = 0.5 * (cov_mat + cov_mat.T)
    eigvals, eigvecs = np.linalg.eigh(cov_sym)
    if float(np.min(eigvals)) <= 0.0:
        raise ValueError("Ma trận hiệp phương sai phải xác định dương để vẽ ellipse")
    theta = np.linspace(0.0, 2.0 * np.pi, int(n_pts))
    circle = np.vstack([np.cos(theta), np.sin(theta)])
    points = mean_vec[:, None] + float(n_std) * (eigvecs @ np.diag(np.sqrt(eigvals)) @ circle)
    ax.fill(points[0], points[1], facecolor=color, alpha=alpha_fill, edgecolor="none", zorder=2)
    ax.plot(points[0], points[1], color=color, lw=lw, alpha=0.95, zorder=3)
    return points

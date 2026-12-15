"""Theme chung cho mọi hình: màu và marker của 4 cụm, font, lưu hình theo số slide."""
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

# Mực chữ, trục, lưới (nền sáng)
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SERIES = "#2a78d6"               # màu cho hình chỉ có một chuỗi dữ liệu
ACCENT = "#eb6834"               # màu nhấn (đánh dấu đỉnh, ngưỡng)

FEATURE_LABELS = {"Total_Trans_Ct": "Số lượt giao dịch", "Total_Trans_Amt": "Tổng giá trị giao dịch ($)"}


def setup():
    """Đặt rcParams chung (font, cỡ chữ, nền, lưới mờ); gọi một lần trước khi vẽ.

    Returns:
        None.
    """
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


def save_fig(fig, slide, name):
    """Lưu hình vào config.FIG_DIR với tên sNN_name.png rồi đóng hình.

    Args:
        fig (Figure): hình matplotlib.
        slide (int | str): số slide (21 → "s21") hoặc mã backup ("B4" → "sB4").
        name (str): tên ngắn của hình.

    Returns:
        Path: đường dẫn file đã lưu.
    """
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{slide:02d}" if isinstance(slide, int) else str(slide)
    path = config.FIG_DIR / f"s{tag}_{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def draw_ellipse(ax, mean, cov, color, n_std=2.0, lw=1.8, alpha_fill=0.10):
    """Vẽ elip n_std độ lệch chuẩn của một Gaussian 2D (trục theo vector riêng của cov).

    Args:
        ax (Axes): trục để vẽ.
        mean (array 2): tâm.
        cov (array 2×2): ma trận hiệp phương sai (cùng đơn vị với trục).
        color (str): màu viền và nền.
        n_std (float): bán kính theo số độ lệch chuẩn.
        lw (float): độ dày viền.
        alpha_fill (float): độ trong của nền (0 = không tô).

    Returns:
        None.
    """
    vals, vecs = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1]))
    width, height = 2 * n_std * np.sqrt(vals[::-1])
    for fill, a in ((True, alpha_fill), (False, 1.0)):
        ax.add_patch(Ellipse(mean, width, height, angle=angle, facecolor=color if fill else "none",
                             edgecolor=color, lw=0 if fill else lw, alpha=a))

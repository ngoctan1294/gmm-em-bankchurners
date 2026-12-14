"""Theme chung cho mọi hình: màu và marker của 4 cụm, font, lưu hình theo số slide."""
import config

# Màu 4 cụm theo thứ tự (cụm 1 → 4, sắp theo trung bình Amt tăng dần).
# Bốn màu này KHÔNG đạt mức phân biệt cho người mù màu khi đứng cạnh nhau trên scatter
# (cặp yếu nhất ΔE 6,1 < 8), nên mọi hình phải có thêm marker khác nhau và nhãn tên cụm
# trực tiếp; không dùng màu làm kênh duy nhất.
CLUSTER_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"]
CLUSTER_MARKERS = ["o", "s", "^", "D"]


def setup():
    """Font, kích thước, nền, lưới mờ; gọi một lần trước khi vẽ."""
    raise NotImplementedError


def save_fig(fig, slide, name):
    """Lưu vào config.FIG_DIR với tên sNN_name.png (NN là số slide)."""
    raise NotImplementedError

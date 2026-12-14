"""B2 · Chọn mô hình: lưới Σ × k (2A) và bảng tiêu chí → k (2B). Chỉ dùng Train. Slide 17, 18, 24, B4.

Nhận từ ctx: X_train, Z_train, n_init
Thêm vào ctx: grid, criteria, k_choice
"""
import config
from . import grid
from . import criteria
from . import pick_k
from . import figures


def run(ctx, store):
    """Chạy bước này. ctx: dict kết quả các bước trước; store: NumberStore ghi số cho slide.
    Trả về ctx đã thêm kết quả của bước này."""
    raise NotImplementedError

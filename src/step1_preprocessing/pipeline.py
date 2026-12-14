"""B1 · Tiền xử lý: đọc dữ liệu, chia Train/Test, Z-score, EDA. Slide 3, 20–22.

Nhận từ ctx: n_init
Thêm vào ctx: df, idx_train, idx_test, X_train, X_test, Z_train, Z_test, scaler, churn, credit_limit
"""
import config
from . import load
from . import split
from . import scale
from . import eda
from . import figures


def run(ctx, store):
    """Chạy bước này. ctx: dict kết quả các bước trước; store: NumberStore ghi số cho slide.
    Trả về ctx đã thêm kết quả của bước này."""
    raise NotImplementedError

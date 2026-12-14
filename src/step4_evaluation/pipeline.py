"""B4 · Kiểm chứng nội trên Test (mở Test đúng một lần; không dùng nhãn churn). Slide 27, 28.

Nhận từ ctx: model, Z_train, Z_test, n_init
Thêm vào ctx: holdout, stability, kmeans
"""
import config
from . import holdout
from . import stability
from . import kmeans_baseline
from . import figures


def run(ctx, store):
    """Chạy bước này. ctx: dict kết quả các bước trước; store: NumberStore ghi số cho slide.
    Trả về ctx đã thêm kết quả của bước này."""
    raise NotImplementedError

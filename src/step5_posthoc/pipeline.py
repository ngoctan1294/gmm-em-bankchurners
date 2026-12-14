"""B5 · Hậu kiểm & diễn giải: bắt đầu dùng nhãn churn và hạn mức. Slide 26, 29, B7.

Nhận từ ctx: model, order, X_test, churn, credit_limit
Thêm vào ctx: profile, cluster_names
"""
import config
from . import profile
from . import stats_tests
from . import naming
from . import figures


def run(ctx, store):
    """Chạy bước này. ctx: dict kết quả các bước trước; store: NumberStore ghi số cho slide.
    Trả về ctx đã thêm kết quả của bước này."""
    raise NotImplementedError

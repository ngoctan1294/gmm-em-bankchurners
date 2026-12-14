"""Phụ lục: Yeo–Johnson / log-Amt, bộ 5 biến, quét k 9–15. Backup B5, B9.

Nhận từ ctx: df, idx_train, n_init
Thêm vào ctx: yeo_johnson, five_vars, wide_k
"""
import config
from . import yeo_johnson
from . import five_vars
from . import wide_k
from . import figures


def run(ctx, store):
    """Chạy bước này. ctx: dict kết quả các bước trước; store: NumberStore ghi số cho slide.
    Trả về ctx đã thêm kết quả của bước này."""
    raise NotImplementedError

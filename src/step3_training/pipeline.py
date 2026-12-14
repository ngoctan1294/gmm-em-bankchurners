"""B3 · Refit mô hình chốt (k=4, full) trên toàn bộ Train, chẩn đoán EM, minh họa EM. Slide 12–15, 25, B6, B8.

Nhận từ ctx: Z_train, n_init
Thêm vào ctx: model, order, diagnostics
"""
import config
from . import fit
from . import diagnostics
from . import ninit_check
from . import em_trace
from . import figures


def run(ctx, store):
    """Chạy bước này. ctx: dict kết quả các bước trước; store: NumberStore ghi số cho slide.
    Trả về ctx đã thêm kết quả của bước này."""
    raise NotImplementedError

"""Tái hiện bảng tính tay EM trong Excel (k=2, π=(0,5;0,5), μ=(±1,±1), Σ=I)."""
from src.shared import em_scratch


def trace(Z, n_iter):
    """Chạy từng vòng từ khởi tạo cố định; lưu tham số, γ vài khách hàng mẫu, LL mỗi vòng."""
    raise NotImplementedError


def export_tables(trace_result):
    """Xuất bảng E-step/M-step vòng 1 và LL theo vòng để so với Excel (slide 12–13, B6)."""
    raise NotImplementedError

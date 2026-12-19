"""Tạo positional index cho Train/Test với cấu hình tái lập của B1."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config


def split(X, y, stratify: bool) -> tuple[np.ndarray, np.ndarray]:
    """Chia vị trí dòng thành Train và Test; nhãn chỉ tùy chọn cho stratify.

    Parameters
    ----------
    X : array-like, shape (N, D)
        Dữ liệu feature theo thứ tự dòng gốc. B1 hiện dùng ``D=2``.
    y : array-like, shape (N,)
        Vector nhãn căn chỉnh positional với từng dòng của ``X``. Chỉ được đưa
        cho splitter khi ``stratify=True``; hàm không dùng nhãn để fit/chọn model.
    stratify : bool
        ``True`` để giữ tỷ lệ lớp của ``y`` trong hai phần; ``False`` để chia
        ngẫu nhiên không phân tầng. Tham số bắt buộc để không ngầm dùng giá trị
        ``config.STRATIFY`` chưa được chốt.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        ``(idx_train, idx_test)`` là hai mảng số nguyên 1D gồm positional
        indices của đầu vào, lần lượt có kích thước theo ``config.TEST_SIZE``.
        Hai tập không giao nhau và hợp lại thành toàn bộ ``0..N-1``.

    Raises
    ------
    TypeError
        Nếu ``stratify`` không phải bool.
    ValueError
        Nếu X/y rỗng, sai shape, không hữu hạn, lệch số dòng hoặc không thể
        chia theo kích thước/lớp yêu cầu.

    Notes
    -----
    Dùng ``config.SEED`` để tái lập. Khi stratify bật, ``y`` chỉ quyết định
    thành phần phân tầng; các positional indices vẫn tham chiếu đến thứ tự
    gốc mà ``load()`` giữ nguyên.
    """
    if not isinstance(stratify, (bool, np.bool_)):
        raise TypeError(f"stratify phải là bool; nhận {type(stratify).__name__}")

    # STEP 1: Chuẩn hóa X và xác nhận ma trận có ít nhất một hàng/cột hữu hạn.
    try:
        X_array = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("X phải chuyển được thành ma trận số thực") from exc
    if X_array.ndim != 2 or 0 in X_array.shape:
        raise ValueError(f"X phải có shape (N, D), với N, D > 0; nhận {X_array.shape}")
    if not np.isfinite(X_array).all():
        raise ValueError("X phải chỉ chứa giá trị hữu hạn")

    # STEP 2: Kiểm tra y một chiều và đồng hàng để không làm sai liên kết nhãn/dòng.
    y_array = np.asarray(y)
    if y_array.ndim != 1 or y_array.size != X_array.shape[0]:
        raise ValueError(
            f"y phải có shape ({X_array.shape[0]},) và căn chỉnh theo dòng của X; "
            f"nhận {y_array.shape}"
        )
    if y_array.size == 0:
        raise ValueError("X và y không được rỗng")
    if pd.isna(y_array).any():
        raise ValueError("y không được chứa giá trị thiếu")

    # STEP 3: Chỉ truyền y vào thuật toán chia khi được yêu cầu; X/y không bị sắp lại.
    positions = np.arange(X_array.shape[0], dtype=np.int64)
    stratify_labels = y_array if bool(stratify) else None
    try:
        idx_train, idx_test = train_test_split(
            positions,
            test_size=config.TEST_SIZE,
            random_state=config.SEED,
            stratify=stratify_labels,
        )
    except ValueError as exc:
        method = "phân tầng" if stratify else "ngẫu nhiên"
        raise ValueError(f"Không thể chia Train/Test ({method}): {exc}") from exc

    # STEP 4: Xác nhận contract partition ngay tại biên hàm để lỗi không truyền tiếp.
    if np.intersect1d(idx_train, idx_test).size:
        raise RuntimeError("Lỗi nội bộ: idx_train và idx_test giao nhau")
    if idx_train.size + idx_test.size != positions.size:
        raise RuntimeError("Lỗi nội bộ: Train/Test không bao phủ toàn bộ vị trí dòng")

    return idx_train.astype(np.int64, copy=False), idx_test.astype(np.int64, copy=False)

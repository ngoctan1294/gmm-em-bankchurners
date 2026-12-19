"""Đọc dữ liệu BankChurners và tạo các biến đầu vào B1 theo thứ tự dòng gốc."""

import numpy as np
import pandas as pd

import config


def load() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Đọc, kiểm tra dữ liệu và tách feature cùng hai biến hậu kiểm.

    Returns
    -------
    tuple[pandas.DataFrame, numpy.ndarray, numpy.ndarray, numpy.ndarray]
        ``(df, X, churn, credit_limit)``. ``df`` giữ nguyên các cột, index và
        thứ tự dòng khi đọc CSV; ``X`` có shape ``(N, 2)`` theo đúng thứ tự
        ``config.FEATURES``; ``churn`` và ``credit_limit`` có shape ``(N,)``.
        Ba mảng NumPy được căn chỉnh theo vị trí dòng trong ``df``. ``churn``
        là boolean và ``credit_limit`` là số thực hữu hạn.

    Raises
    ------
    FileNotFoundError
        Nếu ``config.DATA_CSV`` không tồn tại.
    ValueError
        Nếu schema thiếu cột cần thiết, có giá trị thiếu/không hữu hạn, giá trị
        số không hợp lệ, dòng trùng hoàn toàn hoặc ``CLIENTNUM`` bị trùng.

    Notes
    -----
    Hàm không loại bỏ, điền khuyết hoặc sắp xếp dòng. ``Attrition_Flag`` chỉ
    được chuyển thành chỉ báo churn; ``Credit_Limit`` được giữ riêng và không
    được ghép vào ma trận feature.
    """
    required_columns = [
        "CLIENTNUM",
        config.TARGET_COL,
        *config.FEATURES,
        *config.POSTHOC_COLS,
    ]

    # STEP 1: Đọc nguyên trạng CSV; không lọc hay thay đổi thứ tự khách hàng.
    try:
        df = pd.read_csv(config.DATA_CSV)
    except FileNotFoundError:
        raise FileNotFoundError(f"Không tìm thấy dataset: {config.DATA_CSV}") from None

    # STEP 2: Kiểm tra schema trước khi truy cập cột, để lỗi nêu rõ cột bị thiếu.
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset thiếu cột bắt buộc: {missing_columns}")
    if df.empty:
        raise ValueError("Dataset không có dòng dữ liệu")

    # STEP 3: Dữ liệu gốc phải đầy đủ; không tự drop hoặc impute vì sẽ làm lệch index.
    missing_by_column = df.isna().sum()
    columns_with_missing = missing_by_column[missing_by_column > 0]
    if not columns_with_missing.empty:
        details = {str(column): int(count) for column, count in columns_with_missing.items()}
        raise ValueError(f"Dataset có giá trị thiếu; không tự loại/điền dòng: {details}")

    # STEP 4: Kiểm tra bản ghi trùng và định danh khách hàng trước khi tạo ma trận.
    duplicate_rows = int(df.duplicated().sum())
    if duplicate_rows:
        raise ValueError(f"Dataset có {duplicate_rows} dòng trùng hoàn toàn")
    duplicate_ids = int(df["CLIENTNUM"].duplicated().sum())
    if duplicate_ids:
        raise ValueError(f"CLIENTNUM bị trùng ở {duplicate_ids} dòng")

    # STEP 5: Kiểm tra mọi cột số đã nhận diện và ép các cột contract sang float64.
    # Các cột số khác trong CSV cũng không được chứa Inf; các cột contract bắt
    # buộc phải chuyển được sang số dù pandas đọc chúng dưới dtype dạng chuỗi.
    required_numeric = ["CLIENTNUM", *config.FEATURES, *config.POSTHOC_COLS]
    numeric_columns = list(dict.fromkeys([
        *df.select_dtypes(include=[np.number]).columns.tolist(),
        *required_numeric,
    ]))
    numeric_values = {}
    for column in numeric_columns:
        try:
            values = pd.to_numeric(df[column], errors="raise").to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Cột {column!r} phải chứa dữ liệu số hợp lệ") from exc
        if not np.isfinite(values).all():
            raise ValueError(f"Cột {column!r} có giá trị không hữu hạn")
        numeric_values[column] = values

    # STEP 6: Ghép đúng hai feature theo config; không đưa ID, churn hay hạn mức vào X.
    X = np.column_stack([numeric_values[column] for column in config.FEATURES])
    churn = (df[config.TARGET_COL].to_numpy() == config.CHURN_VALUE).astype(bool)
    credit_limit = numeric_values[config.POSTHOC_COLS[0]].copy()

    return df, X, churn, credit_limit

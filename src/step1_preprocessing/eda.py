"""Thống kê mô tả trên feature Train ở đơn vị gốc."""

import numpy as np
import pandas as pd
from scipy.stats import skew

import config


def _feature_matrix(X_train, *, minimum_rows=2):
    """Kiểm tra ma trận N×D trước khi tính thống kê."""
    try:
        values = np.asarray(X_train, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("X_train phải chuyển được thành ma trận số thực") from exc
    if (values.ndim != 2 or values.shape[0] < minimum_rows
            or values.shape[1] != len(config.FEATURES)):
        raise ValueError(
            f"X_train phải có shape (N, {len(config.FEATURES)}) với N >= {minimum_rows}; "
            f"nhận {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("X_train phải chỉ chứa giá trị hữu hạn")
    return values


def describe_features(X_train) -> pd.DataFrame:
    """Tính thống kê mô tả từng feature Train ở đơn vị gốc.

    ``std_ddof0`` là độ lệch chuẩn theo quy ước population; đây cũng là mẫu số
    của StandardScaler. ``std_sample`` dùng ddof=1 và phục vụ mô tả mẫu.
    """
    values = _feature_matrix(X_train, minimum_rows=2)
    rows = []
    for j, name in enumerate(config.FEATURES):
        column = values[:, j]
        rows.append({
            "feature": name, "n": int(column.size),
            "mean": float(np.mean(column)), "std_ddof0": float(np.std(column, ddof=0)),
            "std_sample": float(np.std(column, ddof=1)), "min": float(np.min(column)),
            "q25": float(np.quantile(column, 0.25)), "median": float(np.median(column)),
            "q75": float(np.quantile(column, 0.75)), "max": float(np.max(column)),
        })
    return pd.DataFrame(rows)


def correlation(X_train) -> dict[str, pd.DataFrame]:
    """Tính Pearson (liên hệ tuyến tính) và Spearman (liên hệ thứ hạng).

    Tương quan mô tả liên hệ thống kê trong Train, không chứng minh nhân quả.
    Feature hằng số cho tương quan không xác định và được giữ NA.
    """
    values = _feature_matrix(X_train, minimum_rows=2)
    frame = pd.DataFrame(values, columns=config.FEATURES)
    return {"pearson": frame.corr(method="pearson"), "spearman": frame.corr(method="spearman")}


def correlation_interpretation(correlations) -> str:
    """Tạo nhận xét ngắn từ các hệ số thực tế, không gán ngưỡng phổ quát."""
    if not isinstance(correlations, dict) or not {"pearson", "spearman"}.issubset(correlations):
        raise ValueError("correlations cần có Pearson và Spearman")
    first, second = config.FEATURES
    pearson = correlations["pearson"].loc[first, second]
    spearman = correlations["spearman"].loc[first, second]
    if pd.isna(pearson) or pd.isna(spearman):
        return "Ít nhất một hệ số không xác định (ví dụ feature hằng); không diễn giải tương quan."
    difference = abs(float(pearson) - float(spearman))
    sign_text = "cùng dương" if pearson > 0 and spearman > 0 else (
        "cùng âm" if pearson < 0 and spearman < 0 else "khác dấu hoặc có hệ số bằng 0"
    )
    return (
        f"Trên Train, Pearson r={pearson:.4f} và Spearman ρ={spearman:.4f} ({sign_text}); "
        f"chênh lệch tuyệt đối là {difference:.4f}. Pearson mô tả liên hệ tuyến tính, "
        "Spearman mô tả liên hệ thứ hạng/đơn điệu. Nếu hai hệ số khác nhau, diễn giải thận trọng; "
        "tương quan không chứng minh nhân quả và không tự quyết định covariance GMM."
    )


def skewness(X_train) -> pd.DataFrame:
    """Adjusted Fisher–Pearson skewness, tính bằng ``scipy.stats.skew(bias=False)``.

    Giá trị dương biểu thị đuôi phải dài hơn. Đây là mô tả phân phối, không phải
    tiêu chí chọn K hay phép kiểm định chuẩn tính.
    """
    values = _feature_matrix(X_train, minimum_rows=3)
    rows = []
    for j, name in enumerate(config.FEATURES):
        column = values[:, j]
        constant = np.ptp(column) == 0.0
        rows.append({
            "feature": name, "n": int(column.size),
            "skewness_adjusted_fisher_pearson": None if constant else float(skew(column, bias=False)),
            "bias": False, "status": "constant" if constant else "ok",
        })
    return pd.DataFrame(rows)

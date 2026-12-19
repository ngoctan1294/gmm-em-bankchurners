"""Fit phép biến đổi trên Train và mô tả các thang đo ứng viên."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

import config

SCALER_METHODS = ("raw", "standard", "minmax", "robust")


def standardize(X_train, method: str = "standard") -> tuple[np.ndarray, object | None]:
    """Fit một transformer chỉ trên Train; Test chỉ được transform sau khi duyệt.

    StandardScaler dùng mean và population standard deviation (ddof=0), MinMax
    ánh xạ miền Train về [0,1], RobustScaler dùng median và IQR. Raw là identity.
    """
    if method not in SCALER_METHODS:
        raise ValueError(f"method phải thuộc {SCALER_METHODS}; nhận {method!r}")
    try:
        values = np.asarray(X_train, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("X_train phải chuyển được thành ma trận số thực") from exc
    if (values.ndim != 2 or values.shape[0] == 0
            or values.shape[1] != len(config.FEATURES)):
        raise ValueError(f"X_train phải có shape (N, {len(config.FEATURES)}) và N > 0")
    if not np.isfinite(values).all():
        raise ValueError("X_train phải chỉ chứa giá trị hữu hạn")
    if method == "raw":
        return values.copy(), None
    factories = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
    scaler = factories[method]()
    transformed = np.asarray(scaler.fit_transform(values), dtype=np.float64)
    if transformed.shape != values.shape or not np.isfinite(transformed).all():
        raise ValueError(f"Phép biến đổi {method!r} trả dữ liệu sai shape hoặc không hữu hạn")
    return transformed, scaler


def compare_scalers(X_train) -> dict:
    """Tính Raw và ba scaler trên cùng Train; không fit bất kỳ mô hình nào."""
    try:
        values = np.asarray(X_train, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("X_train phải chuyển được thành ma trận số thực") from exc
    if (values.ndim != 2 or values.shape[0] < 2
            or values.shape[1] != len(config.FEATURES)):
        raise ValueError(f"X_train phải có shape (N, {len(config.FEATURES)}) với N >= 2")
    if not np.isfinite(values).all():
        raise ValueError("X_train phải chỉ chứa giá trị hữu hạn")

    transformed, scalers, rows = {}, {}, []
    for method in SCALER_METHODS:
        data, scaler = standardize(values, method)
        transformed[method], scalers[method] = data, scaler
        for j, name in enumerate(config.FEATURES):
            column = data[:, j]
            q25, median, q75 = np.quantile(column, [0.25, 0.5, 0.75])
            rows.append({
                "method": method, "feature": name, "n": len(column),
                "mean": float(np.mean(column)), "std_ddof0": float(np.std(column, ddof=0)),
                "std_sample": float(np.std(column, ddof=1)), "min": float(np.min(column)),
                "q25": float(q25), "median": float(median), "q75": float(q75),
                "iqr": float(q75 - q25), "max": float(np.max(column)),
            })
    return {
        "transformed": transformed,
        "scalers": scalers,
        "scale_stats": pd.DataFrame(rows),
        "chosen_method": config.SCALER_CHOSEN,
        "comparison_status": "proposal_baseline_and_three_scalers",
    }

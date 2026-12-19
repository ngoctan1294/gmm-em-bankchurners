"""Thống kê khám phá và khảo sát mật độ KDE trên các feature Train."""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde, skew

import config


def correlation(X_train) -> dict[str, pd.DataFrame]:
    """Tính ma trận tương quan Pearson và Spearman trên Train.

    Parameters
    ----------
    X_train : array-like, shape (N, D)
        Feature Train theo đúng thứ tự ``config.FEATURES``; B1 dùng ``D=2``.
        Không được chứa NaN hoặc giá trị vô hạn.

    Returns
    -------
    dict[str, pandas.DataFrame]
        Hai ma trận ``pearson`` và ``spearman`` có shape ``(D, D)``; index và
        columns mang tên feature. Pearson đo liên hệ tuyến tính trên giá trị,
        Spearman đo tương quan Pearson trên thứ hạng.

    Raises
    ------
    ValueError
        Nếu X không phải ma trận ``(N, D)`` đúng số feature, có ít hơn 2 dòng,
        hoặc chứa giá trị không hữu hạn.

    Notes
    -----
    Tương quan mô tả liên hệ thống kê, không chứng minh quan hệ nhân quả. Nếu
    một feature hằng số, tương quan của feature đó không xác định và giữ NaN.
    """
    # STEP 1: Chuẩn hóa ma trận số thực để thống nhất axis dòng=mẫu, cột=feature.
    try:
        values = np.asarray(X_train, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("X_train phải chuyển được thành ma trận số thực") from exc
    expected_features = len(config.FEATURES)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] != expected_features:
        raise ValueError(
            f"X_train phải có shape (N, {expected_features}) với N >= 2; "
            f"nhận {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("X_train phải chỉ chứa giá trị hữu hạn")

    # STEP 2: Tạo DataFrame có tên cột cấu hình để kết quả vẫn rõ feature nào.
    train_frame = pd.DataFrame(values, columns=config.FEATURES)

    # STEP 3: Tính riêng tương quan tuyến tính và tương quan trên thứ hạng.
    # pandas giữ NaN ở hàng/cột hằng số vì tương quan của phương sai bằng 0 không xác định.
    return {
        "pearson": train_frame.corr(method="pearson"),
        "spearman": train_frame.corr(method="spearman"),
    }


def skewness(X_train) -> pd.DataFrame:
    """Tính adjusted Fisher–Pearson skewness cho từng feature Train.

    Parameters
    ----------
    X_train : array-like, shape (N, D)
        Feature Train theo thứ tự ``config.FEATURES``; B1 dùng ``D=2``.
        Giá trị phải hữu hạn và có ít nhất 3 hàng.

    Returns
    -------
    pandas.DataFrame
        Mỗi feature có một dòng với ``feature``, ``n``, ``skewness``, ``bias``
        và ``status``. ``bias`` luôn False; feature hằng số có skewness None
        và status ``constant`` vì moment bậc hai bằng 0.

    Raises
    ------
    ValueError
        Nếu shape không đúng, có ít hơn 3 hàng hoặc dữ liệu không hữu hạn.

    Notes
    -----
    Với mẫu không hằng, dùng hệ số hiệu chỉnh mẫu
    ``sqrt(N(N-1))/(N-2) * m3/m2**(3/2)`` (SciPy ``skew(..., bias=False)``).
    Skewness mô tả bất đối xứng phân phối; dấu dương biểu thị đuôi phải dài hơn.
    """
    # STEP 1: Chuẩn hóa và kiểm tra shape/finite trước khi áp dụng moment thống kê.
    try:
        values = np.asarray(X_train, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("X_train phải chuyển được thành ma trận số thực") from exc
    expected_features = len(config.FEATURES)
    if values.ndim != 2 or values.shape[0] < 3 or values.shape[1] != expected_features:
        raise ValueError(
            f"X_train phải có shape (N, {expected_features}) với N >= 3; "
            f"nhận {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("X_train phải chỉ chứa giá trị hữu hạn")

    # STEP 2: Tính theo từng cột; feature hằng số có mẫu số m2**(3/2)=0 nên ghi NA.
    rows = []
    for feature_index, feature_name in enumerate(config.FEATURES):
        column = values[:, feature_index]
        is_constant = np.ptp(column) == 0.0
        value = None if is_constant else float(skew(column, bias=False))
        rows.append(
            {
                "feature": feature_name,
                "n": int(column.size),
                "skewness": value,
                "bias": False,
                "status": "constant" if is_constant else "ok",
            }
        )

    # STEP 3: Bảng dạng dài giúp CSV lưu từng feature và trạng thái không xác định.
    return pd.DataFrame(rows, columns=["feature", "n", "skewness", "bias", "status"])


def kde_peaks(X_train) -> pd.DataFrame:
    """Ước lượng KDE đơn biến và kiểm tra độ nhạy của các đỉnh.

    Parameters
    ----------
    X_train : array-like, shape (N, D)
        Feature Train theo thứ tự ``config.FEATURES``; B1 dùng ``D=2``. Mỗi
        feature được ước lượng riêng, không ghép thành KDE đa biến.

    Returns
    -------
    pandas.DataFrame
        Bảng dài có một dòng cho mỗi đỉnh và cấu hình sensitivity. Cột gồm
        ``feature``, ``n``, ``bandwidth_factor``, ``prominence_fraction``,
        ``bandwidth``, ``peak_rank``, ``peak_value``, ``density``, ``prominence``
        và ``status``. Các dòng ``constant``/``no_peaks`` có các cột peak là NA.

    Raises
    ------
    ValueError
        Nếu shape không đúng, có ít hơn 2 hàng, dữ liệu không hữu hạn hoặc
        cấu hình KDE không hợp lệ.

    Notes
    -----
    Bandwidth gốc dùng Scott; sensitivity nhân Scott với
    ``config.KDE_BW_FACTORS``. Mỗi lưới có ``config.KDE_GRID_SIZE`` điểm, mở
    rộng hai phía ``config.KDE_GRID_BANDWIDTHS`` lần bandwidth. Một peak được
    ghi khi prominence đạt tỷ lệ tương ứng trong ``KDE_PROMINENCE_FRACTIONS``.
    Số peak chỉ là mô tả hình dạng KDE, không phải số cụm GMM.
    """
    # STEP 1: Chuẩn hóa đầu vào và kiểm tra cấu hình trước khi tính KDE tốn tài nguyên.
    try:
        values = np.asarray(X_train, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("X_train phải chuyển được thành ma trận số thực") from exc
    expected_features = len(config.FEATURES)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] != expected_features:
        raise ValueError(
            f"X_train phải có shape (N, {expected_features}) với N >= 2; "
            f"nhận {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("X_train phải chỉ chứa giá trị hữu hạn")
    if config.KDE_GRID_SIZE < 3 or config.KDE_GRID_BANDWIDTHS <= 0:
        raise ValueError("KDE_GRID_SIZE phải >= 3 và KDE_GRID_BANDWIDTHS phải dương")
    if not config.KDE_BW_FACTORS or any(factor <= 0 for factor in config.KDE_BW_FACTORS):
        raise ValueError("KDE_BW_FACTORS phải chứa các hệ số dương")
    if not config.KDE_PROMINENCE_FRACTIONS or any(
        not 0 < fraction < 1 for fraction in config.KDE_PROMINENCE_FRACTIONS
    ):
        raise ValueError("KDE_PROMINENCE_FRACTIONS phải nằm trong khoảng (0, 1)")

    # STEP 2: Ước lượng mỗi feature độc lập để đơn vị và bandwidth không bị trộn.
    rows = []
    for feature_index, feature_name in enumerate(config.FEATURES):
        column = values[:, feature_index]
        if np.ptp(column) == 0.0:
            # Feature hằng không có KDE xác định; ghi rõ trạng thái cho mọi tổ hợp.
            for bandwidth_factor in config.KDE_BW_FACTORS:
                for prominence_fraction in config.KDE_PROMINENCE_FRACTIONS:
                    rows.append(
                        {
                            "feature": feature_name,
                            "n": int(column.size),
                            "bandwidth_factor": float(bandwidth_factor),
                            "prominence_fraction": float(prominence_fraction),
                            "bandwidth": None,
                            "peak_rank": None,
                            "peak_value": None,
                            "density": None,
                            "prominence": None,
                            "status": "constant",
                        }
                    )
            continue

        # STEP 3: Quét mọi tổ hợp sensitivity; Scott là mốc, hệ số chỉ thay đổi độ mượt.
        for bandwidth_factor in config.KDE_BW_FACTORS:
            kde = gaussian_kde(
                column,
                bw_method=lambda estimator, multiplier=bandwidth_factor: (
                    estimator.scotts_factor() * multiplier
                ),
            )
            bandwidth = float(kde.factor * np.std(column, ddof=1))
            grid = np.linspace(
                float(column.min() - config.KDE_GRID_BANDWIDTHS * bandwidth),
                float(column.max() + config.KDE_GRID_BANDWIDTHS * bandwidth),
                num=config.KDE_GRID_SIZE,
            )
            density = kde(grid)

            for prominence_fraction in config.KDE_PROMINENCE_FRACTIONS:
                # STEP 4: find_peaks nhận ngưỡng prominence tuyệt đối suy ra từ mật độ cực đại.
                peak_indices, properties = find_peaks(
                    density,
                    prominence=float(prominence_fraction * density.max()),
                )
                if peak_indices.size == 0:
                    rows.append(
                        {
                            "feature": feature_name,
                            "n": int(column.size),
                            "bandwidth_factor": float(bandwidth_factor),
                            "prominence_fraction": float(prominence_fraction),
                            "bandwidth": bandwidth,
                            "peak_rank": None,
                            "peak_value": None,
                            "density": None,
                            "prominence": None,
                            "status": "no_peaks",
                        }
                    )
                    continue

                # STEP 5: Lưu vị trí theo thứ tự tăng để peak_rank ổn định giữa các lần chạy.
                for peak_rank, (peak_index, peak_prominence) in enumerate(
                    zip(peak_indices, properties["prominences"]), start=1
                ):
                    rows.append(
                        {
                            "feature": feature_name,
                            "n": int(column.size),
                            "bandwidth_factor": float(bandwidth_factor),
                            "prominence_fraction": float(prominence_fraction),
                            "bandwidth": bandwidth,
                            "peak_rank": peak_rank,
                            "peak_value": float(grid[peak_index]),
                            "density": float(density[peak_index]),
                            "prominence": float(peak_prominence),
                            "status": "ok",
                        }
                    )

    # STEP 6: Chuẩn hóa thứ tự cột để kết quả và CSV về sau có schema ổn định.
    columns = [
        "feature", "n", "bandwidth_factor", "prominence_fraction", "bandwidth",
        "peak_rank", "peak_value", "density", "prominence", "status",
    ]
    return pd.DataFrame(rows, columns=columns)

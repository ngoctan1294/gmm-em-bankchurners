"""Fit các phép biến đổi trên Train và đối chiếu hình học GMM/K-Means."""

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

import config
from src.shared.models import make_gmm, make_kmeans


def standardize(X_train, method: str = "standard") -> tuple[np.ndarray, object | None]:
    """Fit phép biến đổi trên Train và trả dữ liệu đã biến đổi cùng transformer.

    Parameters
    ----------
    X_train : array-like, shape (N, D)
        Ma trận feature Train hữu hạn theo đúng thứ tự cột ``config.FEATURES``.
        B1 dùng ``D=2``. Hàm không nhận Test để tránh fit/transform ứng viên trên Test.
    method : str
        Một trong ``raw``, ``standard``, ``minmax`` hoặc ``robust``. Lần lượt là
        identity, StandardScaler, MinMaxScaler và RobustScaler.

    Returns
    -------
    tuple[numpy.ndarray, object | None]
        ``(Z_train, scaler)``; Z có cùng shape/dtype số thực với ma trận đầu vào.
        Với ``raw``, Z là bản sao độc lập và scaler là None. Các method khác trả
        transformer đã fit chỉ bằng Train.

    Raises
    ------
    ValueError
        Nếu method không hỗ trợ, X sai shape hoặc có giá trị không hữu hạn.

    Notes
    -----
    Sau khi scaler được user chọn, pipeline có thể gọi ``scaler.transform(X_test)``
    đúng một lần. Với raw, pipeline giữ ``Z_test`` là bản sao của ``X_test``.
    """
    allowed_methods = {"raw", "standard", "minmax", "robust"}
    if not isinstance(method, str) or method not in allowed_methods:
        raise ValueError(f"method phải thuộc {sorted(allowed_methods)}; nhận {method!r}")

    # STEP 1: Kiểm tra ma trận để mọi phương pháp nhận cùng shape và dữ liệu hữu hạn.
    try:
        values = np.asarray(X_train, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("X_train phải chuyển được thành ma trận số thực") from exc
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != len(config.FEATURES):
        raise ValueError(
            f"X_train phải có shape (N, {len(config.FEATURES)}) với N >= 1; "
            f"nhận {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("X_train phải chỉ chứa giá trị hữu hạn")

    # STEP 2: Raw chỉ sao chép dữ liệu; không fit một scaler giả cho identity.
    if method == "raw":
        return values.copy(), None

    # STEP 3: Chọn transformer đã duyệt và fit_transform trên riêng X_train.
    scaler_factories = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "robust": RobustScaler,
    }
    scaler = scaler_factories[method]()
    Z_train = scaler.fit_transform(values)

    # STEP 4: Kiểm tra kết quả transformer để lỗi số học không truyền sang mô hình.
    if Z_train.shape != values.shape or not np.isfinite(Z_train).all():
        raise ValueError(f"Phép biến đổi {method!r} trả dữ liệu sai shape hoặc không hữu hạn")
    return np.asarray(Z_train, dtype=np.float64), scaler


def zscore_contrast(X_train, n_init: int) -> dict:
    """So sánh bốn phép tiền xử lý bằng ARI trên cùng tập Train.

    Parameters
    ----------
    X_train : array-like, shape (N, D)
        Ma trận Train hữu hạn, theo đúng thứ tự feature; B1 dùng ``D=2``.
    n_init : int
        Số lần khởi tạo giống nhau cho GMM và K-Means ở mọi phép biến đổi.

    Returns
    -------
    dict
        ``transformed`` ánh xạ method tới Z shape (N,D); ``scalers`` ánh xạ
        method tới transformer hoặc None; ``gmm`` và ``kmeans`` chứa estimator
        đã fit, labels shape (N,), cùng diagnostics; ``ari_gmm`` và
        ``ari_kmeans`` là ma trận pairwise (4,4); ``ari_vs_raw`` là ARI mỗi
        method so với raw; ``scale_stats`` có mean, sample std (ddof=1), min,
        max theo method/feature.

    Raises
    ------
    TypeError
        Nếu n_init không phải số nguyên.
    ValueError
        Nếu n_init < 1, X sai shape/không hữu hạn hoặc có ít hơn 4 mẫu.

    Notes
    -----
    Mỗi method dùng một GMM ``K=4, covariance_type='full'`` và một K-Means
    ``K=4``; cấu hình này chỉ là đối chứng tạm, không chọn model chính thức.
    Cùng seed và n_init áp dụng cho các method. ARI đo tương đồng nhãn và không
    phải accuracy. Không so BIC/LL giữa các hệ đo khác nhau.
    """
    if isinstance(n_init, (bool, np.bool_)) or not isinstance(n_init, (int, np.integer)):
        raise TypeError("n_init phải là số nguyên dương")
    if n_init < 1:
        raise ValueError("n_init phải là số nguyên dương")

    # STEP 1: Chuẩn hóa input một lần để mọi method dùng cùng mẫu và row order.
    try:
        values = np.asarray(X_train, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("X_train phải chuyển được thành ma trận số thực") from exc
    if values.ndim != 2 or values.shape[0] < 4 or values.shape[1] != len(config.FEATURES):
        raise ValueError(
            f"X_train phải có shape (N, {len(config.FEATURES)}) với N >= 4; "
            f"nhận {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("X_train phải chỉ chứa giá trị hữu hạn")

    methods = ("raw", "standard", "minmax", "robust")
    transformed = {}
    scalers = {}
    gmm_results = {}
    kmeans_results = {}
    scale_rows = []

    # STEP 2: Fit mọi transformer chỉ từ Train; không truyền hoặc đọc X_test.
    for method in methods:
        Z_train, scaler = standardize(values, method=method)
        transformed[method] = Z_train
        scalers[method] = scaler

        # STEP 3: Thống kê scale dùng ddof=1 để báo sample standard deviation.
        for feature_index, feature_name in enumerate(config.FEATURES):
            column = Z_train[:, feature_index]
            scale_rows.append(
                {
                    "method": method,
                    "feature": feature_name,
                    "mean": float(np.mean(column)),
                    "std": float(np.std(column, ddof=1)),
                    "min": float(np.min(column)),
                    "max": float(np.max(column)),
                }
            )

        # STEP 4: Fit GMM đối chứng bằng đúng factory/config dùng chung; giữ labels theo row.
        gmm_model = make_gmm(
            k=4,
            cov_type="full",
            n_init=int(n_init),
            seed=config.SEED,
        ).fit(Z_train)
        gmm_results[method] = {
            "model": gmm_model,
            "labels": np.asarray(gmm_model.predict(Z_train), dtype=np.int64),
            "converged": bool(gmm_model.converged_),
            "n_iter": int(gmm_model.n_iter_),
        }

        # STEP 5: Fit K-Means trên cùng Z, K, seed và n_init để so ARI công bằng.
        kmeans_model = make_kmeans(k=4, n_init=int(n_init), seed=config.SEED).fit(Z_train)
        kmeans_results[method] = {
            "model": kmeans_model,
            "labels": np.asarray(kmeans_model.labels_, dtype=np.int64),
            "n_iter": int(kmeans_model.n_iter_),
            "max_iter": int(kmeans_model.max_iter),
            "hit_max_iter": bool(kmeans_model.n_iter_ >= kmeans_model.max_iter),
        }

    # STEP 6: Tính ARI cho mọi cặp trên cùng N mẫu; ARI bất biến với hoán vị nhãn.
    ari_gmm = pd.DataFrame(index=methods, columns=methods, dtype=np.float64)
    ari_kmeans = pd.DataFrame(index=methods, columns=methods, dtype=np.float64)
    for left_method in methods:
        for right_method in methods:
            ari_gmm.loc[left_method, right_method] = adjusted_rand_score(
                gmm_results[left_method]["labels"], gmm_results[right_method]["labels"]
            )
            ari_kmeans.loc[left_method, right_method] = adjusted_rand_score(
                kmeans_results[left_method]["labels"], kmeans_results[right_method]["labels"]
            )

    # STEP 7: Trích riêng raw baseline để bảng diễn giải nhanh vẫn giữ metric pairwise đầy đủ.
    ari_vs_raw = pd.DataFrame(
        {
            "gmm_ari_vs_raw": ari_gmm.loc["raw"],
            "kmeans_ari_vs_raw": ari_kmeans.loc["raw"],
        }
    )
    ari_vs_raw.index.name = "method"

    return {
        "transformed": transformed,
        "scalers": scalers,
        "gmm": gmm_results,
        "kmeans": kmeans_results,
        "ari_gmm": ari_gmm,
        "ari_kmeans": ari_kmeans,
        "ari_vs_raw": ari_vs_raw,
        "scale_stats": pd.DataFrame(
            scale_rows, columns=["method", "feature", "mean", "std", "min", "max"]
        ),
    }

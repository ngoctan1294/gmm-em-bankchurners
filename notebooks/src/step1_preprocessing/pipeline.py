"""B1 · Load, split đã chốt, EDA Train, đối chứng scale và artifacts."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import config
from . import checkpoint, eda, figures, load, scale, split


def run(ctx, store):
    """Chạy B1 và trả đầy đủ dữ liệu gốc, Train/Test positional và Z đã chốt.

    Parameters
    ----------
    ctx : dict
        Phải có ``n_init`` (số lần khởi tạo đã chọn bởi run mode); có thể có
        ``output_paths`` là ``config.OutputPaths`` do runner kích hoạt.
    store : NumberStore
        Kho số của runner. B1 hiện không thêm khóa số vì mapping slide đầy đủ
        chưa có trong workspace; bảng/figure được ghi theo tên artifact riêng.

    Returns
    -------
    dict
        Bản sao ctx được bổ sung ``df``, ``idx_train``, ``idx_test``,
        ``X_train``, ``X_test``, ``Z_train``, ``Z_test``, ``scaler``,
        ``churn``, ``credit_limit``, cùng ``eda``, ``preprocessing_contrast``
        và ``b1_artifacts``. Artifacts gồm bảng, hình, hình bổ sung và đường dẫn
        checkpoint khi dùng StandardScaler. X/Z có shape tương ứng ``(N_train,2)`` và
        ``(N_test,2)``; churn/credit_limit giữ toàn bộ N dòng gốc theo positional
        alignment với df. ``scaler`` đã fit chỉ trên Train.

    Raises
    ------
    KeyError, TypeError, ValueError
        Nếu thiếu n_init, cấu hình scaler sai hoặc source data không đạt contract.

    Notes
    -----
    ``STRATIFY=False`` là split đã chốt. Chỉ Train được dùng cho EDA, contrast,
    và fit scaler. X_test chỉ được transform đúng một lần bằng StandardScaler
    đã chốt. Test không được dùng để chọn scaler hay mô hình. Kết quả contrast
    K=4/full là đối chứng tạm, không phải quyết định K chính thức.
    """
    if not isinstance(ctx, dict):
        raise TypeError("ctx phải là dict")
    if "n_init" not in ctx:
        raise KeyError("ctx thiếu key 'n_init'")

    # STEP 1: Đọc dữ liệu và tách feature/biến hậu kiểm còn căn chỉnh theo df.
    df, X, churn, credit_limit = load.load()

    # STEP 2: Áp dụng split duy nhất đã chốt; indices là vị trí của dòng trong df.
    idx_train, idx_test = split.split(X, churn, stratify=config.STRATIFY)
    X_train = X[idx_train]
    X_test = X[idx_test]
    churn_train = churn[idx_train]

    # STEP 3: Chỉ Train đi vào thống kê mô tả; Test chỉ đóng góp kích thước split.
    correlations = eda.correlation(X_train)
    skewness_table = eda.skewness(X_train)
    peak_table = eda.kde_peaks(X_train)

    # STEP 4: So sánh candidate preprocessing trên cùng Train, dùng n_init của runner.
    contrast = scale.zscore_contrast(X_train, n_init=ctx["n_init"])
    chosen_method = config.SCALER_CHOSEN
    if chosen_method not in contrast["transformed"]:
        raise ValueError(
            f"SCALER_CHOSEN phải thuộc {tuple(contrast['transformed'])}; nhận {chosen_method!r}"
        )

    # STEP 5: Tái sử dụng transformer đã fit ở Train; Test chỉ được transform một lần.
    scaler = contrast["scalers"][chosen_method]
    Z_train = contrast["transformed"][chosen_method]
    Z_test = X_test.copy() if scaler is None else np.asarray(scaler.transform(X_test), dtype=np.float64)
    if Z_test.shape != X_test.shape or not np.isfinite(Z_test).all():
        raise ValueError("Z_test phải hữu hạn và cùng shape với X_test sau transform đã chốt")

    # STEP 6: Tạo bảng Train-only; với Test chỉ ghi N để xác nhận kích thước đã định.
    feature_stats = []
    for feature_index, feature_name in enumerate(config.FEATURES):
        column = X_train[:, feature_index]
        skew_row = skewness_table.loc[skewness_table["feature"] == feature_name].iloc[0]
        feature_stats.append(
            {
                "feature": feature_name,
                "n": int(column.size),
                "mean": float(np.mean(column)),
                "std": float(np.std(column, ddof=1)),
                "min": float(np.min(column)),
                "max": float(np.max(column)),
                "skewness": skew_row["skewness"],
                "skewness_bias": bool(skew_row["bias"]),
                "skewness_status": skew_row["status"],
            }
        )

    # STEP 7: Chuyển hai correlation matrix thành bảng dài numeric, dễ đọc bằng CSV.
    correlation_rows = []
    for method_name, matrix in correlations.items():
        for row_feature in config.FEATURES:
            for column_feature in config.FEATURES:
                value = matrix.loc[row_feature, column_feature]
                correlation_rows.append(
                    {
                        "method": method_name,
                        "feature_x": row_feature,
                        "feature_y": column_feature,
                        "correlation": None if pd.isna(value) else float(value),
                    }
                )
    correlation_table = pd.DataFrame(
        correlation_rows, columns=["method", "feature_x", "feature_y", "correlation"]
    )

    # STEP 8: Tạo pairwise ARI records; mọi cặp dùng cùng sample Train.
    contrast_rows = []
    for estimator_name, matrix in (
        ("gmm", contrast["ari_gmm"]),
        ("kmeans", contrast["ari_kmeans"]),
    ):
        for method_left in matrix.index:
            for method_right in matrix.columns:
                contrast_rows.append(
                    {
                        "estimator": estimator_name,
                        "method_left": method_left,
                        "method_right": method_right,
                        "ari": float(matrix.loc[method_left, method_right]),
                    }
                )
    contrast_table = pd.DataFrame(
        contrast_rows, columns=["estimator", "method_left", "method_right", "ari"]
    )

    # STEP 9: Split summary chỉ có Train statistics và Test row count, không chứa Test values.
    split_summary = {
        "stratify": bool(config.STRATIFY),
        "test_size": float(config.TEST_SIZE),
        "seed": int(config.SEED),
        "n_total": int(len(df)),
        "n_train": int(idx_train.size),
        "n_test": int(idx_test.size),
        "train_churn_rate": float(churn_train.mean()),
        "scaler_chosen": chosen_method,
        "n_init_contrast": int(ctx["n_init"]),
    }
    for feature_index, feature_name in enumerate(config.FEATURES):
        column = X_train[:, feature_index]
        split_summary[f"train_mean_{feature_name}"] = float(np.mean(column))
        split_summary[f"train_std_{feature_name}"] = float(np.std(column, ddof=1))
    split_summary_table = pd.DataFrame([split_summary])

    # STEP 10: Định tuyến các bảng theo output mode active; không ghi số không có slide mapping.
    output_paths = ctx.get("output_paths", config.output_paths())
    output_paths.tables.mkdir(parents=True, exist_ok=True)
    table_payloads = {
        "split_summary.csv": split_summary_table,
        "correlation.csv": correlation_table,
        "train_eda.csv": pd.DataFrame(feature_stats),
        "kde_peaks.csv": peak_table,
        "preprocessing_contrast.csv": contrast_table,
        "preprocessing_scale_stats.csv": contrast["scale_stats"],
    }
    table_paths = {}
    for filename, table in table_payloads.items():
        table_path = output_paths.tables / filename
        table.to_csv(table_path, index=False, na_rep="")
        table_paths[filename] = str(table_path)

    # STEP 11: Vẽ từ dữ liệu/kết quả đã tính; không fit GMM/K-Means trong figures.py.
    figure_paths = {
        "eda": str(figures.plot_eda(X_train)),
        "kde": str(figures.plot_kde(X_train, peak_table)),
        "preprocessing": str(figures.plot_zscore(X_train, contrast)),
    }
    ellipse_path = figures.plot_zscore_ellipses(X_train, contrast)

    # STEP 12: Checkpoint phiên bản 1 hỗ trợ StandardScaler đã chốt trong config.
    # Giữ các phương án khác của pipeline dùng được khi chạy đối chứng.
    checkpoint_paths = None
    if chosen_method == "standard":
        checkpoint_paths = checkpoint.save_train_checkpoint(
            output_paths.root / "checkpoint", X_train, Z_train, scaler,
            {
                "features": list(config.FEATURES),
                "seed": int(config.SEED),
                "test_size": float(config.TEST_SIZE),
                "stratify": bool(config.STRATIFY),
                "dataset_sha256": hashlib.sha256(Path(config.DATA_CSV).read_bytes()).hexdigest(),
                "train_indices_sha256": hashlib.sha256(
                    np.asarray(idx_train, dtype="<i8").tobytes()
                ).hexdigest(),
            },
        )

    # STEP 13: Trả contract B1; churn/credit_limit là vector toàn df để bước B5 index đúng.
    updated_ctx = dict(ctx)
    updated_ctx.update(
        {
            "df": df,
            "idx_train": idx_train,
            "idx_test": idx_test,
            "X_train": X_train,
            "X_test": X_test,
            "Z_train": Z_train,
            "Z_test": Z_test,
            "scaler": scaler,
            "churn": churn,
            "credit_limit": credit_limit,
            "eda": {
                "correlation": correlations,
                "skewness": skewness_table,
                "kde_peaks": peak_table,
            },
            "preprocessing_contrast": contrast,
            "b1_artifacts": {
                "tables": table_paths,
                "figures": figure_paths,
                "supplemental_figures": {"preprocessing_ellipses": str(ellipse_path)},
                "checkpoint": (
                    {key: str(path) for key, path in checkpoint_paths.items()}
                    if checkpoint_paths is not None else None
                ),
            },
        }
    )
    return updated_ctx

"""B1 · Load, kiểm tra dữ liệu, split, EDA và preprocessing."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import config
from . import checkpoint, eda, figures, load, scale, split


def _sanity_checks(df, X, churn, credit_limit, idx_train, idx_test):
    """Chặn sai shape, thứ tự feature hoặc alignment trước khi fit scaler."""
    assert X.ndim == 2 and X.shape == (len(df), len(config.FEATURES))
    assert X.dtype == np.float64 and churn.shape == credit_limit.shape == (len(df),)
    assert list(config.FEATURES) == ["Total_Trans_Ct", "Total_Trans_Amt"]
    np.testing.assert_allclose(X, df.loc[:, config.FEATURES].to_numpy(dtype=np.float64))
    np.testing.assert_array_equal(churn, df[config.TARGET_COL].eq(config.CHURN_VALUE).to_numpy())
    np.testing.assert_allclose(credit_limit, df[config.POSTHOC_COLS[0]].to_numpy(dtype=np.float64))
    assert np.isfinite(X).all()
    positions = np.arange(len(df), dtype=np.int64)
    assert np.intersect1d(idx_train, idx_test).size == 0
    np.testing.assert_array_equal(np.sort(np.concatenate([idx_train, idx_test])), positions)
    repeat_train, repeat_test = split.split(X, churn, stratify=False)
    np.testing.assert_array_equal(idx_train, repeat_train)
    np.testing.assert_array_equal(idx_test, repeat_test)


def run(ctx, store):
    """Chạy B1 theo cấu hình đã duyệt và trả contract tương thích cho B2–B5.

    Churn và Credit_Limit chỉ được giữ để hậu kiểm. X_train/X_test chỉ có hai
    FEATURES. Scaler được fit trên Train; Test chỉ transform bằng scaler đã duyệt.
    """
    if not isinstance(ctx, dict) or "n_init" not in ctx:
        raise ValueError("ctx B1 cần key n_init")
    df, X, churn, credit_limit = load.load()
    data_schema, data_quality = load.audit_data(df)
    idx_train, idx_test = split.split(X, churn, stratify=config.STRATIFY)
    _sanity_checks(df, X, churn, credit_limit, idx_train, idx_test)
    X_train, X_test = X[idx_train], X[idx_test]
    churn_train = churn[idx_train]

    # STEP 1: EDA luôn dùng Train gốc, không nhìn Test để mô tả/chọn mô hình.
    correlations = eda.correlation(X_train)
    skewness_table = eda.skewness(X_train)
    feature_stats = eda.describe_features(X_train).merge(skewness_table, on=["feature", "n"])
    correlation_rows = [
        {"method": method, "feature_x": row, "feature_y": column,
         "correlation": None if pd.isna(matrix.loc[row, column]) else float(matrix.loc[row, column])}
        for method, matrix in correlations.items()
        for row in config.FEATURES for column in config.FEATURES
    ]
    correlation_table = pd.DataFrame(correlation_rows)
    interpretation = eda.correlation_interpretation(correlations)

    # STEP 2: Scaler candidates đều fit trên cùng Train; đây không phải GMM/K-Means run.
    comparison = scale.compare_scalers(X_train)
    chosen_method = config.SCALER_CHOSEN
    if chosen_method not in comparison["transformed"]:
        raise ValueError(f"SCALER_CHOSEN không thuộc {scale.SCALER_METHODS}")
    scaler = comparison["scalers"][chosen_method]
    Z_train = comparison["transformed"][chosen_method]
    Z_test = X_test.copy() if scaler is None else np.asarray(scaler.transform(X_test), dtype=np.float64)
    if (Z_train.shape != X_train.shape or Z_test.shape != X_test.shape
            or not np.isfinite(Z_train).all() or not np.isfinite(Z_test).all()):
        raise ValueError("Z_train/Z_test phải hữu hạn và cùng shape với X tương ứng")
    if scaler is not None and int(scaler.n_samples_seen_) != len(X_train):
        raise RuntimeError("Scaler không được fit đúng trên Train")

    # STEP 3: Bảng split chỉ có thống kê feature Train; churn rate là mô tả.
    split_summary = pd.DataFrame([{
        "n_total": len(df), "n_train": len(idx_train), "n_test": len(idx_test),
        "test_size": config.TEST_SIZE, "shuffle": True, "stratify": config.STRATIFY,
        "seed": config.SEED, "train_test_disjoint": True, "coverage_complete": True,
        "reproducible": True, "train_churn_rate_descriptive": float(churn_train.mean()),
        "scaler_chosen": chosen_method, "features": ",".join(config.FEATURES),
    }])

    paths = ctx.get("output_paths", config.output_paths())
    paths.tables.mkdir(parents=True, exist_ok=True)
    table_payloads = {
        "data_schema.csv": data_schema, "data_quality.csv": data_quality,
        "split_summary.csv": split_summary, "correlation.csv": correlation_table,
        "train_eda.csv": feature_stats, "preprocessing_scale_stats.csv": comparison["scale_stats"],
        "correlation_interpretation.csv": pd.DataFrame([{"interpretation": interpretation}]),
    }
    table_paths = {}
    for filename, table in table_payloads.items():
        target = paths.tables / filename
        table.to_csv(target, index=False, na_rep="")
        table_paths[filename] = str(target)

    figure_paths = {
        "eda": str(figures.plot_eda(X_train)),
        "preprocessing": str(figures.plot_scalers(X_train, comparison["transformed"])),
    }
    kde_peaks_summary = None
    if ctx.get("include_preprocessing_diagnostics", False):
        figure_paths.update({
            "before_after_equal_scale": str(figures.plot_before_after_equal_scale(X_train, Z_train)),
            "before_after_distributions": str(figures.plot_before_after_distributions(X_train, Z_train)),
            "kde_peaks_raw": str(figures.plot_kde_peaks(X_train, standardized=False)),
            "kde_peaks_standardized": str(figures.plot_kde_peaks(Z_train, standardized=True)),
        })
        kde_peaks_summary = figures.summarize_kde_peaks(X_train, Z_train)
    checkpoint_paths = None
    if chosen_method == "standard":
        checkpoint_paths = checkpoint.save_train_checkpoint(
            paths.root / "checkpoint", X_train, Z_train, scaler,
            {"features": list(config.FEATURES), "seed": int(config.SEED),
             "test_size": float(config.TEST_SIZE), "stratify": bool(config.STRATIFY),
             "dataset_sha256": hashlib.sha256(Path(config.DATA_CSV).read_bytes()).hexdigest(),
             "train_indices_sha256": hashlib.sha256(np.asarray(idx_train, dtype="<i8").tobytes()).hexdigest()},
        )

    b1_artifacts = {
        "tables": table_paths,
        "figures": figure_paths,
        "checkpoint": ({key: str(value) for key, value in checkpoint_paths.items()}
                       if checkpoint_paths else None),
    }
    if kde_peaks_summary is not None:
        b1_artifacts["kde_peaks_summary"] = kde_peaks_summary

    updated = dict(ctx)
    updated.update({
        "df": df, "idx_train": idx_train, "idx_test": idx_test,
        "X_train": X_train, "X_test": X_test, "Z_train": Z_train, "Z_test": Z_test,
        "scaler": scaler, "churn": churn, "credit_limit": credit_limit,
        "eda": {"correlation": correlations, "skewness": skewness_table,
                "interpretation": interpretation},
        "preprocessing_contrast": comparison,
        "b1_artifacts": b1_artifacts,
    })
    return updated

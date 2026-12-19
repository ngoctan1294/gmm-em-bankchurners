"""Kiểm tra tích hợp pipeline B1, bảng CSV và figures trên fixture nhỏ."""

import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config
from src.shared.numbers import NumberStore
from src.step1_preprocessing import pipeline


def _bankchurner_fixture(path, n=160):
    """Ghi fixture schema B1 với bốn nhóm feature và hai lớp churn."""
    rng = np.random.default_rng(53)
    centers = np.array([[18.0, 1200.0], [38.0, 3100.0], [62.0, 6200.0], [92.0, 11500.0]])
    labels = np.arange(n) % 4
    frame = pd.DataFrame(
        {
            "CLIENTNUM": np.arange(900000, 900000 + n),
            "Attrition_Flag": np.where(np.arange(n) % 5 == 0, "Attrited Customer", "Existing Customer"),
            "Total_Trans_Ct": centers[labels, 0] + rng.normal(0.0, 3.0, n),
            "Total_Trans_Amt": centers[labels, 1] + rng.normal(0.0, 350.0, n),
            "Credit_Limit": rng.uniform(1000.0, 20000.0, n),
        }
    )
    frame.to_csv(path, index=False)
    return frame


def test_b1_pipeline_preserves_alignment_transforms_test_once_and_routes_artifacts(tmp_path, monkeypatch):
    """B1 dùng Train cho fit/EDA, trả ctx contract và lưu bảng/hình vào mode riêng."""
    data_path = tmp_path / "BankChurners_fixture.csv"
    _bankchurner_fixture(data_path)
    monkeypatch.setattr(config, "DATA_CSV", data_path)
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "outputs")
    paths = config.output_paths("diagnostic")
    monkeypatch.setattr(config, "_ACTIVE_OUTPUT_PATHS", paths)
    monkeypatch.setattr(config, "STRATIFY", False)
    monkeypatch.setattr(config, "SCALER_CHOSEN", "standard")

    # STEP 1: Chạy B1 nonofficial với ít init; fixture không chạm dataset/output thật.
    store = NumberStore(official=False)
    result = pipeline.run({"n_init": 1, "run_mode": "diagnostic", "output_paths": paths}, store)

    # STEP 2: Xác nhận df, positional indices và vector hậu kiểm giữ row alignment.
    assert result["df"].shape == (160, 5)
    assert result["idx_train"].shape == (128,)
    assert result["idx_test"].shape == (32,)
    assert len(np.intersect1d(result["idx_train"], result["idx_test"])) == 0
    np.testing.assert_array_equal(
        np.sort(np.concatenate((result["idx_train"], result["idx_test"]))), np.arange(160)
    )
    np.testing.assert_array_equal(
        result["X_train"], result["df"].loc[result["idx_train"], config.FEATURES].to_numpy()
    )
    assert result["churn"].shape == result["credit_limit"].shape == (160,)

    # STEP 3: Scaler chỉ học Train; X_test biến đổi bằng chính scaler đã fit.
    assert isinstance(result["scaler"], StandardScaler)
    np.testing.assert_allclose(result["scaler"].mean_, result["X_train"].mean(axis=0))
    np.testing.assert_allclose(result["Z_train"], result["scaler"].transform(result["X_train"]))
    np.testing.assert_allclose(result["Z_test"], result["scaler"].transform(result["X_test"]))
    assert result["Z_test"].shape == result["X_test"].shape

    # STEP 4: Kiểm tra schema artifact và bảo đảm split summary không có thống kê Test.
    table_paths = result["b1_artifacts"]["tables"]
    expected_tables = {
        "data_schema.csv", "data_quality.csv", "split_summary.csv", "correlation.csv",
        "train_eda.csv", "preprocessing_scale_stats.csv", "correlation_interpretation.csv",
    }
    assert set(table_paths) == expected_tables
    assert all((paths.tables / name).is_file() for name in expected_tables)
    summary = pd.read_csv(table_paths["split_summary.csv"])
    assert summary.loc[0, "n_train"] == 128
    assert summary.loc[0, "n_test"] == 32
    assert "test_churn_rate" not in summary.columns
    assert "test_feature_mean" not in " ".join(summary.columns)
    quality = pd.read_csv(table_paths["data_quality.csv"]).set_index("metric")["value"]
    assert quality["n_rows"] == 160 and quality["n_columns"] == 5
    assert quality["duplicate_complete_rows"] == 0
    assert quality["duplicate_rows_ignoring_CLIENTNUM"] == 0
    assert quality["duplicate_CLIENTNUM_rows"] == 0
    stats = pd.read_csv(table_paths["preprocessing_scale_stats.csv"])
    assert len(stats) == 8 and set(stats["method"]) == {"raw", "standard", "minmax", "robust"}

    # STEP 5: Figures theo slide 21/22 được lưu nonofficial; không thêm số chưa map slide.
    figure_paths = result["b1_artifacts"]["figures"]
    assert set(figure_paths) == {"eda", "preprocessing"}
    assert all(path.endswith(".png") and __import__("pathlib").Path(path).is_file()
               for path in figure_paths.values())
    assert not store._items


def test_plot_scalers_rejects_incomplete_transformations():
    """Figure B1 chỉ nhận kết quả scaler đã tính, không fit model ngầm."""
    with np.testing.assert_raises_regex(ValueError, "Kết quả standard"):
        from src.step1_preprocessing.figures import plot_scalers

        plot_scalers(np.ones((4, 2)), {})

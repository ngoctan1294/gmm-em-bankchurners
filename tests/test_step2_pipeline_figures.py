"""Kiểm tra hình, CSV, NumberStore và contract tích hợp B2 trên Train tổng hợp."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

import config
from src.shared.numbers import NumberStore
from src.step1_preprocessing.scale import standardize
from src.step2_model_selection import figures, pipeline


@pytest.fixture
def b2_inputs(tmp_path, monkeypatch):
    """Tạo Train nhỏ và định tuyến toàn bộ artifact vào thư mục tạm."""
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(config, "K_RANGE", range(1, 4))
    monkeypatch.setattr(config, "COV_TYPES", ("full", "diag", "tied", "spherical"))
    monkeypatch.setattr(config, "CV_FOLDS", 3)
    monkeypatch.setattr(config, "K_CHOSEN", 2)
    paths = config.output_paths("diagnostic")
    monkeypatch.setattr(config, "_ACTIVE_OUTPUT_PATHS", paths)
    rng = np.random.default_rng(19)
    X = np.vstack([rng.normal([15, 900], [2, 100], size=(45, 2)),
                   rng.normal([45, 3500], [3, 200], size=(45, 2))])
    Z, _ = standardize(X, config.SCALER_CHOSEN)
    return {"X_train": X, "Z_train": Z, "n_init": 1, "run_mode": "diagnostic", "output_paths": paths}


def test_b2_outputs_and_context(b2_inputs):
    """Pipeline xuất bảng và hình trong mode diagnostic, giữ cache và ghi số hữu hạn."""
    store = NumberStore(official=False)
    with threadpool_limits(limits=1):
        result = pipeline.run(b2_inputs, store)
    paths = b2_inputs["output_paths"]
    expected_tables = {"grid_bic.csv": 12, "criteria_table.csv": 12, "cv_folds.csv": 36,
                       "model_selection_summary.csv": 12}
    # STEP 1: Kiểm tra số dòng và dữ liệu số đọc lại từ CSV.
    for name, count in expected_tables.items():
        assert len(pd.read_csv(paths.tables / name)) == count
    assert (paths.tables / "criteria_winners.csv").is_file()
    assert set(result["grid"]["models"]) == {(cov, k) for cov in config.COV_TYPES for k in config.K_RANGE}
    assert result["criteria"].shape[0] == 12 and result["cv_folds"].shape[0] == 36
    assert result["k_choice"]["k"] == 2
    assert "b2_selection" in result and "b2_artifacts" in result
    full_k2 = result["criteria"].query("K == 2 and covariance_type == 'full'").iloc[0]
    assert store.get("b2.full.k2.bic") == pytest.approx(full_k2["bic"])
    # STEP 2: Xác nhận đủ năm PNG đọc được, mỗi hình có kích thước dương.
    expected_figures = {"s24_bic_grid.png", "s24_delta_bic.png", "s17_bic_vs_icl.png",
                        "s18_cov_types.png", "sB4_selection_metrics.png"}
    assert {path.name for path in paths.figures.glob("*.png")} == expected_figures
    for name in expected_figures:
        image = plt.imread(paths.figures / name)
        assert image.shape[0] > 0 and image.shape[1] > 0
    assert not (paths.root.parent / "figures").exists()
    assert not plt.get_fignums()


def test_official_rejects_unapproved_model(b2_inputs, monkeypatch):
    """Official dừng trước khi ghi artifact nếu quyết định mô hình chưa được duyệt."""
    monkeypatch.setattr(config, "OFFICIAL_GATES", {"split": True, "scaler": True, "model": False})
    b2_inputs["run_mode"] = "official"
    with threadpool_limits(limits=1), pytest.raises(RuntimeError, match="không khớp"):
        pipeline.run(b2_inputs, NumberStore())
    assert not b2_inputs["output_paths"].tables.exists()


def test_official_rejects_different_proposal(b2_inputs, monkeypatch):
    """K đã ghi trong config không khớp đề xuất thì official dừng trước khi xuất."""
    monkeypatch.setattr(config, "OFFICIAL_GATES", {"split": True, "scaler": True, "model": True})
    monkeypatch.setattr(config, "K_CHOSEN", 99)
    b2_inputs["run_mode"] = "official"
    with threadpool_limits(limits=1), pytest.raises(RuntimeError, match="không khớp"):
        pipeline.run(b2_inputs, NumberStore())
    assert not b2_inputs["output_paths"].tables.exists()


def test_fast_outputs_are_separate_from_diagnostic(b2_inputs, monkeypatch):
    """Mode fast ghi vào thư mục riêng và không ghi đè output diagnostic."""
    diagnostic = b2_inputs["output_paths"]
    fast = config.output_paths("fast")
    monkeypatch.setattr(config, "_ACTIVE_OUTPUT_PATHS", fast)
    b2_inputs.update({"run_mode": "fast", "output_paths": fast})
    with threadpool_limits(limits=1):
        pipeline.run(b2_inputs, NumberStore(official=False))
    assert (fast.tables / "grid_bic.csv").is_file()
    assert (fast.figures / "s24_bic_grid.png").is_file()
    assert not diagnostic.tables.exists()
    assert not diagnostic.figures.exists()


def test_figures_validate_tables_and_use_actual_minima(b2_inputs, monkeypatch):
    """Dấu cực tiểu theo số liệu thực, ΔBIC dùng dấu đã tính và bỏ NA."""
    table = pd.DataFrame({"K": [1, 2, 3], "covariance_type": ["full"] * 3,
                          "bic": [100., 80., 90.], "icl_map": [105., 86., 78.],
                          "valid": [True] * 3, "delta_bic_prev": [np.nan, 20., -10.]})
    captured = []

    def capture_figure(fig, slide, name):
        captured.append(fig)
        return name

    monkeypatch.setattr(figures.style, "save_fig", capture_figure)
    figures.plot_bic_vs_icl(table)
    # STEP 1: Điểm sao là cực tiểu riêng của BIC và ICL trên dữ liệu đầu vào.
    np.testing.assert_allclose(captured[-1].axes[0].collections[0].get_offsets(), [[2, 80]])
    np.testing.assert_allclose(captured[-1].axes[1].collections[0].get_offsets(), [[3, 78]])
    figures.plot_dbic(table)
    np.testing.assert_allclose(captured[-1].axes[0].lines[0].get_ydata(), [20, -10])
    for fig in captured:
        plt.close(fig)
    with pytest.raises(ValueError):
        figures.plot_bic_vs_icl(table.drop(columns="bic"))
    with pytest.raises(ValueError):
        figures.plot_bic_grid({})


def test_number_store_records_missing_metric_with_reason(b2_inputs, monkeypatch):
    """CV không hợp lệ được ghi NA kèm lý do thay vì NaN trong JSON."""
    original = pipeline.criteria.criteria_table

    def missing_cv(*args, **kwargs):
        result = original(*args, **kwargs)
        result["table"].loc[result["table"]["K"].eq(2), "cv_mean_ll"] = np.nan
        result["table"].loc[result["table"]["K"].eq(2), "cv_valid"] = False
        return result

    monkeypatch.setattr(pipeline.criteria, "criteria_table", missing_cv)
    store = NumberStore(official=False)
    with threadpool_limits(limits=1):
        pipeline.run(b2_inputs, store)
    assert store.get("b2.full.k2.cv_mean_ll") is None
    assert store._items["b2.full.k2.cv_mean_ll"]["reason"]

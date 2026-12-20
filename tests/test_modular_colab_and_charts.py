"""Kiểm tra kiến trúc Modular (Hướng đi 1): biểu đồ nâng cấp, conclusions động và notebook Colab."""

import ast
import sys
import warnings
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import config
from src.shared import conclusions, style
from src.shared.numbers import NumberStore
from src.step1_preprocessing import figures as b1_figures, pipeline as b1_pipeline
from src.step2_model_selection import figures as b2_figures, pipeline as b2_pipeline
from src.step3_training import pipeline as b3_pipeline

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import build_step_notebooks as builder
from build_step_reports import build as build_reports, bundle_outputs_zip


def _synthetic_bankchurners_csv(path: Path, n: int = 160) -> Path:
    rng = np.random.default_rng(77)
    centers = np.array([[22.0, 1300.0], [44.0, 3200.0], [72.0, 6800.0], [104.0, 12800.0]])
    labels = np.arange(n) % 4
    frame = pd.DataFrame({
        "CLIENTNUM": np.arange(700000, 700000 + n),
        "Attrition_Flag": np.where(np.arange(n) % 6 == 0, "Attrited Customer", "Existing Customer"),
        "Total_Trans_Ct": centers[labels, 0] + rng.normal(0.0, 3.0, n),
        "Total_Trans_Amt": centers[labels, 1] + rng.normal(0.0, 320.0, n),
        "Credit_Limit": rng.uniform(1500.0, 22000.0, n),
    })
    frame.to_csv(path, index=False)
    return path


def test_step1_enhanced_figures_and_kde_peaks(tmp_path, monkeypatch):
    """B1 tạo đủ scatter aspect=equal, phân phối 2×3 và KDE Scott×1 cho cả 2 biến."""
    data_path = _synthetic_bankchurners_csv(tmp_path / "BankChurners_synth.csv")
    monkeypatch.setattr(config, "DATA_CSV", data_path)
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "outputs")
    paths = config.output_paths("diagnostic")
    monkeypatch.setattr(config, "_ACTIVE_OUTPUT_PATHS", paths)

    ctx = b1_pipeline.run({
        "n_init": 1,
        "run_mode": "diagnostic",
        "output_paths": paths,
        "include_preprocessing_diagnostics": True,
    }, NumberStore(official=False))

    figs = ctx["b1_artifacts"]["figures"]
    expected = {
        "eda", "preprocessing", "before_after_equal_scale",
        "before_after_distributions", "kde_peaks_raw", "kde_peaks_standardized",
    }
    assert set(figs) == expected
    assert all(Path(p).is_file() for p in figs.values())

    kde_summary = ctx["b1_artifacts"]["kde_peaks_summary"]
    assert set(kde_summary) == set(config.FEATURES)
    for feat in config.FEATURES:
        assert len(kde_summary[feat]["raw_peaks"]) == len(kde_summary[feat]["std_peaks"])
        assert len(kde_summary[feat]["raw_peaks"]) >= 1

    # Kiểm tra trực tiếp hàm vẽ nhận xét động B1 không hard-code số liệu.
    q_df = pd.read_csv(paths.tables / "data_quality.csv")
    s_df = pd.read_csv(paths.tables / "split_summary.csv")
    e_df = pd.read_csv(paths.tables / "train_eda.csv")
    c_df = pd.read_csv(paths.tables / "correlation.csv")
    sc_df = pd.read_csv(paths.tables / "preprocessing_scale_stats.csv")

    assert "160" in conclusions.render_b1_quality_note(q_df, display_output=False)
    assert "128" in conclusions.render_b1_split_note(s_df, display_output=False)
    assert "Pearson" in conclusions.render_b1_eda_note(e_df, c_df, ctx=ctx, display_output=False)
    assert "Jacobian" in conclusions.render_b1_scalers_note(sc_df, display_output=False)
    ba_note = conclusions.render_b1_before_after_note(ctx, display_output=False)
    assert "KDE" in ba_note and "aspect = 'equal'" in ba_note
    assert "StandardScaler" in conclusions.render_b1_summary_note(ctx, runtime_seconds=0.5, display_output=False)


def test_step2_original_space_covariance_transform_and_fitted_plots(tmp_path, monkeypatch):
    """Transform S @ cov @ S chính xác và vẽ được cả Standardized lẫn Original Space mà không refit."""
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(config, "K_RANGE", range(1, 4))
    monkeypatch.setattr(config, "CV_FOLDS", 3)
    monkeypatch.setattr(config, "K_CHOSEN", 2)
    paths = config.output_paths("diagnostic")
    monkeypatch.setattr(config, "_ACTIVE_OUTPUT_PATHS", paths)

    rng = np.random.default_rng(31)
    X = np.vstack([
        rng.normal([20.0, 1200.0], [3.0, 180.0], size=(45, 2)),
        rng.normal([60.0, 5800.0], [5.0, 420.0], size=(45, 2)),
    ])
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)

    # Kiểm chứng phép biến đổi ngược S @ cov @ S.
    cov_z = np.array([[1.0, 0.5], [0.5, 1.2]], dtype=np.float64)
    mean_z = np.array([0.2, -0.3], dtype=np.float64)
    mean_o, cov_o = b2_figures._transform_component_params(mean_z, cov_z, scaler=scaler)
    S = np.diag(scaler.scale_)
    np.testing.assert_allclose(mean_o, scaler.inverse_transform(mean_z[None, :])[0])
    np.testing.assert_allclose(cov_o, S @ cov_z @ S)

    store = NumberStore(official=False)
    with threadpool_limits(limits=1):
        ctx = b2_pipeline.run({
            "X_train": X,
            "Z_train": Z,
            "scaler": scaler,
            "n_init": 1,
            "run_mode": "diagnostic",
            "output_paths": paths,
            "include_fitted_visualizations": True,
        }, store)

    figs = ctx["b2_artifacts"]["figures"]
    for key in (
        "fitted_k_grid", "fitted_covariance",
        "fitted_k_grid_original", "fitted_covariance_original",
    ):
        assert key in figs and Path(figs[key]).is_file()

    # Không gọi fit khi vẽ lại trên Original Space.
    model = ctx["grid"]["models"][("full", 2)]
    monkeypatch.setattr(model, "fit", lambda *_a, **_kw: pytest.fail("plot không được refit"))
    out_orig = b2_figures.plot_fitted_covariance_comparison(
        Z, ctx["grid"], 2, X_train=X, scaler=scaler, space="original", highlight_cov="full"
    )
    assert Path(out_orig).is_file()

    # Kiểm tra các hàm nhận xét động B2.
    assert "40" not in conclusions.render_b2_grid_cv_note(ctx, display_output=False)  # 12 ứng viên động, không hard-code 40!
    assert "12/12" in conclusions.render_b2_grid_cv_note(ctx, display_output=False)
    mc_note = conclusions.render_b2_multicriteria_note(ctx, display_output=False)
    assert "ICL-MAP" in mc_note and "Global Min" in mc_note
    assert "Original Space" in conclusions.render_b2_fitted_k_grid_note(ctx, display_output=False)
    assert "spherical" in conclusions.render_b2_fitted_covariance_note(ctx, display_output=False)
    assert "Step 3" in conclusions.render_b2_summary_note(ctx, display_output=False)


def test_step3_conclusions_and_self_contained_reports_zip(tmp_path, monkeypatch):
    """Kiểm tra nhận xét động B3, HTML tự chứa base64 và gói nén .zip trên dữ liệu nhỏ."""
    data_path = _synthetic_bankchurners_csv(tmp_path / "BankChurners_b3.csv", n=160)
    monkeypatch.setattr(config, "DATA_CSV", data_path)
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(config, "K_RANGE", range(1, 5))
    monkeypatch.setattr(config, "CV_FOLDS", 3)
    monkeypatch.setattr(config, "K_CHOSEN", 2)
    monkeypatch.setattr(config, "COV_CHOSEN", "full")
    monkeypatch.setattr(config, "N_INIT", 2)
    paths = config.output_paths("diagnostic")
    monkeypatch.setattr(config, "_ACTIVE_OUTPUT_PATHS", paths)

    store = NumberStore(official=False)
    with threadpool_limits(limits=1):
        ctx = b1_pipeline.run({
            "n_init": 2, "run_mode": "diagnostic", "output_paths": paths,
            "include_preprocessing_diagnostics": True,
        }, store)
        ctx["include_fitted_visualizations"] = True
        ctx = b2_pipeline.run(ctx, store)
        ctx = b3_pipeline.run(ctx, store)

    assert "Covariance Collapse" in conclusions.render_b3_degeneracy_note(ctx, display_output=False)
    assert "1e-6" in conclusions.render_b3_tol_ninit_note(ctx, display_output=False)
    assert "restart_id" in conclusions.render_b3_trace_note(ctx, display_output=False)
    assert "K = 2" in conclusions.render_b3_numpy_k2_note(ctx, display_output=False)
    assert "Step 4" in conclusions.render_b3_final_summary_note(ctx, runtime_seconds=0.4, display_output=False)
    synthesis = conclusions.render_overall_synthesis_note(ctx, runtime_info={"total": 1.2}, display_output=False)
    assert "Bước 1" in synthesis and "Bước 2" in synthesis and "Bước 3" in synthesis

    # Lớp 3: Xuất báo cáo HTML tự chứa tổng hợp trực tiếp từ conclusions.py
    metadata = {"run_id": "test_modular_run", "dataset": {"sha256": "0" * 64}, "runtime_seconds": {"total": 1.2}}
    combined_html = conclusions.export_self_contained_html_report(paths.root, ctx, metadata)
    assert combined_html.is_file()
    combined_text = combined_html.read_text(encoding="utf-8")
    assert "data:image/png;base64," in combined_text
    assert "Chương 1" in combined_text and "Chương 2" in combined_text and "Chương 3" in combined_text

    # Tương thích báo cáo từng bước của tools/build_step_reports.py
    reports = build_reports(paths.root, ctx, metadata)
    assert len(reports) == 3
    for report in reports:
        html_text = report.read_text(encoding="utf-8")
        assert "data:image/png;base64," in html_text

    zip_path = conclusions.bundle_outputs_zip(paths.root)
    assert zip_path.is_file() and zip_path.stat().st_size > 1000


def test_only_two_canonical_notebooks_exist_and_pass_3layer_colab_contracts(tmp_path):
    """Chỉ giữ đúng 2 notebook (Local & Colab), sạch AST/SyntaxWarning và tuân thủ 3 lớp độc lập."""
    # 1. Xác nhận notebooks/ chỉ giữ đúng 2 file .ipynb duy nhất.
    actual_ipynbs = sorted(p.name for p in builder.NOTEBOOKS.glob("*.ipynb"))
    assert actual_ipynbs == ["GMM_EM_BankChurners.ipynb", "GMM_EM_BankChurnersColab.ipynb"]

    # 2. Xác nhận generator build() sinh được 2 file sạch trong thư mục tạm.
    tmp_targets = (
        tmp_path / "GMM_EM_BankChurners.ipynb",
        tmp_path / "GMM_EM_BankChurnersColab.ipynb",
    )
    built = builder.build(targets=tmp_targets)
    assert len(built) == 2 and all(p.is_file() for p in built)

    # 3. Kiểm tra chi tiết hợp đồng 3 lớp & Colab trên cả 2 file thật trong notebooks/.
    for path in builder.NOTEBOOK_TARGETS:
        assert path.is_file(), f"Thiếu notebook: {path}"
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)

        code_cells = [cell.source for cell in nb.cells if cell.cell_type == "code"]
        md_cells = [cell.source for cell in nb.cells if cell.cell_type == "markdown"]
        joined_code = "\n".join(code_cells)
        joined_md = "\n".join(md_cells)

        # Kiểm tra không có SyntaxError, SyntaxWarning, %%writefile hay output cũ chưa xóa.
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            assert cell.execution_count is None
            assert cell.outputs == []
            assert "%%writefile" not in cell.source
            with warnings.catch_warnings():
                warnings.simplefilter("error", SyntaxWarning)
                ast.parse(cell.source, filename=f"{path.name}:cell_{idx}")

        # Kiểm tra hợp đồng Cell 0.0 / 0.1 / 0.2 (sklearn 1.10.0, GitHub clone, sync_and_reload).
        assert 'REQUIRED_SKLEARN = "1.10.0"' in code_cells[0]
        assert 'importlib.metadata.version("scikit-learn")' in code_cells[0]
        assert "Restart session" in code_cells[0]
        assert "ep/step-1-and-step-2-cp-141227" in code_cells[1]
        assert "MOUNT_GOOGLE_DRIVE = False" in code_cells[1]
        assert "def reload_modules(" in code_cells[1]
        assert "def sync_and_reload(" in code_cells[1]
        assert "sync_and_reload()" in code_cells[2]

        # Kiểm tra không dùng %load_ext autoreload hay module imp (lỗi trên Python 3.13).
        assert "%load_ext autoreload" not in joined_code
        for source in code_cells:
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(alias.name != "imp" for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    assert node.module != "imp"

        # Kiểm tra 3 lớp độc lập & dừng trước Step 4 (không kéo B4/B5/Appendix hay n_init khác).
        assert "from src.step1_preprocessing import pipeline as b1" in joined_code
        assert "from src.step2_model_selection import pipeline as b2" in joined_code
        assert "from src.step3_training import pipeline as b3" in joined_code
        assert "b1_figures.plot_" in joined_code
        assert "b2_figures.plot_" in joined_code
        assert "b3_figures.plot_" in joined_code
        assert "conclusions.render_" in joined_code
        assert "conclusions.export_self_contained_html_report(" in joined_code
        assert "SUPPORTED_TRACE_SKLEARN" in joined_code
        assert 'RUN_MODE = "diagnostic"' in joined_code
        assert "NumberStore(official=False)" in joined_code
        for forbidden in ("step4_evaluation", "step5_posthoc", "src.appendix", "double_check", "stuck_evidence"):
            assert forbidden not in joined_code

        assert "colab.research.google.com/github/ngoctan1294/gmm-em-bankchurners/blob/ep/step-1-and-step-2-cp-141227/notebooks/GMM_EM_BankChurnersColab.ipynb" in joined_md
        if path == builder.COLAB_NOTEBOOK:
            assert nb.metadata.get("colab", {}).get("name") == path.name

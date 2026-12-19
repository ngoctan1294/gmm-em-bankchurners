"""Kiểm tra hợp đồng artifact/integration B3 trên output tạm, không chạy full pipeline."""
import hashlib
import json

import pandas as pd

import config
from src.step3_training.pipeline import _ninit_diagnostics_status, _write_step3_integration_artifacts


def test_pipeline_records_decision_to_keep_ninit20_without_comparisons():
    """Mọi mode ghi rõ chỉ dùng n_init đã cấu hình, không tự chạy giá trị khác."""
    # STEP 1: Cả diagnostic và fast đều không gọi phép so sánh n_init khác.
    diagnostic = _ninit_diagnostics_status(20, "diagnostic")
    fast = _ninit_diagnostics_status(20, "fast")
    assert diagnostic["status"] == fast["status"] == "not_run"
    assert diagnostic["configured_n_init"] == fast["configured_n_init"] == 20
    assert diagnostic["reason"] == fast["reason"]
    assert "không đánh giá n_init khác" in diagnostic["reason"]


def test_step3_artifact_writer_saves_numeric_tables_and_b2_reference(tmp_path):
    """CSV giữ numeric, JSON ghi mode/status và chỉ hash bảng B2 sẵn có."""
    paths = config.OutputPaths(
        tmp_path / "diagnostic", tmp_path / "diagnostic" / "figures",
        tmp_path / "diagnostic" / "tables", tmp_path / "diagnostic" / "numbers.json",
        tmp_path / "diagnostic" / "run_metadata.json",
    )
    b2_path = paths.tables / "grid_bic.csv"
    b2_path.parent.mkdir(parents=True)
    b2_path.write_text("K,covariance_type,bic\n4,full,3.25\n", encoding="utf-8")
    b2_bytes = b2_path.read_bytes()
    em_tables = {"ll_history": pd.DataFrame({"iteration": [0, 1], "mean_ll": [-3.0, -1.5]})}
    ninit_status = {
        "status": "not_run",
        "reason": "Theo quyết định người dùng: giữ N_INIT=20 và không đánh giá n_init khác",
        "configured_n_init": 20,
        "run_mode": "diagnostic",
    }
    ctx = {"b2_artifacts": {"tables": {"grid_bic.csv": str(b2_path)}}}

    # STEP 1: Artifact writer chỉ đọc file B2 để tham chiếu/hash, không thay bytes.
    written = _write_step3_integration_artifacts(
        paths,
        em_tables,
        {"n_samples": 12, "n_features": 2, "train_sha256": "a" * 64,
         "role": "numpy_em_illustration_k2", "schema_version": 1, "k": 2,
         "n_iter": 1, "converged": True, "stop_reason": "mean_ll_delta_below_tol",
         "reg_covar": 1e-5, "tol": 1e-3, "max_iter": 300},
        ninit_status,
        ctx,
        "diagnostic",
        {"final_clusters": "figure.png"},
    )

    # STEP 2: CSV/JSON phản ánh output mode; B2 path được trỏ tới chứ không copy/refit.
    assert pd.read_csv(written["em_k2_ll_history"]).iloc[-1]["mean_ll"] == -1.5
    metadata = json.loads((paths.root / "step3_integration_metadata.json").read_text(encoding="utf-8"))
    assert metadata["official"] is False
    assert metadata["n_init_diagnostics"]["status"] == "not_run"
    assert metadata["n_init_diagnostics"]["configured_n_init"] == 20
    assert metadata["b2_grid_reference"]["sha256"] == hashlib.sha256(b2_bytes).hexdigest()
    assert metadata["figures"]["final_clusters"] == "figure.png"
    assert b2_path.read_bytes() == b2_bytes

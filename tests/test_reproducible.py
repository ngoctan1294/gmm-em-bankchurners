"""Chạy pipeline hai lần → numbers.json giống hệt; n_init gấp đôi không đổi LL và nhãn."""
import json

import numpy as np
import pytest
import matplotlib.pyplot as plt

import config
import run_all
from run_all import _resolve_mode
from src.shared.numbers import NumberStore, fmt_vn
from src.shared.style import save_fig


@pytest.mark.skip(reason="chưa cài đặt")
def test_same_numbers():
    pass


def test_ninit_enough():
    """Gate báo tính nhất quán theo metrics, không mặc định n_init=20 luôn đủ."""
    from src.step3_training.ninit_check import _consistency_gate

    # STEP 1: Chỉ khi cả bốn điều kiện đều đạt mới ghi consistent theo tiêu chí định trước.
    supported = _consistency_gate(
        baseline_converged=True,
        expanded_converged=True,
        mean_ll_delta=5e-7,
        ari=1.0,
        parameters_close=True,
    )
    assert supported["criteria_met"] is True
    assert supported["status"] == "consistent"

    # STEP 2: Một tiêu chí không đạt phải báo not_supported, không ép test thành pass.
    unsupported = _consistency_gate(
        baseline_converged=True,
        expanded_converged=True,
        mean_ll_delta=2e-6,
        ari=0.99,
        parameters_close=False,
    )
    assert unsupported["criteria_met"] is False
    assert unsupported["status"] == "not_supported"


def test_fmt_vn_uses_vietnamese_number_format():
    """Số nguyên, số âm, NumPy scalar và precision dùng đúng display convention."""
    assert fmt_vn(19956.93) == "19.956,9"
    assert fmt_vn(-1234.5, dec=2) == "−1.234,50"
    assert fmt_vn(np.int64(1200), dec=0) == "1.200"
    assert fmt_vn(np.float64(12.345), dec=2) == "12,35"


def test_number_store_saves_strict_schema_and_null_reason(tmp_path):
    """JSON giữ numeric value, display và null reason theo schema đã chốt."""
    store = NumberStore(official=False)
    store.put("bic.full.k2", np.float64(1234.56), dec=2, slides=[17])
    store.put("fisher.pair.a_b", None, slides=[29], reason="Một nhóm không có mẫu")
    path = tmp_path / "nested" / "numbers.json"
    store.save(path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload) == {"official", "numbers"}
    assert payload["official"] is False
    assert payload["numbers"]["bic.full.k2"] == {
        "value": 1234.56, "display": "1.234,56", "slides": [17]
    }
    assert payload["numbers"]["fisher.pair.a_b"] == {
        "value": None, "display": "NA", "slides": [29], "reason": "Một nhóm không có mẫu"
    }
    assert store.get("fisher.pair.a_b") is None
    assert "NaN" not in path.read_text(encoding="utf-8")
    assert "Infinity" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), True, np.bool_(False)])
def test_number_store_rejects_nonfinite_and_boolean_values(value):
    """NaN/Infinity/bool không được ghi thành JSON number hoặc số slide."""
    store = NumberStore()
    with pytest.raises((TypeError, ValueError)):
        store.put("invalid", value)


def test_number_store_requires_reason_for_null_and_rejects_conflicts():
    """Null phải giải thích được; key đã ghi không được ghi giá trị khác."""
    store = NumberStore()
    with pytest.raises(ValueError, match="reason"):
        store.put("metric.na", None)
    store.put("metric.value", 1.25)
    with pytest.raises(ValueError, match="đã có giá trị"):
        store.put("metric.value", 2.5)


def test_fmt_vn_rejects_invalid_precision_and_nonfinite():
    """Formatter từ chối precision sai và giá trị không hữu hạn."""
    with pytest.raises(ValueError, match="dec"):
        fmt_vn(1.0, dec=-1)
    with pytest.raises(ValueError, match="hữu hạn"):
        fmt_vn(float("nan"))


def test_output_paths_keep_official_and_isolate_nonofficial_modes():
    """Official giữ path ZIP; fast/diagnostic/partial có root riêng."""
    official = config.output_paths("official")
    assert official.root == config.OUT_DIR
    assert official.figures == config.FIG_DIR
    assert official.tables == config.TABLE_DIR
    assert official.numbers_json == config.NUMBERS_JSON
    assert official.metadata_json == config.OUT_DIR / "run_metadata.json"

    nonofficial = [config.output_paths(mode) for mode in ("fast", "diagnostic", "partial")]
    assert len({paths.root for paths in nonofficial}) == 3
    for mode, paths in zip(("fast", "diagnostic", "partial"), nonofficial):
        assert paths.root == config.OUT_DIR / mode
        assert paths.figures == paths.root / "figures"
        assert paths.tables == paths.root / "tables"
        assert paths.numbers_json == paths.root / "numbers.json"
        assert paths.metadata_json == paths.root / "run_metadata.json"


def test_active_output_mode_routes_figures(tmp_path, monkeypatch):
    """style.save_fig lấy figures path từ mode active, không đụng official."""
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "outputs")
    config.activate_output_mode("fast")
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    try:
        saved_path = save_fig(fig, 3, "mode_route")
        assert saved_path == tmp_path / "outputs" / "fast" / "figures" / "s03_mode_route.png"
        assert saved_path.exists()
        assert not (tmp_path / "outputs" / "figures" / "s03_mode_route.png").exists()
    finally:
        config.activate_output_mode("official")


@pytest.mark.parametrize("fast,mode,expected", [
    (False, None, "official"),
    (True, None, "fast"),
    (False, "diagnostic", "diagnostic"),
    (False, "partial", "partial"),
])
def test_run_mode_resolution(fast, mode, expected):
    """--fast vẫn là alias cho fast và các mode tách biệt được nhận diện."""
    assert _resolve_mode(fast, mode) == expected


def test_run_mode_rejects_conflicting_or_unknown_values():
    """Không cho dùng đồng thời alias và mode hoặc mode ngoài danh sách."""
    with pytest.raises(ValueError, match="đồng thời"):
        _resolve_mode(True, "fast")
    with pytest.raises(ValueError, match="mode"):
        _resolve_mode(False, "unknown")


def test_fast_mode_keeps_n_init_at_configured_value(tmp_path, monkeypatch):
    """Fast chỉ tách output; số khởi tạo GMM vẫn dùng N_INIT=20."""
    import sys
    from types import SimpleNamespace

    original_active_paths = config._ACTIVE_OUTPUT_PATHS
    monkeypatch.setattr(config, "_ACTIVE_OUTPUT_PATHS", original_active_paths)
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(config, "N_INIT", 20)
    monkeypatch.setattr(config, "FAST_N_INIT", 10)
    observed = {}

    def capture_initial_context(ctx, store):
        """Ghi nhận context trước pipeline để test mode mà không chạy model."""
        observed["n_init"] = ctx["n_init"]
        observed["mode"] = ctx["run_mode"]
        return ctx

    # STEP 1: Pipeline giả chỉ thu context; không chạy các bước hoặc fit estimator.
    monkeypatch.setattr(run_all, "PIPELINE", (SimpleNamespace(run=capture_initial_context),))
    monkeypatch.setattr(sys, "argv", ["run_all.py", "--fast"])
    run_all.main()

    # STEP 2: Alias cũ không được kéo fast mode về 10; output vẫn được route riêng.
    assert observed == {"n_init": 20, "mode": "fast"}
    assert (tmp_path / "outputs" / "fast" / "numbers.json").is_file()


def test_output_mode_validation_and_active_lookup():
    """Mode sai bị từ chối và output_paths() tra mode active."""
    with pytest.raises(ValueError, match="mode"):
        config.output_paths("unknown")
    with pytest.raises(ValueError, match="mode"):
        config.activate_output_mode("unknown")
    try:
        active_paths = config.activate_output_mode("diagnostic")
        assert config.output_paths() == active_paths
    finally:
        config.activate_output_mode("official")


def test_official_gate_blocks_until_all_decisions_are_approved(monkeypatch):
    """Official gate đòi split, scaler và model đều được duyệt rõ ràng."""
    monkeypatch.setattr(config, "OFFICIAL_GATES", {"split": True, "scaler": False, "model": True})
    with pytest.raises(RuntimeError, match="scaler"):
        config.require_official_gates()
    monkeypatch.setattr(config, "OFFICIAL_GATES", {"split": True, "scaler": True, "model": True})
    config.require_official_gates()


def test_run_all_official_gate_runs_before_creating_stage(tmp_path, monkeypatch):
    """Runner từ chối official trước khi tạo staging nếu còn gate pending."""
    import sys

    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(config, "OFFICIAL_GATES", {"split": False, "scaler": False, "model": False})
    monkeypatch.setattr(sys, "argv", ["run_all.py", "--mode", "official"])
    with pytest.raises(SystemExit) as error:
        run_all.main()
    assert error.value.code == 2
    assert not (tmp_path / "outputs" / ".staging").exists()


def test_official_staging_paths_are_isolated_and_validated(tmp_path, monkeypatch):
    """Official staging nằm dưới outputs/.staging và cần run id an toàn."""
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "outputs")
    try:
        paths = config.activate_output_mode("official", staging=True, run_id="case_01")
        assert paths.root == tmp_path / "outputs" / ".staging" / "case_01"
        assert config.output_paths().root == paths.root
        with pytest.raises(ValueError, match="run_id"):
            config.activate_output_mode("official", staging=True, run_id="../unsafe")
    finally:
        config.activate_output_mode("official")


def test_build_run_metadata_is_deterministic_and_hashes_split_only():
    """Metadata có run id ổn định, hash index nhưng không lưu index từng dòng."""
    ctx = {
        "n_init": 20,
        "idx_train": np.array([0, 3, 7], dtype=np.int64),
        "idx_test": np.array([1, 2], dtype=np.int64),
    }
    first = run_all.build_run_metadata(ctx, "diagnostic")
    second = run_all.build_run_metadata(ctx, "diagnostic")
    assert first["run_id"] == second["run_id"]
    assert len(first["run_id"]) == 64
    assert first["dataset"]["sha256"] == second["dataset"]["sha256"]
    assert first["split"]["train"]["count"] == 3
    assert len(first["split"]["train"]["sha256"]) == 64
    assert "idx_train" not in first and "idx_test" not in first
    assert not any("timestamp" in key.lower() for key in first)
    assert first["mode"] == "diagnostic"


def test_config_snapshot_records_b1_scaler_and_kde_parameters():
    """Provenance lưu scaler và các hằng số KDE dùng để tái tạo artifacts B1."""
    snapshot = run_all._config_snapshot()

    # STEP 1: Những hằng số B1 được duyệt phải nằm trong config snapshot JSON-safe.
    assert snapshot["SCALER_CHOSEN"] == config.SCALER_CHOSEN == "standard"
    assert snapshot["KDE_GRID_SIZE"] == config.KDE_GRID_SIZE
    assert snapshot["KDE_BW_FACTORS"] == list(config.KDE_BW_FACTORS)
    assert snapshot["KDE_PROMINENCE_FRACTIONS"] == list(config.KDE_PROMINENCE_FRACTIONS)
    assert snapshot["KDE_GRID_BANDWIDTHS"] == config.KDE_GRID_BANDWIDTHS


def test_metadata_writer_creates_artifact_manifest(tmp_path):
    """Metadata được ghi riêng và liệt kê artifact theo hash nội dung."""
    root = tmp_path / "diagnostic"
    paths = config.OutputPaths(
        root, root / "figures", root / "tables", root / "numbers.json", root / "run_metadata.json"
    )
    paths.figures.mkdir(parents=True)
    paths.numbers_json.write_text('{"official": false, "numbers": {}}', encoding="utf-8")
    figure = paths.figures / "s03_preview.png"
    figure.write_bytes(b"synthetic figure bytes")

    metadata = run_all.write_run_metadata({"n_init": 10}, paths, "fast")
    loaded = json.loads(paths.metadata_json.read_text(encoding="utf-8"))
    assert loaded["run_id"] == metadata["run_id"]
    assert loaded["status"] == "complete"
    assert {artifact["path"] for artifact in loaded["artifacts"]} == {
        "figures/s03_preview.png", "numbers.json"
    }
    assert all(len(artifact["sha256"]) == 64 for artifact in loaded["artifacts"])


def test_publish_staging_is_success_only_and_rolls_back_on_failure(tmp_path, monkeypatch):
    """Staged artifacts publish together; lỗi khi publish phục hồi official cũ."""
    output_root = tmp_path / "outputs"
    monkeypatch.setattr(config, "OUT_DIR", output_root)
    staging_root = output_root / ".staging" / "attempt1"
    staging = config.OutputPaths(
        staging_root, staging_root / "figures", staging_root / "tables",
        staging_root / "numbers.json", staging_root / "run_metadata.json"
    )
    official = config.OutputPaths(
        output_root, output_root / "figures", output_root / "tables",
        output_root / "numbers.json", output_root / "run_metadata.json"
    )
    staging.figures.mkdir(parents=True)
    staging.numbers_json.write_text("new numbers", encoding="utf-8")
    (staging.figures / "s03.png").write_text("new figure", encoding="utf-8")
    staging.metadata_json.write_text("new manifest", encoding="utf-8")
    official.figures.mkdir(parents=True)
    official.numbers_json.write_text("old numbers", encoding="utf-8")
    (official.figures / "s03.png").write_text("old figure", encoding="utf-8")
    original_write = run_all._atomic_write_bytes

    def fail_on_manifest(path, content):
        if path == official.metadata_json:
            raise OSError("simulated publish failure")
        return original_write(path, content)

    monkeypatch.setattr(run_all, "_atomic_write_bytes", fail_on_manifest)
    with pytest.raises(OSError, match="simulated"):
        run_all.publish_staged_outputs(staging, official)
    assert official.numbers_json.read_text(encoding="utf-8") == "old numbers"
    assert (official.figures / "s03.png").read_text(encoding="utf-8") == "old figure"
    assert not official.metadata_json.exists()

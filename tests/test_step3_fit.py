"""Kiểm chứng Step 3/3A bằng dữ liệu tổng hợp, không dùng Test của dự án."""
import json
import numpy as np
import pytest
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import config
import src.step3_training.fit as fit_module
from src.step3_training.fit import fit_final, fit_final_with_trace
from src.step3_training.pipeline import run


def _observations():
    """Tạo hai cụm tách biệt, bất đối xứng để kiểm tra fit và thứ tự mean Amt."""
    rng = np.random.default_rng(203)
    first = rng.multivariate_normal([15.0, 700.0], [[7.0, 3.0], [3.0, 90.0]], size=90)
    second = rng.multivariate_normal([45.0, 4200.0], [[10.0, -4.0], [-4.0, 180.0]], size=90)
    return np.vstack([first, second])


def test_fit_final_uses_approved_configuration_and_returns_stable_order(monkeypatch):
    """Estimator lấy config, giữ tham số hữu hạn và trả permutation không mutate."""
    monkeypatch.setattr(config, "K_CHOSEN", 2)
    monkeypatch.setattr(config, "COV_CHOSEN", "full")
    monkeypatch.setattr(config, "MAX_ITER", 150)
    Z = StandardScaler().fit_transform(_observations())

    # STEP 1: Fit chỉ trên ma trận Train tổng hợp với init nhỏ để test nhanh và tái lập.
    with threadpool_limits(limits=1):
        model, order = fit_final(Z, n_init=1)

    # STEP 2: Xác nhận config thực dùng, tham số học và mapping component hiển thị.
    assert model.n_components == config.K_CHOSEN
    assert model.covariance_type == config.COV_CHOSEN
    assert model.n_init == 1
    assert model.init_params == config.INIT_PARAMS
    assert model.reg_covar == config.REG_COVAR
    assert model.tol == config.TOL
    assert model.max_iter == config.MAX_ITER
    assert model.random_state == config.SEED
    np.testing.assert_array_equal(order, np.argsort(model.means_[:, 1], kind="stable"))
    np.testing.assert_array_equal(np.sort(order), np.arange(config.K_CHOSEN))
    assert np.isfinite(model.score(Z))
    assert np.isfinite(model.lower_bound_)
    np.testing.assert_allclose(model.weights_.sum(), 1.0, rtol=1e-10, atol=1e-12)
    assert all(np.linalg.eigvalsh(cov).min() > 0.0 for cov in model.covariances_)


def test_fit_final_with_trace_captures_only_verified_winner(monkeypatch):
    """Trace chứa Init và đúng từng post-M-step của winner sklearn."""
    monkeypatch.setattr(config, "K_CHOSEN", 2)
    monkeypatch.setattr(config, "COV_CHOSEN", "full")
    monkeypatch.setattr(config, "MAX_ITER", 150)
    Z = StandardScaler().fit_transform(_observations())

    with threadpool_limits(limits=1):
        model, order, trace = fit_final_with_trace(Z, n_init=2)

    assert trace["winning_restart_verified"] is True
    assert trace["sklearn_version"] == "1.10.0"
    assert len(trace["restart_summaries"]) == 2
    assert trace["n_iter"] == model.n_iter_
    assert trace["converged"] is model.converged_
    assert len(trace["snapshots"]) == model.n_iter_ + 1
    assert trace["snapshots"][0]["phase"] == "init"
    assert [row["iteration"] for row in trace["snapshots"]] == list(range(model.n_iter_ + 1))
    assert all(row["phase"] == "post_m_step" for row in trace["snapshots"][1:])
    assert all(row["weights"].shape == (2,) for row in trace["snapshots"])
    assert all(row["means"].shape == (2, 2) for row in trace["snapshots"])
    assert all(row["covariances"].shape == (2, 2, 2) for row in trace["snapshots"])
    assert all(row["sample_gamma"].shape == (10, 2) for row in trace["snapshots"])
    np.testing.assert_allclose(trace["snapshots"][-1]["mean_ll"], model.score(Z), rtol=1e-8, atol=1e-10)
    np.testing.assert_array_equal(order, np.argsort(model.means_[:, 1], kind="stable"))


def test_fit_final_with_trace_rejects_unverified_sklearn_version(monkeypatch):
    """Version khác pin bị chặn trước khi chạm private hooks."""
    monkeypatch.setattr(fit_module.sklearn, "__version__", "9.9.9")
    with pytest.raises(RuntimeError, match="cần scikit-learn==1.10.0"):
        fit_final_with_trace(np.ones((8, 2)), n_init=1)


@pytest.mark.parametrize(
    ("Z_train", "n_init", "error", "message"),
    [
        (np.ones(4), 1, ValueError, "hai chiều"),
        (np.ones((4, 1)), 1, ValueError, "D=2"),
        (np.array([[0.0, 1.0], [1.0, np.nan], [2.0, 3.0], [3.0, 4.0]]), 1,
         ValueError, "hữu hạn"),
        (np.ones((8, 2)), 0, ValueError, "số nguyên dương"),
        (np.ones((8, 2)), True, ValueError, "số nguyên dương"),
    ],
)
def test_fit_final_rejects_invalid_inputs(monkeypatch, Z_train, n_init, error, message):
    """Input shape, finite values và n_init sai bị chặn trước khi tạo estimator."""
    monkeypatch.setattr(config, "K_CHOSEN", 2)
    with pytest.raises(error, match=message):
        fit_final(Z_train, n_init)


def test_pipeline_fits_and_checks_same_run_b2_cache(monkeypatch, tmp_path):
    """B3 refit phải khớp model B2 cache cùng config, Train và n_init."""
    monkeypatch.setattr(config, "K_CHOSEN", 2)
    monkeypatch.setattr(config, "COV_CHOSEN", "full")
    monkeypatch.setattr(config, "MAX_ITER", 150)
    X = _observations()
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    paths = config.OutputPaths(
        tmp_path / "diagnostic", tmp_path / "diagnostic" / "figures",
        tmp_path / "diagnostic" / "tables", tmp_path / "diagnostic" / "numbers.json",
        tmp_path / "diagnostic" / "run_metadata.json",
    )
    monkeypatch.setattr(config, "_ACTIVE_OUTPUT_PATHS", paths)
    b2_grid_reference = paths.tables / "grid_bic.csv"
    b2_grid_reference.parent.mkdir(parents=True)
    b2_grid_reference.write_text("K,covariance_type,bic\n2,full,1.0\n", encoding="utf-8")
    with threadpool_limits(limits=1):
        cached_model, _ = fit_final(Z, n_init=1)
        input_ctx = {
            "Z_train": Z,
            "n_init": 1,
            "scaler": scaler,
            "grid": {"models": {("full", 2): cached_model}},
            "b2_artifacts": {"tables": {"grid_bic.csv": str(b2_grid_reference)}},
            "k_choice": {"k": 2, "covariance_type": "full", "status": "approved"},
            "run_mode": "diagnostic",
            "output_paths": paths,
            "sentinel": "preserved",
        }
        output_ctx = run(input_ctx, store=None)

    # STEP 1: Pipeline thêm đúng model/order và giữ mọi key đã có trong ctx.
    assert output_ctx is not input_ctx
    assert output_ctx["sentinel"] == "preserved"
    assert output_ctx["model"] is not cached_model
    np.testing.assert_array_equal(output_ctx["order"], np.argsort(output_ctx["model"].means_[:, 1], kind="stable"))
    assert output_ctx["diagnostics"]["trace"]["winning_restart_verified"] is True
    assert output_ctx["diagnostics"]["summary"]["n_samples"] == len(Z)
    assert len(output_ctx["diagnostics"]["tol_comparison"]) == 2
    assert output_ctx["em_trace"]["role"] == "numpy_em_illustration_k2"
    assert output_ctx["n_init_diagnostics"]["status"] == "not_run"
    assert output_ctx["b3_artifacts"]["tables"]["b2_grid_reference"] == str(b2_grid_reference)
    assert Path(output_ctx["b3_artifacts"]["tables"]["em_k2_ll_history"]).is_file()
    integration_metadata = json.loads(
        Path(output_ctx["b3_artifacts"]["tables"]["integration_metadata"]).read_text(encoding="utf-8")
    )
    assert integration_metadata["b2_grid_reference"]["status"] == "referenced"
    assert integration_metadata["official"] is False
    assert output_ctx["b3_artifacts"]["figures"]["em_snapshots"]["selected_iterations"] == [0, 1, 2]
    for artifact in output_ctx["diagnostics"]["artifact_paths"].values():
        if isinstance(artifact, dict):
            continue
        assert Path(artifact).is_file()

    # STEP 2: Nghiệm sai không được âm thầm chấp nhận hoặc thay bằng cache.
    broken_model, _ = fit_final(Z, n_init=1)
    broken_model.means_[0, 0] += 0.5
    bad_ctx = dict(input_ctx)
    bad_ctx["grid"] = {"models": {("full", 2): broken_model}}
    with threadpool_limits(limits=1), pytest.raises(
        RuntimeError, match="Actual mean LL B3 lệch model B2|khớp model cache B2"
    ):
        run(bad_ctx, store=None)

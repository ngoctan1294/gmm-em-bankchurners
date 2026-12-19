"""Kiểm chứng các gate và bảng độ nhạy n_init trên fixture tổng hợp."""
import numpy as np
import pytest

import config
import src.step3_training.ninit_check as ninit_check


def _observations():
    """Tạo hai nhóm 2D hữu hạn, covariance không suy biến."""
    rng = np.random.default_rng(404)
    left = rng.multivariate_normal([-1.0, -0.8], [[0.7, 0.15], [0.15, 0.6]], size=50)
    right = rng.multivariate_normal([1.0, 0.9], [[0.6, -0.1], [-0.1, 0.8]], size=50)
    return np.vstack([left, right])


def test_double_check_reports_metrics_and_does_not_force_sufficiency(monkeypatch):
    """20/40 gate dùng cùng cấu hình và trả kết luận theo metrics quan sát."""
    monkeypatch.setattr(config, "K_CHOSEN", 2)
    monkeypatch.setattr(config, "COV_CHOSEN", "full")
    monkeypatch.setattr(config, "N_INIT", 2)
    monkeypatch.setattr(config, "MAX_ITER", 100)
    result = ninit_check.double_check(_observations(), n_init=2)

    # STEP 1: Không khóa outcome thành true; chỉ kiểm tra output tái hiện được.
    runs = result["runs"]
    comparison = result["comparison"]
    assert runs["n_init"].tolist() == [2, 4]
    assert runs["seed"].tolist() == [config.SEED, config.SEED]
    assert runs["init_params"].tolist() == [config.INIT_PARAMS, config.INIT_PARAMS]
    assert runs["actual_mean_ll"].map(np.isfinite).all()
    assert comparison["status"] in ("consistent", "not_supported")
    assert comparison["criteria_met"] == all(comparison["criteria"].values())
    assert "mean_ll_delta_40_minus_20" in comparison
    assert "ari_20_vs_40" in comparison


def test_stuck_evidence_builds_restart_seed_and_one_factor_tables(monkeypatch):
    """Fixture lưới nhỏ kiểm tra layout, pairwise ARI và reuse baseline sensitivity."""
    monkeypatch.setattr(config, "K_CHOSEN", 2)
    monkeypatch.setattr(config, "COV_CHOSEN", "full")
    monkeypatch.setattr(config, "N_INIT", 2)
    monkeypatch.setattr(config, "MAX_ITER", 60)
    monkeypatch.setattr(ninit_check, "STUCK_N_INITS", (1, 2))
    monkeypatch.setattr(ninit_check, "STUCK_SEEDS", (42, 43))
    monkeypatch.setattr(ninit_check, "INIT_STRATEGIES", ("kmeans", "random"))
    monkeypatch.setattr(ninit_check, "SENSITIVITY_N_INIT", 2)
    monkeypatch.setattr(ninit_check, "SENSITIVITY_SEED", 42)
    monkeypatch.setattr(ninit_check, "SENSITIVITY_REG_VALUES", (1e-6, config.REG_COVAR, 1e-4))
    monkeypatch.setattr(ninit_check, "SENSITIVITY_TOL_VALUES", (config.TOL, 1e-6))
    monkeypatch.setattr(ninit_check, "SENSITIVITY_MAX_ITER_VALUES", (20, config.MAX_ITER, 40))

    result = ninit_check.stuck_evidence(_observations())

    # STEP 1: Seed × n_init × init matrix và pairwise stability có số hàng dự kiến.
    assert len(result["runs"]) == 2 * 2 * 2
    assert len(result["pairwise_ari"]) == 2 * 2
    assert set(result["runs"]["init_params"]) == {"kmeans", "random"}
    assert set(result["runs"]["seed"]) == {42, 43}
    assert result["runs"]["runtime_seconds"].map(np.isfinite).all()
    assert result["pairwise_ari"]["ari"].between(-1.0, 1.0).all()

    # STEP 2: One-factor table có đúng các mức và không thay nhiều tham số cùng lúc.
    sensitivity = result["hyperparameter_sensitivity"]
    assert len(sensitivity) == 3 + 2 + 3
    assert set(sensitivity["factor"]) == {"reg_covar", "tol", "max_iter"}
    assert sensitivity["baseline_reused"].sum() == 3
    assert sensitivity["actual_mean_ll"].map(np.isfinite).all()
    assert result["metadata"]["train_shape"] == [100, 2]


@pytest.mark.parametrize(
    ("Z", "n_init", "error", "message"),
    [
        (np.ones(20), 2, ValueError, "shape"),
        (np.ones((20, 1)), 2, ValueError, "shape"),
        (np.full((20, 2), np.nan), 2, ValueError, "hữu hạn"),
        (np.ones((20, 2)), 1, ValueError, "n_init=config.N_INIT"),
    ],
)
def test_double_check_rejects_bad_input_or_nonofficial_ninit(monkeypatch, Z, n_init, error, message):
    """Gate không nhận dữ liệu hỏng hoặc n_init khác config chính thức."""
    monkeypatch.setattr(config, "K_CHOSEN", 2)
    monkeypatch.setattr(config, "N_INIT", 2)
    with pytest.raises(error, match=message):
        ninit_check.double_check(Z, n_init)

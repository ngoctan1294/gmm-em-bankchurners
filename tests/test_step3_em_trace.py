"""Kiểm chứng bảng minh họa NumPy EM K=2 trên ma trận Train tổng hợp."""
import numpy as np
import pytest

import config
from src.step3_training.em_trace import export_tables, trace


def _observations():
    """Tạo hai nhóm 2D có covariance dương, theo cùng schema feature của dự án."""
    rng = np.random.default_rng(303)
    left = rng.multivariate_normal([-0.9, -0.8], [[0.55, 0.12], [0.12, 0.7]], size=60)
    right = rng.multivariate_normal([0.9, 0.8], [[0.7, -0.1], [-0.1, 0.6]], size=60)
    return np.vstack([left, right])


def test_trace_uses_fixed_init_full_train_and_deterministic_ten_rows():
    """Init đúng contract, E/M-step dùng N dòng và mười sample id tái lập."""
    Z = _observations()

    # STEP 1: Giới hạn vòng để test nhanh; sample selection phải lặp lại theo seed config.
    first = trace(Z, n_iter=30)
    second = trace(Z, n_iter=30)

    # STEP 2: Kiểm tra K, Init, reg/tol, row ids và số vòng thực tế.
    assert first["role"] == "numpy_em_illustration_k2"
    assert first["n_samples"] == len(Z)
    assert first["n_features"] == 2
    assert first["k"] == 2
    assert first["reg_covar"] == config.REG_COVAR
    assert first["tol"] == config.TOL
    assert 1 <= first["n_iter"] <= 30
    assert first["n_iter"] == len(first["snapshots"]) - 1
    np.testing.assert_array_equal(first["selected_sample_ids"], second["selected_sample_ids"])
    np.testing.assert_allclose(first["snapshots"][-1]["means"], second["snapshots"][-1]["means"])
    np.testing.assert_array_equal(first["snapshots"][0]["weights"], [0.5, 0.5])
    np.testing.assert_array_equal(first["snapshots"][0]["means"], [[-1.0, -1.0], [1.0, 1.0]])
    np.testing.assert_array_equal(first["snapshots"][0]["covariances"], np.repeat(np.eye(2)[None], 2, axis=0))

    # STEP 3: Full posterior row sums, LL timing and positive-definite snapshots.
    assert first["snapshots"][0]["phase"] == "init"
    assert first["snapshots"][0]["delta_mean_ll"] is None
    for snapshot in first["snapshots"]:
        assert snapshot["sample_gamma"].shape == (10, 2)
        np.testing.assert_allclose(snapshot["sample_gamma"].sum(axis=1), 1.0, atol=1e-12)
        assert np.isfinite(snapshot["mean_ll"])
        assert np.isclose(snapshot["total_ll"], snapshot["mean_ll"] * len(Z))
        for covariance in snapshot["covariances"]:
            assert np.linalg.eigvalsh(covariance).min() > 0.0
    assert sum(row["Nk"] for row in first["m_step_1"]) == pytest.approx(len(Z))


def test_export_tables_contains_full_n_first_m_step_and_sample_e_step():
    """Worksheet tables have correct row counts and formula-consistent values."""
    Z = _observations()
    result = trace(Z, n_iter=25)
    tables = export_tables(result)

    # STEP 1: Table schema separates Init, E sample, full-N M-step and LL trajectory.
    assert set(tables) == {
        "init_parameters", "e_step_sample_1", "m_step_1", "ll_history", "final_parameters"
    }
    assert len(tables["init_parameters"]) == len(tables["final_parameters"]) == 2
    assert len(tables["e_step_sample_1"]) == 10
    assert len(tables["m_step_1"]) == 2
    assert len(tables["ll_history"]) == result["n_iter"] + 1
    assert set(tables["e_step_sample_1"]["sample_idx"]) == set(result["selected_sample_ids"].tolist())

    # STEP 2: M-step sufficients describe all N rows and weights sum to one.
    m_step = tables["m_step_1"]
    assert (m_step["N"] == len(Z)).all()
    assert m_step["Nk"].sum() == pytest.approx(len(Z), rel=1e-12)
    assert m_step["new_weight"].sum() == pytest.approx(1.0, abs=1e-12)
    assert (m_step["map_count_after_e_step_1"].sum() == len(Z))
    for row in tables["e_step_sample_1"].itertuples():
        assert row.sum_gamma == pytest.approx(1.0, abs=1e-12)
        assert np.isfinite([row.log_gaussian_1, row.log_gaussian_2, row.log_mixture]).all()

    # STEP 3: LL table explicitly labels Init and the first post-M-step state.
    ll = tables["ll_history"]
    assert ll.iloc[0]["phase"] == "init"
    assert ll.iloc[0]["iteration"] == 0
    assert ll.iloc[1]["phase"] == "post_m_step"
    assert ll.iloc[1]["iteration"] == 1
    assert ll.iloc[-1]["mean_ll"] == pytest.approx(result["snapshots"][-1]["mean_ll"])


@pytest.mark.parametrize(
    ("Z", "n_iter", "error", "message"),
    [
        (np.ones(20), 10, ValueError, "shape"),
        (np.ones((12, 1)), 10, ValueError, "shape"),
        (np.full((12, 2), np.inf), 10, ValueError, "hữu hạn"),
        (np.ones((9, 2)), 10, ValueError, "ít nhất 10"),
        (np.ones((12, 2)), True, TypeError, "số nguyên"),
        (np.ones((12, 2)), 0, ValueError, "n_iter phải nằm"),
        (np.ones((12, 2)), config.MAX_ITER + 1, ValueError, "n_iter phải nằm"),
    ],
)
def test_trace_rejects_invalid_input_and_iteration_cap(Z, n_iter, error, message):
    """Input hỏng hoặc cap vượt MAX_ITER bị báo trước khi chạy EM."""
    with pytest.raises(error, match=message):
        trace(Z, n_iter)


def test_export_tables_rejects_incomplete_trace():
    """Không xuất bảng khi thiếu snapshot hoặc bảng tính vòng đầu."""
    with pytest.raises(TypeError, match="trace_result phải là dict"):
        export_tables(None)
    with pytest.raises(ValueError, match="snapshots phải gồm"):
        export_tables({"n_iter": 0, "snapshots": []})

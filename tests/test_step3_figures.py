"""Kiểm tra hình B3 dùng đúng trace và không fit model bên trong hàm vẽ."""
import numpy as np
import pytest

import config
from src.shared import style
from src.step3_training.figures import plot_clusters, plot_em_snapshots, plot_ll_curve
from src.shared.models import make_gmm


def _plot_paths(tmp_path, monkeypatch):
    """Chuyển style.save_fig tới output diagnostic tạm của test."""
    paths = config.OutputPaths(
        tmp_path, tmp_path / "figures", tmp_path / "tables",
        tmp_path / "numbers.json", tmp_path / "run_metadata.json",
    )
    monkeypatch.setattr(config, "_ACTIVE_OUTPUT_PATHS", paths)
    return paths


def _trace(covariance_type="full"):
    """Tạo trace winning tối giản có posterior nhất quán cho mười mẫu cố định."""
    sample_ids = np.arange(10, dtype=np.int64)
    sample_xy = np.column_stack((np.linspace(-2, 2, 10), np.linspace(2, -2, 10)))
    gamma = np.tile(np.array([[0.8, 0.2]], dtype=np.float64), (10, 1))
    snapshots = []
    for iteration in range(3):
        mean_shift = 0.1 * iteration
        means = np.array([[-1.0 + mean_shift, -0.7], [1.0 - mean_shift, 0.8]])
        if covariance_type == "full":
            covariances = np.repeat(np.array([[[0.5, 0.1], [0.1, 0.4]]]), 2, axis=0)
        elif covariance_type == "tied":
            covariances = np.array([[0.5, 0.1], [0.1, 0.4]])
        elif covariance_type == "diag":
            covariances = np.repeat(np.array([[0.5, 0.4]]), 2, axis=0)
        else:
            covariances = np.array([0.5, 0.4])
        snapshots.append({
            "iteration": iteration,
            "phase": "init" if iteration == 0 else "post_m_step",
            "means": means,
            "covariances": covariances,
            "weights": np.array([0.5, 0.5]),
            "mean_ll": -3.0 + iteration,
            "sklearn_lower_bound": -3.1 + iteration if iteration < 2 else None,
            "sample_gamma": gamma.copy(),
            "sample_labels": np.zeros(10, dtype=np.int64),
            "selected_sample_ids": sample_ids.copy(),
        })
    return {
        "winning_restart_verified": True,
        "restart_id": 1,
        "n_iter": 2,
        "converged": True,
        "covariance_type": covariance_type,
        "selected_sample_ids": sample_ids,
        "selected_sample_coordinates": sample_xy,
        "display_order": np.array([1, 0]),
        "axis_limits": np.array([[-3.0, 3.0], [-3.0, 3.0]]),
        "snapshots": snapshots,
    }


def test_plot_snapshots_uses_real_milestones_and_same_input_trace(tmp_path, monkeypatch):
    """Snapshots preserve model history, fixed sample and only existing iterations."""
    paths = _plot_paths(tmp_path, monkeypatch)
    trace = _trace()
    saved_means = [row["means"].copy() for row in trace["snapshots"]]
    result = plot_em_snapshots(trace)

    # STEP 1: Với 2 vòng, Init/1/Final được lưu; không sinh mốc 3/5/10 giả.
    assert result["selected_iterations"] == [0, 1, 2]
    assert result["ellipse_level_sigma"] == 2.0
    assert set(result["snapshots"]) == {"init", "iter_01", "iter_02_final"}
    assert (paths.figures / "s14_em_snapshots.png").is_file()
    assert (paths.figures / "s14_em_mean_trajectory.png").is_file()
    assert all((paths.figures / path.split("/")[-1]).is_file()
               for path in result["snapshots"].values())
    for before, row in zip(saved_means, trace["snapshots"]):
        np.testing.assert_array_equal(row["means"], before)


@pytest.mark.parametrize("covariance_type", ["full", "tied", "diag", "spherical"])
def test_snapshot_plot_supports_all_sklearn_covariance_representations(
    covariance_type, tmp_path, monkeypatch
):
    """Covariance đúng loại được matrix hóa riêng cho ellipse 2D."""
    _plot_paths(tmp_path, monkeypatch)
    result = plot_em_snapshots(_trace(covariance_type))
    assert result["panel"].endswith("s14_em_snapshots.png")


def test_ll_curve_draws_actual_score_and_lower_bound_as_separate_series(
    tmp_path, monkeypatch
):
    """Đường actual LL dùng snapshot.mean_ll; lower bound có đường riêng."""
    _plot_paths(tmp_path, monkeypatch)
    captured = {}
    original_save = style.save_fig

    def capture(fig, slide, name):
        captured["ys"] = [line.get_ydata().copy() for line in fig.axes[0].lines]
        return original_save(fig, slide, name)

    monkeypatch.setattr(style, "save_fig", capture)
    path = plot_ll_curve(_trace())
    assert path.endswith("s14_em_ll_curve.png")
    np.testing.assert_array_equal(captured["ys"][0], [-3.0, -2.0, -1.0])
    np.testing.assert_array_equal(captured["ys"][1], [-3.1, -2.1])


def test_final_cluster_plot_uses_fit_model_and_train_without_refitting(tmp_path, monkeypatch):
    """Figure dự đoán trên Train, không gọi fit bên trong hàm vẽ."""
    paths = _plot_paths(tmp_path, monkeypatch)
    rng = np.random.default_rng(912)
    Z = np.vstack((rng.normal([-1, -1], 0.4, size=(25, 2)),
                   rng.normal([1, 1], 0.4, size=(25, 2))))
    model = make_gmm(2, cov_type="full", n_init=2, seed=12, max_iter=80).fit(Z)
    before = model.score(Z)
    monkeypatch.setattr(model, "fit", lambda *_args, **_kwargs: pytest.fail("plot không được fit"))
    path = plot_clusters(model, Z)
    assert path.endswith("s25_final_clusters.png")
    assert (paths.figures / "s25_final_clusters.png").is_file()
    assert model.score(Z) == before


def test_plot_rejects_unverified_or_inconsistent_trace():
    """Không vẽ trajectory nếu winner chưa xác minh hoặc gamma sai tổng hàng."""
    bad_winner = _trace()
    bad_winner["winning_restart_verified"] = False
    with pytest.raises(RuntimeError, match="winning restart"):
        plot_ll_curve(bad_winner)

    bad_gamma = _trace()
    bad_gamma["snapshots"][1]["sample_gamma"][0] = [0.6, 0.6]
    with pytest.raises(ValueError, match="gamma"):
        plot_em_snapshots(bad_gamma)

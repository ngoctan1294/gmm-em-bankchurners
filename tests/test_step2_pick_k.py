"""Kiểm tra tổng hợp bằng chứng và đề xuất của Step 2/2C."""
import numpy as np
import pandas as pd
import pytest

from src.step2_model_selection.pick_k import pick_k


def _inputs():
    """Tạo grid có các tiêu chí ưu tiên K khác nhau và CV chỉ có ở full."""
    grid = pd.DataFrame([
        {"K": 1, "covariance_type": "full", "bic_manual": 100, "aic_manual": 90,
         "icl_map": 100, "uncertainty": 0.0, "valid": True, "converged": True},
        {"K": 2, "covariance_type": "full", "bic_manual": 80, "aic_manual": 70,
         "icl_map": 85, "uncertainty": 0.02, "valid": True, "converged": True},
        {"K": 3, "covariance_type": "full", "bic_manual": 75, "aic_manual": 65,
         "icl_map": 95, "uncertainty": 0.1, "valid": True, "converged": True},
        {"K": 2, "covariance_type": "diag", "bic_manual": 90, "aic_manual": 80,
         "icl_map": 94, "uncertainty": 0.04, "valid": True, "converged": True},
    ])
    table = grid[grid.covariance_type.eq("full")][
        ["K", "covariance_type", "bic_manual", "aic_manual", "icl_map", "uncertainty"]
    ].rename(columns={"bic_manual": "bic", "aic_manual": "aic", "uncertainty": "mean_uncertainty"})
    table = table.assign(cv_mean_ll=[-3.0, -1.2, -1.1], cv_valid=True, valid=True,
                         p10_max_gamma=[1.0, 0.9, 0.7], border_ratio=[0.0, 0.03, 0.3],
                         min_cluster_count=[100, 40, 20], min_cluster_ratio=[1.0, 0.4, 0.2])
    return table, {"table": grid}


def test_pick_reports_winners_conflicts_and_gaps():
    """ICL đề xuất K=2, các tiêu chí khác vẫn thể hiện đúng ưu tiên riêng."""
    table, grid = _inputs()
    result = pick_k(table, grid=grid)
    winners = result["criteria_winners"].set_index("criterion")
    assert winners.loc["bic", "K"] == winners.loc["cv_mean_ll", "K"] == 3
    assert winners.loc["icl_map", "K"] == winners.loc["mean_uncertainty", "K"] == 2
    assert result["proposal"]["k"] == 2
    assert result["proposal"]["status"] == "pending_review"
    assert result["proposal"]["conflicts"]
    comparison = result["candidate_comparison"].set_index(["covariance_type", "K"])
    assert comparison.loc[("full", 2), "bic_gap"] == 5
    assert comparison.loc[("full", 2), "cv_mean_ll_gap"] == pytest.approx(0.1)
    assert np.isnan(comparison.loc[("diag", 2), "cv_mean_ll"])


def test_nonfull_icl_requires_cv_and_ties_are_preserved():
    """Covariance chưa có CV được đánh dấu, hòa ICL không tự chốt."""
    table, grid = _inputs()
    grid["table"].loc[3, "icl_map"] = 82
    proposal = pick_k(table, grid=grid)["proposal"]
    assert proposal["status"] == "needs_cv"
    assert proposal["additional_cv"] == [{"k": 2, "covariance_type": "diag"}]
    grid["table"].loc[3, "icl_map"] = 85
    result = pick_k(table, grid=grid)
    assert len(result["criteria_winners"].query("criterion == 'icl_map'")) == 2
    assert result["proposal"]["status"] == "insufficient_evidence"


def test_single_cluster_and_invalid_candidates_do_not_force_segmentation():
    """K=1 hoặc grid không hợp lệ không tạo đề xuất phân khúc."""
    table, grid = _inputs()
    grid["table"].loc[0, "icl_map"] = table.loc[0, "icl_map"] = 70
    result = pick_k(table, grid=grid)
    assert result["proposal"]["k"] is None
    grid["table"]["valid"] = False
    result = pick_k(table, grid=grid)
    assert result["criteria_winners"].empty
    assert result["proposal"]["status"] == "insufficient_evidence"


def test_invalid_cv_and_mismatched_grid():
    """CV lỗi không được xếp hạng và bảng ghép sai phải báo lỗi."""
    table, grid = _inputs()
    table["cv_valid"] = False
    result = pick_k(table, grid=grid)
    assert result["proposal"]["status"] == "needs_cv"
    assert "cv_mean_ll" not in result["criteria_winners"]["criterion"].tolist()
    table.loc[1, "bic"] = 999
    with pytest.raises(ValueError, match="không khớp"):
        pick_k(table, grid=grid)

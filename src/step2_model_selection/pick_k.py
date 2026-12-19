"""2C · Tổng hợp bằng chứng và đề xuất K/covariance để người dùng duyệt."""

import numpy as np
import pandas as pd


def pick_k(table, *, grid):
    """Tổng hợp tiêu chí từ grid và CV, trả đề xuất chưa được duyệt.

    Parameters
    ----------
    table : pandas.DataFrame
        Bảng tiêu chí 2B cho toàn bộ cặp K/covariance đã được CV.
    grid : dict
        Kết quả grid_bic của cùng run, gồm bảng các covariance.

    Returns
    -------
    dict
        criteria_winners chứa mọi ứng viên hòa ở mỗi tiêu chí.
        candidate_comparison chứa số liệu và chênh lệch so với tốt nhất.
        proposal gồm K, covariance, trạng thái, lý do và nhu cầu CV bổ sung.

    Raises
    ------
    ValueError
        Nếu thiếu cột hoặc có cặp K/covariance trùng hay không khớp.
    """
    grid_columns = {"K", "covariance_type", "bic_manual", "aic_manual", "icl_map",
                    "uncertainty", "valid", "converged"}
    cv_columns = {"K", "covariance_type", "bic", "aic", "icl_map", "cv_mean_ll",
                  "cv_valid", "valid", "mean_uncertainty", "p10_max_gamma",
                  "border_ratio", "min_cluster_count", "min_cluster_ratio"}
    if (not isinstance(table, pd.DataFrame) or not cv_columns.issubset(table.columns)
            or not isinstance(grid, dict) or not isinstance(grid.get("table"), pd.DataFrame)
            or not grid_columns.issubset(grid["table"].columns)):
        raise ValueError("table hoặc grid thiếu các cột tiêu chí bắt buộc")
    source = grid["table"]
    keys = ["K", "covariance_type"]
    if source.duplicated(keys).any() or table.duplicated(keys).any():
        raise ValueError("Có cặp K/covariance trùng")
    # STEP 1: Đối chiếu các dòng 2B với grid để tránh ghép số liệu từ hai run.
    joined = table.merge(source[keys + ["bic_manual", "aic_manual", "icl_map"]], on=keys,
                         how="left", validate="one_to_one", suffixes=("", "_grid"), indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Có candidate của bảng 2B không tồn tại trong grid")
    for left, right in (("bic", "bic_manual"), ("aic", "aic_manual"), ("icl_map", "icl_map_grid")):
        if not np.allclose(joined[left].to_numpy(dtype=float), joined[right].to_numpy(dtype=float),
                           rtol=1e-9, atol=1e-7, equal_nan=True):
            raise ValueError("Số liệu 2B không khớp grid")

    # STEP 2: Giữ toàn bộ grid, chỉ gắn CV và chẩn đoán nơi đã thực sự đánh giá.
    comparison = source[keys + ["bic_manual", "aic_manual", "icl_map", "uncertainty",
                                "valid", "converged"]].copy()
    comparison = comparison.rename(columns={"bic_manual": "bic", "aic_manual": "aic",
                                             "uncertainty": "mean_uncertainty", "valid": "grid_valid"})
    cv_fields = ["cv_mean_ll", "cv_valid", "p10_max_gamma", "border_ratio",
                 "min_cluster_count", "min_cluster_ratio"]
    cv_fields.extend(column for column in (
        "cv_std_ll", "delta_bic_prev", "delta_bic_percent", "bic_gap", "bic_minus_min"
    ) if column in table.columns)
    comparison = comparison.merge(table[keys + cv_fields], on=keys, how="left", validate="one_to_one")
    comparison = comparison.sort_values(["covariance_type", "K"]).reset_index(drop=True)
    grid_valid = comparison["grid_valid"].eq(True) & comparison["converged"].eq(True)
    cv_valid = grid_valid & comparison["cv_valid"].eq(True)
    winners = []
    # STEP 3: Tính khoảng cách theo chiều tối ưu; K=1 không tham gia so uncertainty phân khúc.
    for metric, direction in (("bic", "min"), ("aic", "min"), ("icl_map", "min"),
                              ("cv_mean_ll", "max"), ("mean_uncertainty", "min")):
        values = pd.to_numeric(comparison[metric], errors="raise")
        eligible = cv_valid.copy() if metric == "cv_mean_ll" else grid_valid.copy()
        if metric == "mean_uncertainty":
            eligible &= comparison["K"] >= 2
        eligible &= np.isfinite(values)
        gap = pd.Series(np.nan, index=comparison.index)
        if eligible.any():
            best = values[eligible].min() if direction == "min" else values[eligible].max()
            gap.loc[eligible] = values[eligible] - best if direction == "min" else best - values[eligible]
            for index in comparison.index[eligible & values.eq(best)]:
                winners.append({"criterion": metric, "direction": direction,
                                "K": int(comparison.at[index, "K"]),
                                "covariance_type": comparison.at[index, "covariance_type"],
                                "value": float(best)})
        comparison[f"{metric}_gap"] = gap
    winner_table = pd.DataFrame(winners, columns=["criterion", "direction", "K", "covariance_type", "value"])

    # STEP 4: Dùng ICL-MAP làm điểm xuất phát, giữ các xung đột để người dùng xem xét.
    reasons, conflicts, additional_cv = [], [], []
    proposal = {"k": None, "covariance_type": None, "status": "insufficient_evidence",
                "reasons": reasons, "conflicts": conflicts, "additional_cv": additional_cv}
    winner_sets = {}
    for metric, group in winner_table.groupby("criterion", sort=False):
        winner_sets[metric] = {(int(row.K), row.covariance_type) for row in group.itertuples()}
    if len({frozenset(group) for group in winner_sets.values()}) > 1:
        # STEP 4a: Nêu rõ tiêu chí và ứng viên để người duyệt thấy nguyên nhân đánh đổi.
        for metric, candidates in winner_sets.items():
            labels = ", ".join(f"K={k}/{cov}" for k, cov in sorted(candidates))
            conflicts.append(f"{metric} ưu tiên {labels}.")
        conflicts.append("CV chỉ so các ứng viên đã có fold hợp lệ; uncertainty hỗ trợ đánh giá độ rõ của cụm.")
    icl_winners = winner_sets.get("icl_map", set())
    if len(icl_winners) != 1:
        reasons.append("Thiếu ICL-MAP hợp lệ hoặc có nhiều ứng viên cùng ICL-MAP tốt nhất.")
    else:
        k, cov = next(iter(icl_winners))
        if k == 1:
            reasons.append("ICL-MAP ưu tiên K=1. Chưa có bằng chứng ủng hộ phân khúc nhiều cụm.")
        else:
            proposal.update({"k": k, "covariance_type": cov, "status": "pending_review"})
            reasons.append(f"K={k}, covariance={cov} có ICL-MAP thấp nhất trong grid hợp lệ.")
            row = comparison[(comparison["K"] == k) & (comparison["covariance_type"] == cov)].iloc[0]
            reasons.append(f"Mean uncertainty={row['mean_uncertainty']:.4f}; BIC={row['bic']:.3f}.")
            if pd.notna(row["border_ratio"]):
                reasons.append(f"Border ratio={row['border_ratio']:.4f}, cụm nhỏ nhất có {int(row['min_cluster_count'])} mẫu.")
            if not (row["cv_valid"] == True and pd.notna(row["cv_mean_ll"])):
                proposal["status"] = "needs_cv"
                additional_cv.append({"k": k, "covariance_type": cov})
                reasons.append("Ứng viên chưa có CV hợp lệ. Cần đánh giá CV trước khi chốt.")
            else:
                reasons.append(f"CV mean LL={row['cv_mean_ll']:.6f}; "
                               f"chênh BIC so với tốt nhất={row['bic_gap']:.3f}.")
    return {"criteria_winners": winner_table, "candidate_comparison": comparison, "proposal": proposal}

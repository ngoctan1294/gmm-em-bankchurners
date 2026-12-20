"""B2 · Ghép grid, CV, đề xuất và xuất kết quả trên Train."""
import numpy as np

import config
from . import grid, criteria, pick_k, figures


def run(ctx, store):
    """Chạy B2 trên Train và bổ sung kết quả vào bản sao ctx.

    Parameters
    ----------
    ctx : dict
        Cần X_train, Z_train shape (N,D), n_init và đường dẫn output của mode.
    store : NumberStore
        Kho số cho slide, lưu giá trị hữu hạn hoặc NA kèm lý do.

    Returns
    -------
    dict
        ctx bổ sung grid, criteria, cv_folds, k_choice, b2_selection và
        b2_artifacts. k_choice ghi quyết định trong config và trạng thái của nó.

    Raises
    ------
    ValueError, RuntimeError
        Nếu thiếu đầu vào hoặc official run không khớp quyết định đã duyệt.
    """
    if not isinstance(ctx, dict) or not {"X_train", "Z_train", "n_init"}.issubset(ctx):
        raise ValueError("ctx B2 phải có X_train, Z_train và n_init")
    # STEP 1: Fit grid một lần rồi chuyển cùng cache cho bảng tiêu chí và bước đề xuất.
    grid_result = grid.grid_bic(ctx["Z_train"], ctx["n_init"])
    criteria_result = criteria.criteria_table(ctx["X_train"], ctx["Z_train"], ctx["n_init"], grid=grid_result)
    selection = pick_k.pick_k(criteria_result["table"], grid=grid_result)
    proposal = selection["proposal"]

    # STEP 2: Giữ quyết định của user trong config; báo nếu đề xuất từ run này thay đổi.
    chosen = (config.K_CHOSEN, config.COV_CHOSEN)
    proposed = (proposal["k"], proposal["covariance_type"])
    chosen_rows = grid_result["table"]
    selected = chosen_rows[(chosen_rows["K"] == chosen[0]) & (chosen_rows["covariance_type"] == chosen[1])]
    available = len(selected) == 1 and bool(selected.iloc[0]["valid"])
    approved = config.OFFICIAL_GATES.get("model") is True
    matches = proposed == chosen and proposal["status"] == "pending_review"
    if ctx.get("run_mode") == "official" and (not approved or not available or not matches):
        raise RuntimeError("K/covariance của run không khớp quyết định đã duyệt; cần review lại")
    choice = {"k": chosen[0], "covariance_type": chosen[1],
              "status": "approved" if approved and available else "pending_review",
              "proposal_matches": matches, "proposal": proposal}

    # STEP 3: Ghi bảng đầy đủ, giữ NaN thành ô trống và số ở độ chính xác tính toán.
    summary = selection["candidate_comparison"].copy()
    summary["selected"] = (summary["K"] == chosen[0]) & (summary["covariance_type"] == chosen[1])
    summary["proposed"] = (summary["K"] == proposed[0]) & (summary["covariance_type"] == proposed[1])
    summary["proposal_status"] = proposal["status"]
    summary["selection_approved"] = approved
    winners = selection["criteria_winners"]
    paths = ctx.get("output_paths", config.output_paths())
    paths.tables.mkdir(parents=True, exist_ok=True)
    tables = {"grid_bic.csv": grid_result["table"], "criteria_table.csv": criteria_result["table"],
              "cv_folds.csv": criteria_result["cv_folds"], "model_selection_summary.csv": summary,
              "criteria_winners.csv": winners}
    table_paths = {}
    for filename, table in tables.items():
        target = paths.tables / filename
        table.to_csv(target, index=False, na_rep="")
        table_paths[filename] = str(target)

    # STEP 4: Hình chỉ dùng kết quả đã tính, mỗi hàm trả đường dẫn trong mode active.
    figure_paths = {
        "bic_grid": str(figures.plot_bic_grid(grid_result)),
        "delta_bic": str(figures.plot_dbic(criteria_result["table"])),
        "bic_vs_icl": str(figures.plot_bic_vs_icl(criteria_result["table"])),
        "cov_types": str(figures.plot_cov_types()),
        "selection_metrics": str(figures.plot_selection_metrics(criteria_result["table"])),
    }
    # STEP 5: Notebook có thể bật hình fitted để review; hàm vẽ chỉ dùng cache grid.
    if ctx.get("include_fitted_visualizations", False):
        figure_paths.update({
            "fitted_k_grid": str(figures.plot_fitted_k_grid(
                ctx["Z_train"], grid_result, highlight_k=config.K_CHOSEN,
            )),
            "fitted_covariance": str(figures.plot_fitted_covariance_comparison(
                ctx["Z_train"], grid_result, config.K_CHOSEN, highlight_cov=config.COV_CHOSEN,
            )),
        })
        if ctx.get("scaler") is not None and ctx.get("X_train") is not None:
            figure_paths.update({
                "fitted_k_grid_original": str(figures.plot_fitted_k_grid(
                    ctx["Z_train"], grid_result,
                    X_train=ctx["X_train"], scaler=ctx["scaler"],
                    space="original", highlight_k=config.K_CHOSEN,
                )),
                "fitted_covariance_original": str(figures.plot_fitted_covariance_comparison(
                    ctx["Z_train"], grid_result, config.K_CHOSEN,
                    X_train=ctx["X_train"], scaler=ctx["scaler"],
                    space="original", highlight_cov=config.COV_CHOSEN,
                )),
            })

    # STEP 6: Đăng ký số theo K cho slide; metric chưa xác định lưu NA có lý do.
    metrics = (("bic", 1, (17, 24)), ("aic", 1, ("B4",)), ("icl_map", 1, (17,)),
               ("cv_mean_ll", 6, ("B4",)), ("mean_uncertainty", 4, ("B4",)),
               ("border_ratio", 4, ("B4",)))
    for _, row in criteria_result["table"].iterrows():
        k = int(row["K"])
        covariance = str(row["covariance_type"])
        for metric, decimals, slides in metrics:
            value = row[metric]
            key = f"b2.{covariance}.k{k}.{metric}"
            if value is None or not np.isfinite(value):
                store.put(key, None, dec=decimals, slides=slides, reason="Metric chưa xác định hoặc model lỗi")
            else:
                store.put(key, float(value), dec=decimals, slides=slides)

    # STEP 7: Trả các kết quả để B3 truy cập đúng cache và quyết định đã lưu.
    updated = dict(ctx)
    updated.update({"grid": grid_result, "criteria": criteria_result["table"],
                    "cv_folds": criteria_result["cv_folds"], "k_choice": choice,
                    "b2_selection": selection, "b2_artifacts": {"tables": table_paths, "figures": figure_paths}})
    return updated

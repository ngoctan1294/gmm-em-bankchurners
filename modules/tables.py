"""Các hàm tạo bảng tổng hợp & bảng hiển thị cho toàn bộ Notebook GMM–EM (Chương 0–3).

Tách riêng phần định dạng bảng (pd.DataFrame) khỏi notebook để file `.ipynb` ngắn gọn,
dễ đọc cho cả team kỹ thuật lẫn team nghiệp vụ.
"""

import numpy as np
import pandas as pd

from .chart_style import get_cov_2x2


def build_config_table(
    work_dir,
    data_name,
    data_sha256,
    python_version,
    sklearn_version,
    numpy_version,
    features,
    seed,
    test_size,
    n_init,
    reg_covar,
    tol,
    max_iter,
    init_params,
    ks,
    covs,
    cv_folds,
    border_threshold,
):
    """Bảng 0.1 — Tổng hợp siêu tham số cố định và môi trường chạy thực nghiệm."""
    train_pct = int(round((1.0 - float(test_size)) * 100))
    test_pct = int(round(float(test_size) * 100))
    return pd.DataFrame(
        [
            ("Thư mục làm việc & Modules", f"`{work_dir}` (nạp lại nhanh bằng `reload_modules()`)"),
            ("Tệp dữ liệu", f"{data_name} (SHA-256: `{data_sha256[:12]}...`)"),
            ("Môi trường (Colab default)", f"Python {python_version} | scikit-learn {sklearn_version} | NumPy {numpy_version}"),
            ("Biến đặc trưng đầu vào (D = 2)", ", ".join(features)),
            (
                "Chia Train / Test",
                f"{train_pct}% / {test_pct}% | random_state = {seed} | shuffle = True, stratify = y (theo tỷ lệ Churn; không đưa nhãn vào GMM)",
            ),
            (
                "Cấu hình GMM–EM",
                f"n_init = {n_init}, reg_covar = {reg_covar}, tol = {tol}, max_iter = {max_iter}, init = '{init_params}'",
            ),
            (
                "Không gian tìm kiếm",
                f"K = {min(ks)}..{max(ks)} × {len(covs)} covariance ({len(ks) * len(covs)} fit Train) | {cv_folds}-fold CV × mọi covariance ({len(ks) * len(covs) * cv_folds} lượt fit)",
            ),
            ("Ngưỡng vùng biên", f"max_k(γ_ik) < {border_threshold:.2f}"),
        ],
        columns=["Tham số / Thiết lập", "Giá trị cố định"],
    )


def build_quality_table(quality):
    """Bảng 1.1 — Kết quả kiểm tra chất lượng dữ liệu đầu vào."""
    return pd.DataFrame(
        {
            "Chỉ tiêu kiểm định": [
                "Tổng số bản ghi (rows)",
                "Tổng số cột (columns)",
                "Số ô thiếu dữ liệu (missing)",
                "Số dòng trùng lặp hoàn toàn (duplicate)",
                "Số mã khách hàng CLIENTNUM trùng (duplicate_id)",
                "Số giá trị số không hữu hạn (Inf / NaN)",
            ],
            "Kết quả": quality.values,
            "Trạng thái": [
                "Đạt",
                "Đạt",
                "Đạt (= 0)" if quality["missing"] == 0 else "LỖI",
                "Đạt (= 0)" if quality["duplicate"] == 0 else "LỖI",
                "Đạt (= 0)" if quality["duplicate_id"] == 0 else "LỖI",
                "Đạt (= 0)" if quality["nonfinite"] == 0 else "LỖI",
            ],
        }
    )


def build_split_table(idx_train, idx_test, y):
    """Bảng 1.2 — Thống kê số mẫu, tỷ lệ phần trăm và tỷ lệ Churn trên Train / Test / Tổng cộng."""
    y_arr = np.asarray(y, dtype=int)
    n_total = len(y_arr)
    n_train = len(idx_train)
    n_test = len(idx_test)

    split_df = pd.DataFrame(
        [
            {
                "Tập dữ liệu": "Train (X_train)",
                "Số mẫu": n_train,
                "Tỷ lệ (%)": n_train / n_total * 100.0,
                "Tỷ lệ churn (%)": float(y_arr[idx_train].mean() * 100.0),
            },
            {
                "Tập dữ liệu": "Test (X_test)",
                "Số mẫu": n_test,
                "Tỷ lệ (%)": n_test / n_total * 100.0,
                "Tỷ lệ churn (%)": float(y_arr[idx_test].mean() * 100.0),
            },
            {
                "Tập dữ liệu": "Tổng cộng",
                "Số mẫu": n_total,
                "Tỷ lệ (%)": 100.0,
                "Tỷ lệ churn (%)": float(y_arr.mean() * 100.0),
            },
        ]
    )
    return split_df.round(2)


def build_corr_summary_table(corr_pearson, corr_spearman):
    """Bảng 1.3 — Tóm tắt hệ số tương quan Pearson và Spearman giữa 2 biến giao dịch."""
    return pd.DataFrame(
        {
            "Phương pháp tương quan": [
                "Pearson (tuyến tính)",
                "Spearman (đơn điệu / hạng)",
            ],
            "Hệ số r (Total_Trans_Ct vs Total_Trans_Amt)": [
                float(corr_pearson.iloc[0, 1]),
                float(corr_spearman.iloc[0, 1]),
            ],
        }
    )


def build_winners_table(valid_df):
    """Bảng ứng viên tốt nhất độc lập; giữ CV và uncertainty cho diagnostic nội bộ."""
    winners_rows = []
    criterion_specs = [
        ("bic", "BIC (nhỏ nhất)", "min"),
        ("aic", "AIC (nhỏ nhất)", "min"),
        ("icl_map", "ICL-MAP (nhỏ nhất)", "min"),
        ("cv_mean_ll", "CV log-density (lớn nhất)", "max"),
        ("mean_uncertainty", "Mean Uncertainty (nhỏ nhất, K ≥ 2)", "min"),
    ]
    for metric, label_vn, direction in criterion_specs:
        sub = valid_df[valid_df["K"] > 1] if metric == "mean_uncertainty" else valid_df
        sub = sub.dropna(subset=[metric])
        if sub.empty:
            continue
        best_r = sub.loc[sub[metric].idxmax() if direction == "max" else sub[metric].idxmin()]
        winners_rows.append(
            {
                "criterion": metric,
                "Tiêu chí": label_vn,
                "K": int(best_r["K"]),
                "covariance_type": best_r["covariance_type"],
                "value": float(best_r[metric]),
            }
        )
    return pd.DataFrame(winners_rows)


def build_criteria_matrix_table(criteria, covs):
    """Bảng Step 2 dạng ma trận: hàng K, nhóm cột BIC/AIC/ICL-MAP × covariance."""
    k_values = sorted(criteria["K"].dropna().astype(int).unique())
    indexed = criteria.set_index(["K", "covariance_type"])
    blocks = []
    for label, metric in (("BIC", "bic"), ("AIC", "aic"), ("ICL-MAP", "icl_map")):
        block = indexed[metric].unstack("covariance_type").reindex(index=k_values, columns=covs)
        block.columns = pd.MultiIndex.from_product([[label], block.columns])
        blocks.append(block)
    result = pd.concat(blocks, axis=1)
    result.index.name = "K"
    result.columns.names = [None, None]
    return result


def build_cv_summary_table(criteria, covs):
    """Bảng mean CV log-density, sample SD và số fold hợp lệ theo K/covariance."""
    out = criteria[["K", "covariance_type", "cv_mean_ll", "cv_sd", "valid_folds"]].copy()
    out["covariance_type"] = pd.Categorical(out["covariance_type"], categories=covs, ordered=True)
    out = out.sort_values(["K", "covariance_type"]).reset_index(drop=True)
    return out.rename(columns={
        "cv_mean_ll": "CV log-density (mean)",
        "cv_sd": "Sample SD (ddof=1)",
        "valid_folds": "Valid folds",
    })


def build_covariance_rank_table(rank_summary):
    """Bảng xếp hạng covariance theo mean rank các tiêu chí tại cùng K."""
    cols = [
        "covariance_type", "mean_criterion_rank", "mean_cv_rank",
        "criterion_wins", "mean_p_total", "complete_cv_k_count", "K_count",
    ]
    out = rank_summary[cols].copy()
    return out.rename(columns={
        "covariance_type": "covariance_type",
        "mean_criterion_rank": "Mean rank BIC/AIC/ICL-MAP ↓",
        "mean_cv_rank": "Mean rank CV log-density ↓",
        "criterion_wins": "Số tiêu chí thắng tại K cố định",
        "mean_p_total": "Mean số tham số tự do",
        "complete_cv_k_count": "Số K có đủ fold CV",
        "K_count": "Số K có dữ liệu tiêu chí",
    })


def build_k_selection_table(step3_df):
    """Bảng tổng hợp tiêu chí và điểm rank dùng để chốt K trong Step 3."""
    cols = [
        "K", "bic", "aic", "bic_delta", "aic_delta", "icl_map", "cv_mean_ll", "cv_sd",
        "valid_folds", "silhouette", "min_cluster_pct", "stability_ari_mean", "stability_ari_sd",
        "elbow_votes", "mean_rank_score",
    ]
    return step3_df[cols].rename(columns={
        "bic": "BIC", "aic": "AIC", "bic_delta": "ΔBIC", "aic_delta": "ΔAIC",
        "icl_map": "ICL-MAP", "cv_mean_ll": "CV log-density", "cv_sd": "CV sample SD",
        "valid_folds": "CV valid folds", "silhouette": "Silhouette (Train)",
        "min_cluster_pct": "Cụm nhỏ nhất (%)", "stability_ari_mean": "Mean pairwise ARI (5 seed)",
        "stability_ari_sd": "ARI sample SD", "elbow_votes": "Số elbow BIC/AIC",
        "mean_rank_score": "Mean rank (nhỏ hơn tốt hơn)",
    }).round(5)


def build_test_cluster_table(test_counts, n_test):
    """Bảng chỉ mô tả số lượng và tỷ lệ gán cụm trên Test sau khi đã khóa mô hình."""
    out = pd.DataFrame({"Cụm MAP": [f"C{i}" for i in range(1, len(test_counts) + 1)], "Số mẫu Test": test_counts})
    out["Tỷ lệ Test (%)"] = out["Số mẫu Test"] / int(n_test) * 100.0
    return out.round(2)


def build_cluster_profile_table(final_gmm, selected_covariance, scaler, z_train, n_train):
    """Bảng 2.6B — Hồ sơ các thành phần Gaussian trên không gian đơn vị gốc (Original Space)."""
    s_scale = np.outer(scaler.scale_, scaler.scale_)
    orig_means = scaler.inverse_transform(final_gmm.means_)
    map_labels_final = final_gmm.predict(z_train)
    comp_order = np.argsort(orig_means[:, 1], kind="stable")

    profile_rows = []
    for rank, c_idx in enumerate(comp_order, start=1):
        cov_orig = get_cov_2x2(final_gmm, selected_covariance, c_idx) * s_scale
        sd_ct = float(np.sqrt(cov_orig[0, 0]))
        sd_amt = float(np.sqrt(cov_orig[1, 1]))
        cnt = int(np.sum(map_labels_final == c_idx))
        profile_rows.append(
            {
                "Nhãn hiển thị": f"C{rank}",
                "Trọng số π_k": float(final_gmm.weights_[c_idx]),
                "Số KH (Train)": cnt,
                "Tỷ trọng (%)": cnt / n_train * 100.0,
                "TB Lượt GD": float(orig_means[c_idx, 0]),
                "SD Lượt GD": sd_ct,
                "TB Giá trị GD ($)": float(orig_means[c_idx, 1]),
                "SD Giá trị GD ($)": sd_amt,
                "Tương quan nội cụm": float(cov_orig[0, 1] / (sd_ct * sd_amt)) if (sd_ct * sd_amt) > 0 else 0.0,
            }
        )
    return pd.DataFrame(profile_rows)


def build_b3_component_table(b3_model, b3_order, b3_means_orig, b3_full_covs, b3_min_eigs, b3_map_counts):
    """Bảng 4.2 — Tham số đầy đủ của từng thành phần Gaussian sau khi refit ở Step 4."""
    return pd.DataFrame(
        [
            {
                "Cụm hiển thị": f"C{rank}",
                "sklearn_id": int(cid),
                "Trọng số (π)": float(b3_model.weights_[cid]),
                "Mean Z (Ct)": float(b3_model.means_[cid, 0]),
                "Mean Z (Amt)": float(b3_model.means_[cid, 1]),
                "Mean gốc (Ct)": float(b3_means_orig[cid, 0]),
                "Mean gốc (Amt, $)": float(b3_means_orig[cid, 1]),
                "Σ_11": float(b3_full_covs[cid, 0, 0]),
                "Σ_12": float(b3_full_covs[cid, 0, 1]),
                "Σ_22": float(b3_full_covs[cid, 1, 1]),
                "λ_min(Σ)": float(b3_min_eigs[cid]),
                "MAP Train (n)": int(b3_map_counts[cid]),
            }
            for rank, cid in enumerate(b3_order, start=1)
        ]
    )


def build_b3_diagnostics_table(b3_diag_summary, b3_min_eigs, b3_warnings):
    """Bảng 3.3 — Tóm tắt 4 tiêu chí chẩn đoán suy biến & hội tụ EM."""
    return pd.Series(
        {
            "converged / n_iter": f"{b3_diag_summary['converged']} / {b3_diag_summary['n_iter']}",
            "actual_mean_ll (model.score)": b3_diag_summary["actual_mean_ll"],
            "actual_total_ll": b3_diag_summary["actual_total_ll"],
            "sklearn lower_bound_ (tách riêng)": b3_diag_summary["lower_bound"],
            "minimum_weight / weight_sum": f"{b3_diag_summary['minimum_weight']:.6f} / {b3_diag_summary['weight_sum']:.6f}",
            "min_eigenvalue (mọi cụm)": [round(v, 6) for v in b3_min_eigs],
            "minimum_map_cluster_size": b3_diag_summary["minimum_map_cluster_size"],
            "Cảnh báo suy biến / hội tụ": "; ".join(b3_warnings) if b3_warnings else "Không có cảnh báo (không suy biến)",
        },
        name="Chẩn đoán EM",
    ).to_frame()


def build_key_value_table(mapping, column_name):
    """Chuyển dictionary cấu hình/kiểm định sang DataFrame 1 cột gọn gàng để hiển thị."""
    return pd.Series(mapping, name=column_name).to_frame()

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
                f"K = {min(ks)}..{max(ks)} × {len(covs)} covariance ({len(ks) * len(covs)} mô hình) | {cv_folds}-fold CV chỉ full ({len(ks) * cv_folds} lượt fit)",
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
    """Bảng 2.4 — Tìm ứng viên tốt nhất độc lập cho từng tiêu chí đánh giá."""
    winners_rows = []
    criterion_specs = [
        ("bic", "BIC (nhỏ nhất)", "min"),
        ("aic", "AIC (nhỏ nhất)", "min"),
        ("icl_map", "ICL-MAP (nhỏ nhất)", "min"),
        ("cv_mean_ll", "5-Fold CV Mean LL (lớn nhất — chỉ full)", "max"),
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


def build_cov_report_table(valid_df, selected_k, covs, n_train, border_threshold):
    """Bảng 2.6A — So sánh định lượng 4 cấu trúc Covariance tại số cụm K đã chọn."""
    comp_indexed = valid_df[valid_df["K"] == selected_k].set_index("covariance_type")
    cov_report_table = pd.DataFrame(
        {
            "Tiêu chí đánh giá": [
                "Số tham số tự do (p)",
                "BIC",
                "AIC",
                "ICL-MAP",
                "Mean Uncertainty",
                "P10 Max Gamma",
                f"Border Ratio (max γ < {border_threshold:.1f})",
                "Min Cluster Size",
                "Hội tụ EM (Converged)",
            ]
        }
    )
    for cov in covs:
        r = comp_indexed.loc[cov]
        cov_report_table[cov.capitalize()] = [
            f"{int(r['p_total'])}",
            f"{r['bic']:,.2f}",
            f"{r['aic']:,.2f}",
            f"{r['icl_map']:,.2f}",
            f"{r['mean_uncertainty']:.2%}",
            f"{r['p10']:.2%}",
            f"{r['border_ratio']:.2%}",
            f"{int(r['min_cluster_size'])} ({r['min_cluster_size'] / n_train * 100:.2f}%)",
            "Có" if bool(r["converged"]) else "Không",
        ]
    return cov_report_table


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
    """Bảng 3.2 — Tham số đầy đủ của từng thành phần Gaussian sau khi refit ở Step 3."""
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

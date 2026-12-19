"""Danh sách khóa trong ctx do runner và từng bước tạo ra (để tra cứu).

run_all              → n_init, run_mode, output_paths
step1_preprocessing  → df, idx_train, idx_test, X_train, X_test, Z_train, Z_test, scaler, churn, credit_limit,
                       eda, preprocessing_contrast, b1_artifacts
step2_model_selection → grid, criteria (all K × covariance), cv_folds, k_choice, b2_selection, b2_artifacts
step3_training        → model, order, diagnostics, em_trace, n_init_diagnostics, b3_artifacts
step4_evaluation      → holdout, stability, kmeans
step5_posthoc         → profile, cluster_names
appendix              → yeo_johnson, five_vars, wide_k

run_mode là một trong official/fast/diagnostic/partial.
output_paths là config.OutputPaths; writer dùng figures/tables/numbers_json tương ứng.
eda chứa describe, correlation, skewness và nhận xét trên Train.
preprocessing_contrast chứa Raw/Standard/MinMax/Robust transforms và scale stats, không fit model.
b1_artifacts chứa tables, figures và checkpoint (đường dẫn Train
và metadata khi dùng StandardScaler, hoặc None với scaler khác).
grid giữ bảng và model cache. criteria là DataFrame của toàn lưới, cv_folds chứa từng fold.
k_choice ghi K/covariance trong config, trạng thái duyệt và đề xuất của run.
b2_selection giữ bảng so sánh và các tiêu chí, b2_artifacts ghi đường dẫn CSV và hình.
b3_artifacts ghi đường dẫn bảng/hình B3; em_trace là minh họa NumPy K=2 riêng.
n_init_diagnostics ghi lựa chọn chỉ dùng N_INIT=20 và không chạy đối chứng khác.
"""

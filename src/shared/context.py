"""Danh sách khóa trong ctx do từng bước tạo ra (để tra cứu, như kiểu props/state).

step1_preprocessing  → df, idx_train, idx_test, X_train, X_test, Z_train, Z_test, scaler, churn, credit_limit
step2_model_selection → grid, criteria, k_choice
step3_training        → model, order, labels_train, diagnostics
step4_evaluation      → holdout, stability, kmeans
step5_posthoc         → profile, cluster_names
appendix              → yeo_johnson, five_vars, wide_k
"""

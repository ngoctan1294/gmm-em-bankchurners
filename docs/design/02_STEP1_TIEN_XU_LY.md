# 02 · `src/step1_preprocessing/` — B1 · Tiền xử lý

**Mục tiêu:** kiểm tra dữ liệu, chia Train/Test, mô tả Train và tạo dữ liệu chuẩn hóa cho B2.
**Dữ liệu dùng:** CSV để kiểm tra schema và chia vị trí; sau khi chia, EDA và fit scaler chỉ dùng Train.
**Slide:** 3, 20–22.

Thứ tự chạy: audit/load → positional split → EDA Train → so sánh scaler trên Train → fit `StandardScaler` trên Train → transform Test → lưu checkpoint/artifacts.

## Quyết định và kiểm tra dữ liệu

- Dataset có 10.127 dòng, 21 cột. Lượt diagnostic ngày 18/12/2026 không phát hiện giá trị thiếu, NaN/Inf, dòng trùng hoàn toàn, bản ghi trùng sau khi bỏ CLIENTNUM hoặc CLIENTNUM trùng.
- Không xóa hay điền dữ liệu tự động. `load.audit_data(df)` ghi lại schema/chất lượng; `load.load()` dừng với lỗi rõ ràng nếu có lỗi dữ liệu làm vi phạm contract.
- X chỉ gồm `Total_Trans_Ct` và `Total_Trans_Amt`. Không đưa `Attrition_Flag`, `Credit_Limit`, `CLIENTNUM` hoặc các cột không thuộc FEATURES vào X. Churn và Credit_Limit được giữ riêng để dùng ở bước hậu kiểm.
- Split giữ quyết định đã duyệt: 80/20, shuffle, `STRATIFY=False`, seed 42; 8.101 Train và 2.026 Test. Split thực hiện trên vị trí dòng để giữ alignment giữa X, churn và Credit_Limit.

## `eda.py`

- `describe_features(X_train, feature_names)` xuất mean, population std (`ddof=0`), sample std (`ddof=1`), min, quartiles và max.
- `correlation(X_train)` xuất Pearson và Spearman. Diễn giải trong bảng chỉ mô tả quan hệ; tương quan không chứng minh nhân quả hay quyết định covariance của GMM.
- `skewness(X_train)` dùng adjusted Fisher–Pearson skewness (`scipy.stats.skew(..., bias=False)`). Feature hằng được ghi NA.
- KDE peak count/sensitivity đã bị loại khỏi quy trình cốt lõi vì số đỉnh phụ thuộc bandwidth và prominence.

## `scale.py` và `figures.py`

- `compare_scalers(X_train, X_test)` so sánh Raw, Standard, MinMax và Robust. Mỗi transformer chỉ fit trên Train; Test chỉ được transform sau đó. Bảng thống kê dùng để minh họa ảnh hưởng của phép biến đổi, không chạy GMM/K-Means hay ARI để chọn scaler.
- `StandardScaler` là lựa chọn đã duyệt và được fit một lần trên toàn Train cho B2. Mỗi fold CV ở B2 tự fit scaler riêng trên phần fold-train.
- Hình EDA thể hiện dữ liệu gốc; hình preprocessing so sánh bốn cách scale. Không còn hình KDE peak, ellipse GMM hay ARI đối chứng ở B1.

## `pipeline.py` và contract

Pipeline kiểm tra shape, dtype, thứ tự feature, tính hữu hạn, alignment, phân hoạch disjoint/coverage và tính tái lập của split. Pipeline ghi các bảng `data_schema.csv`, `data_quality.csv`, `split_summary.csv`, `train_eda.csv`, `correlation.csv`, `correlation_interpretation.csv`, `preprocessing_scale_stats.csv`, hai hình và checkpoint Train.

Contract `ctx` giữ các trường cần cho bước sau: `X`, `X_train`, `X_test`, `idx_train`, `idx_test`, `scaler`, `Z_train`, `Z_test`, `churn` và `credit_limit`. Vì vậy B2 tiếp tục dùng được Train đã scale và các chỉ số vị trí; B3–B5 có thể nhận lại biến gốc/nhãn hậu kiểm mà không cần sửa giao diện B1.

## Kết quả lượt chạy diagnostic

Artifacts ở `outputs/.staging/combined_20261218_232912/diagnostic/`. Đây là run diagnostic, không phải output official.

| Mục | Kết quả |
|---|---:|
| Dataset | 10.127 × 21 |
| Train / Test | 8.101 / 2.026 |
| Lỗi chất lượng thuộc các kiểm tra trên | 0 |
| Split | 80/20, shuffle, không stratify, seed 42 |
| Scaler | StandardScaler, fit Train-only |
| Thời gian B1 | 1,00 giây |

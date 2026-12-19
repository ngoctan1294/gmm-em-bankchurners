# Báo cáo review và chạy lại Step 1 & Step 2

**Ngày:** 18/12/2026  
**Run:** `combined_20261218_232912` · diagnostic  
**Kết quả:** hoàn tất B1+B2; proposal cần review; quyết định K=4/full đã duyệt được giữ nguyên.

## 1. Rà soát yêu cầu và kết quả xử lý

| Yêu cầu/điểm kiểm tra | Cập nhật và kết quả |
|---|---|
| Split | Giữ 80/20, shuffle, `STRATIFY=False`, seed 42. Split tái lập, disjoint, phủ đủ 10.127 vị trí; Train 8.101, Test 2.026. |
| Features và leakage | X chỉ gồm `Total_Trans_Ct`, `Total_Trans_Amt`. Churn, Credit_Limit, CLIENTNUM không vào X; Test/churn không dùng chọn mô hình. |
| Audit dữ liệu | 10.127×21; missing, nonfinite, duplicate đầy đủ, duplicate sau khi bỏ CLIENTNUM và duplicate CLIENTNUM đều bằng 0. Không drop/impute. |
| EDA/scaler | Train-only mô tả, Pearson/Spearman và adjusted skewness. So sánh Raw/Standard/MinMax/Robust; mọi scaler fit Train-only. StandardScaler đã duyệt tiếp tục dùng cho B2. |
| KDE/ARI và scaler contrast | Loại KDE peak sensitivity và đối chứng GMM/K-Means/ARI khỏi B1 cốt lõi; không còn các artifact này trong run mới. |
| Grid B2 | Chạy K=1…10 × full/tied/diag/spherical. 40/40 candidate hợp lệ, hội tụ, không warning. |
| CV | CV 5 fold cho cả 40 candidate; 200/200 fold hợp lệ, không warning. Scaler fit lại riêng trên từng fold-train. |
| Tiêu chí và lựa chọn | Lưu BIC/AIC/ICL-MAP, CV, uncertainty/border diagnostics, ΔBIC trong cùng covariance, convergence và parameter counts. Không dùng Silhouette hay 1-SE. |
| Quyết định | Approved K=4/full giữ nguyên. Proposal run K=4/full có status `pending_review`; không tự động phê duyệt. |
| Notebook và báo cáo | Sinh bốn notebook riêng B1/B2 (local/Colab), notebook kết hợp; notebook kết hợp chạy xong 9 code cell. Có report Step 1/2 tách riêng. Colab runtime thật chưa kiểm tra. |
| Artifact status | Mọi output nằm trong `.staging/.../diagnostic`; `official=false`, không tạo/ghi đè `outputs/numbers.json` official. |

### Bảng review baseline trước khi cập nhật

| Yêu cầu | Logic/bằng chứng baseline khi review | File/cell liên quan | Trạng thái | Cập nhật và lý do |
|---|---|---|---|---|
| Audit dữ liệu thật | Loader kiểm tra schema/giá trị đầu vào, nhưng chưa xuất bộ audit riêng cho missing, finite, hai loại duplicate và CLIENTNUM. | `load.py`, B1 pipeline | Một phần | Thêm `audit_data`, bảng schema/chất lượng; phát hiện dữ liệu lỗi thay vì drop/impute. |
| Split được duyệt | Live config đã là 80/20, seed 42, `STRATIFY=False`; hàm split nhận cờ và có thể chạy hai nhánh, nên cần xác nhận pipeline/notebook không tự chạy stratified. | `config.py`, `split.py`, B1 notebook | Đã có nhưng cần đồng bộ | Notebook mới lấy `config.STRATIFY`; pipeline kiểm tra disjoint/coverage/tái lập. Run không thực thi nhánh True. |
| EDA, skewness và KDE | Pearson/Spearman và skewness đã có; core còn KDE peak/sensitivity dù số peak không xác định K. | `eda.py`, B1 figures/notebook | Một phần, có nội dung thừa | Giữ EDA gọn, dùng adjusted Fisher–Pearson và diễn giải có giới hạn; bỏ KDE peak count/sensitivity và artifact liên quan trong run mới. |
| So sánh preprocessing | Phần scale trước đây gắn với đối chứng mô hình GMM/K-Means/ARI, khó dùng như bảng scale-only để quyết scaler. | `scale.py`, B1 figures | Một phần | Tách so sánh Raw/Standard/MinMax/Robust fit Train-only; dùng Standard đã duyệt. Không dùng ARI hoặc BIC giữa các không gian scale để chọn. |
| Grid K × covariance | Config đã có K=1…10 và bốn covariance; B2 grid fit đủ 40 ứng viên. | `grid.py`, config | Đã có | Giữ K range, types, seed, N_INIT và thông số fit; ghi trạng thái candidate và tái dùng model cache. |
| CV phạm vi | Trước cập nhật, bảng/CV hỗ trợ đánh giá K trong phạm vi covariance full, chưa cung cấp CV đầy đủ để đối chiếu 4 covariance. | `criteria.py`, B2 notebook | Chưa đủ | Chạy 5-fold cho mọi 40 candidate theo đúng câu hỏi chọn K/covariance; 200 fold được lưu, mỗi fold fit scaler riêng. |
| Criteria/plot | BIC/ICL và certainty đã có; phần trình bày cần bảo đảm mọi covariance, ΔBIC cùng covariance, và không dùng nội dung cũ như heatmap/1-SE/Silhouette. | `criteria.py`, `pick_k.py`, figures, notebook | Một phần | Bảng toàn lưới 40 dòng, CV/winners per covariance, ΔBIC trong covariance; plot đường/metric, không BIC heatmap. Không dùng Silhouette/1-SE. |
| Notebook local/Colab | Có notebook sinh tự động và bản lưu cũ có thể lệch source/output. | 4 notebook yêu cầu, generators | Cần đồng bộ | Sinh lại 4 notebook riêng và notebook kết hợp, import source trực tiếp; notebook kết hợp chạy sạch. Không sửa notebook tổng cũ ngoài danh sách yêu cầu. |
| Báo cáo Step 1/2 | Không tìm thấy report HTML riêng Step 1/2 hay report Step 3/PDF trong repo ở lần rà; `CODE_GUIDE.html` là hướng dẫn code, không phải kết quả run. | `outputs/`, `docs/` | Chưa có report thực nghiệm riêng | Tạo hai report từ CSV/figures/source của đúng run; image dùng đường dẫn tương đối. Không lấy số từ HTML lịch sử. |
| Chất lượng workspace | Git working tree đã có nhiều thay đổi chưa commit và output cũ. | `git status --short`, `outputs/` | Có thay đổi cần giữ | Không reset/stash/delete; run mới tạo folder riêng và bản CODE_GUIDE cũ được giữ tại `.staging/`. |

## 2. Số liệu chính của lượt chạy

| Đại lượng | Kết quả |
|---|---:|
| BIC nhỏ nhất | K=8/full · 19.266,049948 |
| AIC nhỏ nhất | K=8/full · 18.937,062037 |
| ICL-MAP nhỏ nhất | K=4/full · 20.301,116674 |
| CV mean log-likelihood lớn nhất | K=10/full · −1,170142989 |
| Mean uncertainty nhỏ nhất, K≥2 | K=2/spherical · 0,000120464 |
| Candidate / fold hợp lệ | 40/40 · 200/200 |
| Thời gian B1 / B2 / tổng | 0,97 s / 97,85 s / 98,82 s |

K=4/full: 6 vòng; BIC 19.956,927827; CV mean LL −1,221649987 (SD 0,036270614); uncertainty 0,018198157; P10 max posterior 0,971720013; border ratio 0,033329219; cụm nhỏ nhất 540 mẫu. Các metric có winner khác nhau được giữ riêng trong report, không gộp thành một điểm.

## 3. File và artifact

- Source: `src/step1_preprocessing/`, `src/step2_model_selection/`, `src/shared/context.py`, `config.py`.
- Notebook: `notebooks/01_Data_Preprocessing.ipynb`, `notebooks/01_Data_Preprocessing_Colab.ipynb`, `notebooks/02_Model_Selection.ipynb`, `notebooks/02_Model_Selection_Colab.ipynb`, `notebooks/GMM_EM_Step1_Step2.ipynb`.
- Reports và dữ liệu run: `outputs/.staging/combined_20261218_232912/diagnostic/` gồm `report_step1.html`, `report_step2.html`, `run_metadata.json`, projections NumberStore, checkpoint, bảng CSV và hình PNG.
- Tài liệu: `README.md`, `CHANGELOG.md`, `docs/design/00_TONG_QUAN.md`, hai tài liệu thiết kế B1/B2, `docs/CODE_GUIDE.html`.

## 4. Tương thích bước sau và giới hạn phạm vi

B1 tiếp tục trả Train/Test gốc, scaled matrices, scaler, indices, churn và Credit_Limit; đây là các trường dùng để truyền dữ liệu qua `ctx`. B2 giữ grid model cache và `k_choice` cho B3. Thay đổi cấu trúc chính là `ctx['criteria']` nay có 40 dòng thay vì chỉ full; consumer cần lọc `covariance_type` nếu cần một loại covariance. Các khóa NumberStore `b2.full.k{K}.*` vẫn còn; khóa mới được thêm cho covariance khác. Không chạy lại B3–B5, không cập nhật slide và không chạy Colab thật.

## 5. Kiểm chứng

- B1/B2 targeted tests: **91 passed**.
- Notebook kết hợp: **9 code cell, 0 error output**.
- Đối chiếu kích thước grid/CV: 40 dòng `criteria_table.csv`, 200 dòng `cv_folds.csv`.
- Report HTML tham chiếu hình tương đối trong cùng thư mục diagnostic.
- `git diff --check`: sạch sau khi dọn whitespace cuối `config.py`.


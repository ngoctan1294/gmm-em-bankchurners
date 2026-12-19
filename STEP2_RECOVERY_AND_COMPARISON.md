# Khôi phục và đối chiếu Step 2 — GMM–EM BankChurners

Tài liệu này gom trạng thái của notebook Step 2 được tạo trong chat trước và đối chiếu với lượt cập nhật Step 1/2 mới hơn đang có trong repository. Mục đích là giữ lại bằng chứng cũ để review, không gộp hai lần chạy thành một kết quả.

## Tóm tắt nhanh

| Thuộc tính | Bản Step 2 được duyệt trong chat trước | Bản hiện tại trong repository |
|---|---|---|
| Notebook đã duyệt | Archive 108 cell, 72 code cell đã chạy | Local 13 cell/5 code cell; Colab 13 cell/5 code cell; notebook kết hợp 24 cell/9 code cell |
| Phạm vi grid | K=1…10 × 4 covariance, 40 model | K=1…10 × 4 covariance, 40 model |
| Phạm vi CV | `full`, K=1…10, 5-fold, 50 fold | Cả 4 covariance, K=1…10, 5-fold, 200 fold |
| Winner BIC/AIC | K=8/full | K=8/full |
| Winner ICL-MAP | K=4/full | K=4/full |
| Winner CV mean LL | K=10/full trong CV phạm vi `full` | K=10/full trong CV toàn grid |
| Winner mean uncertainty (K≥2) | K=2/spherical | K=2/spherical |
| Quyết định đã duyệt | K=4/full | K=4/full, giữ nguyên |
| Candidate hợp lệ | 40/40 | 40/40 |
| Fold CV hợp lệ | 50/50 | 200/200 |
| Official outputs | Không | Không; diagnostic nằm trong staging |

Các winner trùng nhau. Bằng chứng CV hiện tại rộng hơn do bao gồm toàn bộ covariance types. Trong lượt cũ, CV không cho biết các covariance khác `full` hoạt động ra sao.

## 1. Nguồn và đường dẫn

### Bản từ chat trước

- Notebook đã được user duyệt (108 cell, 72/72 code cell đã chạy) được lưu tại `outputs/.staging/notebook_backup_before_b1b2_20261218_225713/02_Model_Selection.ipynb`.
- Run ID: `898800884f21`.
- Artifacts của run ở `outputs/diagnostic/notebook_step2/898800884f21/`; thư mục này chứa CSV/PNG/JSON, không chứa notebook.
- Bảng: `tables/grid_bic.csv`, `tables/criteria_table.csv`, `tables/cv_folds.csv`, `tables/model_selection_summary.csv`, `tables/criteria_winners.csv`.
- Hình: 9 PNG trong `figures/`.
- Số liệu diagnostic: `numbers.json`, schema `official=false`.
- Provenance: `run_metadata.json`.

### Repository hiện tại

- Lượt chạy B1/B2 mới: `outputs/.staging/combined_20261218_232912/diagnostic/`.
- Lượt kiểm tra notebook local sau khi thêm đối chiếu scope: `outputs/.staging/step2_local_20261219_135436/diagnostic/`; 40 candidate và 200/200 fold hợp lệ. Đây là run diagnostic để kiểm tra notebook, không thay báo cáo kết hợp hiện tại.
- Báo cáo tổng hợp hiện tại: `UPDATE_SUMMARY.md`.
- Thiết kế Step 2 hiện tại: `docs/design/03_STEP2_CHON_MO_HINH.md`.
- Bảng hiện tại: `outputs/.staging/combined_20261218_232912/diagnostic/tables/`.
- Hình/report hiện tại: cùng thư mục `diagnostic/`, gồm `report_step2.html` và thư mục `figures/`.
- Notebook local và Colab hiện tại: `notebooks/02_Model_Selection.ipynb` và `notebooks/02_Model_Selection_Colab.ipynb`. Sau cập nhật scope comparison, mỗi notebook có 13 cell/5 code cell; local đã chạy, Colab chưa chạy. Notebook kết hợp có 24 cell/9 code cell đã chạy.
- Các notebook Step 2 hiện tại là bản source-driven được sinh lại; không phải notebook 108 cell đã duyệt ở mốc cũ.

## 2. Quyết định và cấu hình đã duyệt

Quyết định mô hình được giữ trong cả hai mốc:

```python
K_CHOSEN = 4
COV_CHOSEN = "full"
```

Cấu hình GMM được dùng ở mốc notebook cũ:

```python
K_RANGE = range(1, 11)
COV_TYPES = ("full", "tied", "diag", "spherical")
N_INIT = 20
INIT_PARAMS = "kmeans"
SEED = 42
REG_COVAR = 1e-5
TOL = 1e-3
MAX_ITER = 300
CV_FOLDS = 5
BORDER_THRESHOLD = 0.8
```

Thiết kế chung giữ nguyên các công thức BIC, AIC, ICL-MAP, uncertainty và quy tắc: không dùng Test, nhãn churn, Silhouette hoặc 1-SE để chọn mô hình. ΔBIC chỉ được so sánh trong cùng covariance type.

## 3. Kết quả đã lưu trong notebook chat cũ

### Model selection

| Tiêu chí | Candidate thắng | Giá trị |
|---|---|---:|
| BIC thấp nhất | K=8/full | 19.266,049948 |
| AIC thấp nhất | K=8/full | 18.937,062037 |
| ICL-MAP thấp nhất | K=4/full | 20.301,116674 |
| CV mean LL cao nhất, chỉ covariance full | K=10/full | −1,170142989 |
| Mean uncertainty thấp nhất, K≥2 | K=2/spherical | 0,000120464 |

### Chẩn đoán K=4/full

| Metric | Giá trị |
|---|---:|
| BIC | 19.956,927827 |
| AIC | 19.795,933743 |
| ICL-MAP | 20.301,116674 |
| CV mean LL | −1,221649987 |
| CV SD giữa fold | 0,036270614 |
| Mean uncertainty | 0,018198157 |
| P10 max responsibility | 0,971720013 |
| Border ratio | 0,033329219 |
| Cụm MAP nhỏ nhất | 540 / 8.101 |
| Số vòng fit | 6 |

### Kết quả và kiểm chứng notebook cũ

- Checkpoint Train có shape `(8101, 2)`, StandardScaler, seed 42, `STRATIFY=False`.
- Checksum checkpoint và dataset khớp metadata.
- 40/40 candidate GMM hợp lệ, không warning.
- 50/50 fold CV hợp lệ, không warning.
- Smoke test hội tụ.
- Kiểm chứng số tham số, BIC/AIC so với sklearn, ICL-MAP, posterior, CV, ranking và artifact đều thành công.
- Notebook có 108 cell. 72/72 code cell đã chạy, không có error output.
- Artifacts trong `outputs/diagnostic/notebook_step2/898800884f21/`, không publish official.

Notebook cũ đề xuất giữ K=4/full, tương thích với quyết định đã duyệt. BIC/AIC và CV ưu tiên K cao hơn, trong khi ICL-MAP và diagnostics độ rõ cụm hỗ trợ K=4.

## 4. Kết quả của repository hiện tại

Theo `UPDATE_SUMMARY.md` và artifact trong run `combined_20261218_232912`:

| Tiêu chí | Candidate thắng hiện tại | Giá trị |
|---|---|---:|
| BIC thấp nhất | K=8/full | 19.266,049948 |
| AIC thấp nhất | K=8/full | 18.937,062037 |
| ICL-MAP thấp nhất | K=4/full | 20.301,116674 |
| CV mean LL cao nhất trên toàn grid | K=10/full | −1,170142989 |
| Mean uncertainty thấp nhất, K≥2 | K=2/spherical | 0,000120464 |

### Phạm vi CV thay đổi

Notebook cũ tính CV cho 10 model `full`:

```text
10 K × 5 fold = 50 fold
```

Repository hiện tại tính CV cho đủ 40 tổ hợp:

```text
10 K × 4 covariance × 5 fold = 200 fold
```

Mỗi fold fit preprocessing trên fold-train. Bản hiện tại có thể so sánh CV giữa covariance types. Dù vậy, winner CV hiện tại vẫn là K=10/full.

Đã đối chiếu trực tiếp CSV: 50 dòng `full` của run hiện tại khớp chính xác 50 dòng CV lịch sử (`mean_log_likelihood`, kích thước fold, hội tụ, số vòng và trạng thái hợp lệ đều bằng nhau). Mười candidate `full` khớp BIC, AIC, ICL-MAP, CV mean/SD và mean uncertainty. P10, border ratio và kích thước cụm nhỏ nhất khớp với K≥2. Riêng K=1, notebook cũ ghi P10=1, border=0, min-cluster=8.101; implementation hiện tại ghi các chỉ số phân khúc này là NA vì K=1 không tạo phân khúc. Đây là khác biệt quy ước chẩn đoán, không phải khác biệt fit hay đổi winner. Run hiện tại mở rộng CV bằng 150 fold cho ba covariance còn lại.

### Bằng chứng K=4/full ở lượt hiện tại

Kết quả hiện tại khớp với notebook cũ đến độ chính xác được báo cáo:

- BIC: `19.956,927827`.
- CV mean LL: `−1,221649987`.
- CV SD: `0,036270614`.
- Mean uncertainty: `0,018198157`.
- P10 max posterior: `0,971720013`.
- Border ratio: `0,033329219`.
- Cụm nhỏ nhất: `540/8.101`.
- Candidate/fold hợp lệ: `40/40`, `200/200`.

Run hiện tại ghi `proposal.status="pending_review"`. Điều đó có nghĩa proposal được lưu như bằng chứng để người dùng review. Nó không tự thay đổi quyết định K=4/full đã duyệt.

## 5. Diễn giải khác biệt giữa hai phiên bản

| Chủ đề | Bản chat cũ | Repository hiện tại | Ý nghĩa khi cập nhật |
|---|---|---|---|
| CV scope | Chỉ `full` | Cả 4 covariance | Dùng artifact hiện tại để so sánh covariance qua CV. Không trộn hai bảng CV như thể chúng cùng scope. |
| Số fold | 50 | 200 | Chỉ số BIC/AIC/ICL của grid vẫn dựa cùng 40 model; CV hiện tại có độ phủ rộng hơn. |
| Phần dữ liệu chung | 50 fold `full`; 10 candidate `full` | Lọc `full` từ 200 fold; lọc `full` từ 40 candidate | CV, fit metrics, mean uncertainty và certainty metrics K≥2 khớp chính xác. K=1 có quy ước NA mới cho P10/border/min-cluster; winner không đổi. |
| Winners | BIC/AIC=8/full; ICL=4/full; CV=10/full; uncertainty=2/spherical | Trùng các winner | Kết luận tổng thể được xác nhận; bằng chứng hiện tại mạnh hơn cho so sánh covariance bằng CV. |
| Artifact và report | Notebook local, CSV/PNG/JSON riêng | Notebook local/Colab, report HTML, output staging kết hợp | Dùng `UPDATE_SUMMARY.md` và run staging hiện tại làm trạng thái repo mới nhất. Giữ artifacts cũ để truy nguyên chat trước. |
| Kiểm thử | Notebook inline validation; test Step 2 cũ báo 60 passed | 91 test B1/B2 targeted passed; notebook kết hợp 9 code cell chạy | Đây là phạm vi kiểm thử khác nhau. Không cộng hai con số test. |

## 6. Chi tiết implementation đã làm ở mốc cũ

Notebook cũ tái sử dụng source B1/B2 đã tồn tại, không viết lại source. Các function trọng tâm:

| Module | Function/đầu ra |
|---|---|
| `src/step1_preprocessing/checkpoint.py` | `read_train_checkpoint` đọc Train và metadata đã duyệt |
| `src/shared/models.py` | `make_gmm` tạo model theo cấu hình, `icl_map` dùng chung |
| `src/step2_model_selection/grid.py` | `count_params`, `grid_bic` |
| `src/step2_model_selection/criteria.py` | `icl_map`, `assignment_certainty`, `cv_loglik`, `criteria_table` |
| `src/step2_model_selection/pick_k.py` | `pick_k` trả winners, comparison và proposal |
| `src/step2_model_selection/figures.py` | BIC grid, ΔBIC, BIC/ICL, covariance geometry, selection metrics |
| `src/shared/style.py` | Style hình và `draw_ellipse` |
| `src/shared/numbers.py` | `NumberStore` với `official=False` |

Helper chỉ nằm trong notebook: AIC plot, BIC heatmap, covariance adapter để vẽ, ellipse từ model đã fit, xuất metadata và bảng diagnostic.

Notebook cũ không có `%%writefile`, không ghi đè notebook gốc, không sửa source và không chạy Step 3. Output hình và bảng đi vào folder theo run ID.

## 7. Điểm cần lưu ý khi cập nhật từ bản chat cũ

1. Lấy source, design doc, `UPDATE_SUMMARY.md` và artifact `combined_20261218_232912` làm hiện trạng mới nhất trong workspace.
2. Dùng notebook lưu tại `outputs/.staging/notebook_backup_before_b1b2_20261218_225713/02_Model_Selection.ipynb` và artifacts run `outputs/diagnostic/notebook_step2/898800884f21/` để truy xuất riêng nội dung và số liệu đã được duyệt trong chat cũ. Không nhầm đường dẫn notebook hiện tại với bản cũ.
3. Không thay đổi K=4/full khi chỉ đang đồng bộ tài liệu. Kết quả BIC/AIC/CV là các tiêu chí riêng và không ghi đè approval.
4. Giữ CV 200 fold của repo hiện tại làm bảng so sánh covariance mới nhất. CV 50 fold của notebook cũ vẫn có giá trị cho phạm vi `full`.
5. Không sao chép output `numbers.json` của run diagnostic sang output official.
6. Working tree hiện có nhiều thay đổi local. Tài liệu này được tạo riêng; các thay đổi hiện tại không bị reset, restore hoặc ghi đè.

## 8. Trạng thái được khôi phục

```text
Step 0: APPROVED
Step 1: APPROVED
Step 2 historical notebook: APPROVED
Step 2 current local notebook: UPDATED, 13 cells executed, no errors
Step 2 current Colab notebook: UPDATED, not run in a real Colab runtime
Step 2 model decision: K=4/full APPROVED
Current repository B2: CV across 40 candidates, 200 folds
Step 3: Đã có implementation trong workspace hiện tại; không thuộc phạm vi recovery Step 2
Official pipeline: Không chạy trong lần tạo tài liệu này
```

Nguồn số của bảng hiện tại: `UPDATE_SUMMARY.md`, `docs/design/03_STEP2_CHON_MO_HINH.md` và CSV trong run staging hiện tại. Nguồn số của bản chat cũ: notebook đã thực thi và các CSV/JSON của run `898800884f21`.

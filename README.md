# GMM–EM · Phân khúc khách hàng thẻ tín dụng (BankChurners)

Đồ án môn Toán cho Khoa học máy tính (CS115). Code cho B1/B2 nằm trong `src/`; B3–B5 và phụ lục là các bước tiếp theo của pipeline.

## Trạng thái cập nhật 18/12/2026

B1 và B2 đã được rà soát, cập nhật và chạy trên dữ liệu thật ở chế độ diagnostic. Bản notebook kết hợp B1+B2 chạy hết 9 code cell. B4, B5 và phụ lục vẫn có phần pipeline chưa triển khai; vì vậy kết quả diagnostic B1/B2 không phải output official của toàn đồ án và chưa được dùng làm số cuối cho slide.

| Phần | Trạng thái |
|---|---|
| B1 · Tiền xử lý | Đã kiểm tra dữ liệu, split 80/20 không stratify seed 42, EDA Train-only, so sánh scaler fit Train-only, checkpoint. |
| B2 · Chọn mô hình | Đã chạy đủ 40 tổ hợp K=1…10 × 4 covariance; CV 5-fold cho từng tổ hợp (200 fold). Không dùng Test, churn, Silhouette hoặc 1-SE để chọn mô hình. |
| B3 · Fit và chẩn đoán EM | Có implementation trước đó; lượt công việc này không chạy lại B3. |
| B4–B5 và phụ lục | Chưa hoàn thiện pipeline; xem `run_all.py` và các module tương ứng. |

Trong run diagnostic mới nhất, 40/40 candidate và 200/200 fold hợp lệ, hội tụ/đánh giá không có warning. BIC và AIC ưu tiên K=8/full; ICL-MAP ưu tiên K=4/full; CV mean LL ưu tiên K=10/full; mean uncertainty nhỏ nhất là K=2/spherical. Cấu hình đã duyệt K=4/full được giữ nguyên. Proposal diagnostic là K=4/full, `pending_review`; chưa tự động thay đổi quyết định hoặc publish kết quả official.

## Cài đặt và chạy

```powershell
pip install -r requirements.txt
python tools/run_step1_step2.py                 # run B1+B2 vào thư mục diagnostic mới
python tools/run_step1_step2.py --run-id review1 # đặt tên thư mục run riêng
pytest -q tests/test_step1_load_split.py tests/test_step1_eda.py tests/test_step1_scale.py tests/test_step1_pipeline_figures.py tests/test_step2_grid.py tests/test_step2_criteria.py tests/test_step2_pick_k.py tests/test_step2_pipeline_figures.py
python tools/build_notebook.py --build-step-notebooks
python tools/build_docs.py
```

Runner không ghi đè run cũ. Reports, CSV, figures, checkpoint, `numbers.json` diagnostic và `run_metadata.json` được lưu trong `outputs/.staging/<run-id>/diagnostic/`.

## Notebook

- `01_Data_Preprocessing.ipynb` và bản `_Colab`: B1.
- `02_Model_Selection.ipynb` và bản `_Colab`: B2.
- `GMM_EM_Step1_Step2.ipynb`: chạy kết hợp B1 rồi B2, tạo báo cáo trong run diagnostic mới.
- `GMM_EM_Colab_Updated.ipynb`: bản Colab kết hợp, gọi pipeline hiện tại và hiển thị fitted GMM từ cache Step 2.

Notebook import trực tiếp source trong `src/`; Colab có phần cấu hình project root và Google Drive. Notebook Colab mới đã sinh nhưng chưa chạy trên runtime Colab/Drive thật. Quy tắc chart và cách chuyển notebook xem tại `docs/design/09_CHARTS_AND_NOTEBOOK.md`. `GMM_EM_BankChurners.ipynb` là notebook pipeline tổng trước đó; file này không được thay thế trong lượt cập nhật B1/B2.

## Cấu trúc chính

```text
config.py
run_all.py
data/BankChurners.csv
src/
  shared/
  step1_preprocessing/
  step2_model_selection/
  step3_training/
  step4_evaluation/
  step5_posthoc/
  appendix/
notebooks/
outputs/
tools/
tests/
docs/
```

Chi tiết method và contract ở `docs/design/02_STEP1_TIEN_XU_LY.md` và `docs/design/03_STEP2_CHON_MO_HINH.md`. Kết quả lần chạy mới nhất được ghi ở `UPDATE_SUMMARY.md` và `CHANGELOG.md`.

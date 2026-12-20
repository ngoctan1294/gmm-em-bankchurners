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
pytest -q
python tools/build_step_notebooks.py            # tái sinh 2 notebook 3 lớp (Local & Colab)
python tools/build_docs.py
```

Runner không ghi đè run cũ. Reports, CSV, figures, checkpoint, `numbers.json` diagnostic và `run_metadata.json` được lưu trong `outputs/.staging/<run-id>/diagnostic/`.

## Mở trực tiếp trên Google Colab (nhánh `ep/step-1-and-step-2-cp-141227`)

Dự án giữ **duy nhất 2 notebook** theo kiến trúc **3 lớp độc lập** (Lớp 1: tính toán trong `src/step*/pipeline.py`; Lớp 2: biểu đồ trong `src/shared/style.py` + `src/step*/figures.py`; Lớp 3: nhận xét động, kết luận tổng hợp & báo cáo HTML tự chứa trong `src/shared/conclusions.py`):

| Notebook | Môi trường | Phạm vi | Mở trên Google Colab |
| :--- | :--- | :--- | :--- |
| `notebooks/GMM_EM_BankChurnersColab.ipynb` | Google Colab | Step 1 → Step 2 → Step 3 (tự đồng bộ `scikit-learn==1.10.0`, tự clone nhánh GitHub, `sync_and_reload()` không cần refit) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ngoctan1294/gmm-em-bankchurners/blob/ep/step-1-and-step-2-cp-141227/notebooks/GMM_EM_BankChurnersColab.ipynb) |
| `notebooks/GMM_EM_BankChurners.ipynb` | Local Python / Jupyter | Step 1 → Step 2 → Step 3 (cùng kiến trúc 3 lớp, chạy trực tiếp trong `.venv`) | — |

Tái sinh 2 notebook từ source:
```powershell
python tools/build_step_notebooks.py
```

Quy tắc chart xem tại `docs/design/09_CHARTS_AND_NOTEBOOK.md`.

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

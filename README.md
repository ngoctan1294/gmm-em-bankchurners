# GMM–EM · Phân cụm khách hàng thẻ tín dụng (Google Colab)

Đồ án môn **Toán cho Khoa học máy tính (CS115)**: phân cụm hành vi giao dịch khách hàng thẻ tín dụng (`BankChurners.csv`) theo 2 biến `Total_Trans_Ct` (Số lượt giao dịch) và `Total_Trans_Amt` (Tổng giá trị giao dịch) bằng mô hình **Gaussian Mixture Model (GMM – EM)** qua bốn bước: tiền xử lý, khóa covariance, chọn K và kiểm định mô hình cuối trên Test.

Nhánh `ep/build-google-colab-main` được tổ chức gọn nhẹ, tập trung hoàn toàn cho **Google Colab** (sử dụng phiên bản `scikit-learn` mặc định của Google Colab, không hard-code version).

## Cấu trúc thư mục

```text
gmm-em-bankchurners/
├── GMM_EM_Main_Colab.ipynb     # Notebook chính (chỉ lưu output bảng tham số tự do; các kết quả cần chạy lại)
├── data/
│   └── BankChurners.csv        # Bộ dữ liệu gốc (10,127 khách hàng)
├── modules/
│   ├── __init__.py
│   ├── chart_style.py          # Theme, màu, marker và vẽ ellipse 2σ
│   ├── charts_step1.py         # Biểu đồ Step 1 và đối chứng thang đo sau khi chọn K
│   ├── charts_step2.py         # Biểu đồ so sánh covariance, elbow/ΔBIC và fitted GMM với covariance đã khóa
│   ├── charts_step3.py         # Biểu đồ Step 4 (Winning-Restart Trace & Final Clusters)
│   ├── tables.py               # Các hàm tạo bảng tổng hợp & bảng hiển thị
│   └── conclusions.py          # Nhận xét học thuật động + xuất .md / .json / .html
└── gmm_results/                # Thư mục lưu toàn bộ kết quả khi chạy (không commit lên Git)
```

## Cách chạy trên Google Colab

### Cách 1: Chạy trực tiếp từ GitHub (khuyến nghị)
1. Mở `GMM_EM_Main_Colab.ipynb` trên Google Colab (qua **File → Open notebook → GitHub**, chọn nhánh `ep/build-google-colab-main`).
2. Chạy **Runtime → Run all**.
3. Cell `0.1` sẽ tự động đồng bộ `modules/*.py` và `data/BankChurners.csv` từ GitHub raw vào `/content/GMM_EM_Colab` nếu Google Drive chưa có sẵn thư mục dự án.

### Cách 2: Chạy qua Google Drive
1. Upload thư mục dự án (gồm `GMM_EM_Main_Colab.ipynb`, `data/`, `modules/`) lên `MyDrive/GMM_EM_Colab/`.
2. Mở `GMM_EM_Main_Colab.ipynb` bằng Google Colab. Ở Cell `0.1` đặt `MOUNT_DRIVE_IN_COLAB = True` (gắn Drive) và `SYNC_GITHUB_MODULES_IN_COLAB = False` (không để bản GitHub ghi đè `modules/` trên Drive), rồi chạy **Run all**.
3. Khi chỉnh sửa màu/nhãn biểu đồ trong `modules/charts_step*.py`, bảng trong `modules/tables.py`, hoặc văn phong trong `modules/conclusions.py`, chỉ cần gọi `reload_modules()` rồi chạy lại cell cần xem mà không phải Restart runtime.

## Cách chạy Local (VS Code / IDE trên Windows)

### 1. Cấu hình môi trường Python (`.venv`)
Dự án sử dụng môi trường ảo tại `gmm-em-bankchurners\.venv\Scripts\python.exe` (đã cài sẵn `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `joblib`, `ipykernel`, `nbclient`...).

- **Khuyến nghị**: Mở trực tiếp thư mục `gmm-em-bankchurners/` làm workspace trong VS Code để IDE tự nhận cấu hình tại `.vscode/settings.json`:
  ```json
  {
    "python.defaultInterpreterPath": "${workspaceFolder}/.venv/Scripts/python.exe",
    "python.terminal.activateEnvironment": true
  }
  ```
- **Nếu mở từ thư mục cha (`GMM_EM_Project_Main`)**:
  - Đặt cấu hình `.vscode/settings.json` ở thư mục cha trỏ tới:
    ```json
    {
      "python.defaultInterpreterPath": "${workspaceFolder}/gmm-em-bankchurners/.venv/Scripts/python.exe",
      "python.terminal.activateEnvironment": true
    }
    ```
  - Trong notebook `GMM_EM_Main_Colab.ipynb`, nhấn **Select Kernel** (góc trên bên phải) → chọn đúng interpreter:
    ```text
    gmm-em-bankchurners\.venv\Scripts\python.exe
    ```
    *(Tránh chọn Python toàn cục vì thiếu thư viện sẽ báo `ModuleNotFoundError`.)*

### 2. Chạy Notebook ở Local
- **Trong VS Code / IDE**:
  1. Đảm bảo đã chọn Kernel là `gmm-em-bankchurners\.venv\Scripts\python.exe`.
  2. Chạy từ đầu bằng **Run All** (bắt buộc chạy Cell `0.1` trước các chương sau).
  3. Nếu `Path.cwd()` không nằm trong `gmm-em-bankchurners/` (ví dụ đang đứng ở thư mục cha), Cell `0.1` sẽ không thấy `modules/chart_style.py` và tự fallback tải GitHub; khi đó hãy đặt ở Cell `0.1`:
     ```python
     WORK_DIR_OVERRIDE = r"<đường_dẫn_tới>\gmm-em-bankchurners"
     ```
- **Chạy toàn bộ Notebook qua PowerShell (không cần mở giao diện Notebook)**:
  ```powershell
  Set-Location gmm-em-bankchurners
  .\.venv\Scripts\python.exe -c "import nbformat; from nbclient import NotebookClient; nb = nbformat.read('GMM_EM_Main_Colab.ipynb', as_version=4); NotebookClient(nb, timeout=300, kernel_name='python3').execute(); print('DONE')"
  ```
- **Kích hoạt `.venv` trong PowerShell** (khi cần cài gói hoặc chạy lệnh Python):
  ```powershell
  .\gmm-em-bankchurners\.venv\Scripts\Activate.ps1
  ```

## Quy ước thực nghiệm chính
- **Phân chia Train / Test (80/20)**: `random_state = 42`, `shuffle = True`, `stratify = y` theo cột `Attrition_Flag` để giữ tỷ lệ Churn (~16.07%) đồng nhất trên cả Train và Test. Nhãn `Attrition_Flag` **chỉ dùng để phân tầng tập**, tuyệt đối không đưa vào huấn luyện GMM.
- **Tiền xử lý**: `StandardScaler` fit duy nhất trên `X_train` (trong 5-fold CV fit độc lập theo từng training fold).
- **Siêu tham số GMM–EM**: `n_init = 20`, `reg_covar = 1e-5`, `tol = 1e-3`, `max_iter = 300`, `init_params = "kmeans"`, `K = 1..10`, 4 cấu trúc covariance (`full`, `tied`, `diag`, `spherical`); 5-fold CV chạy trên mọi cấu hình (200 lượt fit).
- **Sản phẩm đầu ra** trong `gmm_results/`: toàn bộ bảng `.csv`, biểu đồ `.png`, kết luận `conclusions_step1_to_step4.md`, `conclusions_summary.json`, báo cáo tự chứa `GMM_EM_Report.html` và gói nén `gmm_results_step1_to_step4_bundle.zip`.

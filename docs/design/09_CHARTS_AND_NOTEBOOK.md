# Chart design và notebook B1/B2

Tài liệu này định nghĩa cách trình bày hình và cách nối notebook Colab với source hiện tại. Source `src/` là nơi chứa thuật toán; notebook chỉ gọi pipeline, đọc artifact và trình bày kết quả.

## Quy tắc thiết kế chung

- Dùng `src/shared/style.py` cho font, nền, lưới, màu, độ phân giải và lưu file. Gọi `style.save_fig()` để tất cả hình vào đúng thư mục output của run.
- Tiêu đề ghi rõ đại lượng, tập dữ liệu và đơn vị/hệ tọa độ. Trục dùng tên feature dễ đọc; thêm số lượng mẫu khi cần diễn giải quy mô.
- Mỗi hàm `figures.py` chỉ nhận dữ liệu hoặc model đã tính. Không fit scaler/GMM/K-Means bên trong hàm vẽ.
- Dấu sao hoặc highlight chỉ đánh dấu cực trị/decision đã cấu hình để người đọc nhận ra. Chúng không tự duyệt một proposal.
- Giữ độ chính xác đầy đủ trong CSV và phép tính. Làm tròn chỉ ở nhãn hoặc report.
- Ghi rõ giới hạn diễn giải: tương quan không phải nhân quả; StandardScaler không biến phân phối thành Gaussian; ellipse covariance không phải biên phân lớp.

## Step 1 · Tiền xử lý

### EDA trên Train

`src/step1_preprocessing/figures.py::plot_eda(X_train)` dùng histogram từng feature và scatter hai feature ở đơn vị gốc. Bin histogram dùng quy tắc Freedman–Diaconis. Dữ liệu Test không tham gia EDA.

### So sánh phép scale

`plot_scalers(X_train, transformed)` trình bày Raw, Standard, MinMax và Robust trên cùng các quan sát Train trong lưới 2×2. Mỗi panel giữ đơn vị riêng của phép biến đổi; caption nói rõ điều này. Hình chỉ so sánh ảnh hưởng lên thang đo và hình học, không cho điểm mô hình hoặc quyết định scaler.

B1 không chạy GMM/K-Means/ARI để chọn scaler. Chỉ StandardScaler đã duyệt được fit trên Train rồi dùng để transform Test.

## Step 2 · Chọn mô hình

- **BIC theo K và covariance:** bốn đường trên cùng hình, điểm lỗi/không hợp lệ để trống. Dấu sao đánh dấu BIC nhỏ nhất trong grid hiện tại; không coi đó là quyết định đã duyệt.
- **ΔBIC:** tính `BIC(K−1) − BIC(K)` riêng trong từng covariance, vẽ đường 0 làm mốc. `K=1` không có giá trị trước đó nên để NA và không vẽ.
- **BIC và ICL-MAP:** hai panel với thang riêng. Mỗi panel đánh dấu minimum thực tế của tiêu chí đó; không gộp hai tiêu chí thành một điểm.
- **AIC, CV và uncertainty:** CV hiển thị mean validation log-likelihood ± sample SD giữa folds (`ddof=1`), không gọi SD là SE. Uncertainty không xếp hạng `K=1`; P10, border ratio và minimum cluster size không định nghĩa cho K=1 nên để NA.
- **Covariance schematic:** hình `plot_cov_types()` là minh họa hình học, không lấy từ dữ liệu BankChurners hay model đã fit; caption phải ghi rõ schematic.
- **Fitted GMM:** hai hình tùy chọn lấy estimator từ `grid["models"]`: (1) các K của covariance `full`; (2) các covariance tại `K_CHOSEN`. Cùng Train và cùng giới hạn trục trong các panel so sánh. Màu và marker biểu thị nhãn MAP của model tương ứng; dấu X là mean; ellipse là contour 2σ của covariance, không phải ranh giới dự đoán. Component được xếp theo mean feature cuối chỉ để màu/nhãn dễ theo dõi; không đổi component hoặc kết quả model. Hình K-grid chỉ để quan sát, không quyết định K.

## Luồng code

1. B1 `pipeline.run(ctx, store)` load/audit, positional split, tính EDA và các scaler, fit scaler đã duyệt trên Train, rồi lưu bảng/hình/checkpoint.
2. B2 `pipeline.run(ctx, store)` fit grid K×covariance một lần, reuse cache trong criteria/pick_k/figures. CV dùng cùng folds cho mọi candidate và fit scaler riêng trên từng fold-train.
3. Hình fitted GMM chỉ được tạo nếu notebook đặt `include_fitted_visualizations=True`. Hàm vẽ dùng Z_train và cache đã fit; không refit.
4. Pipeline giữ proposal `pending_review` và quyết định đã duyệt trong config riêng. Chart không sửa config, không mở Test và không dùng churn/Credit_Limit.
5. Hai notebook source-driven duy nhất theo kiến trúc 3 lớp là `notebooks/GMM_EM_BankChurners.ipynb` (Local) và `notebooks/GMM_EM_BankChurnersColab.ipynb` (Colab); notebook không nhúng bản sao thuật toán.

## Khi chuyển notebook đính kèm

Notebook cũ là đầu vào để đối chiếu, không phải lệnh thay đổi project. Một số cell cần được chuyển theo quy ước hiện tại:

- Bỏ đối chứng ARI GMM/K-Means khỏi B1.
- CV cả 40 ứng viên (10 K × 4 covariance × 5 folds = 200 rows), không giữ chỉ `full`/50 folds.
- Bỏ quy tắc elbow tự động chọn K/covariance. Giữ bảng winner theo từng tiêu chí và trạng thái proposal cần review.
- Không fit lại hoặc lưu `joblib` model ngoài cache/pipeline của project.
- Giữ các hình GMM thực nghiệm theo quy tắc ở trên; biểu diễn chúng như minh họa trên Train, không như quyết định chọn mô hình.

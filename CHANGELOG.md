# Changelog

Ghi mọi thay đổi sau khi chốt v1.0, kèm danh sách khóa số liệu bị ảnh hưởng.

## v0.9 — 18/12/2026 · Review, cập nhật và chạy lại B1/B2
- Giữ nguyên split đã duyệt 80/20, shuffle, `STRATIFY=False`, seed 42; StandardScaler fit Train-only; K=4/full vẫn là quyết định đã duyệt.
- B1 audit schema/chất lượng, kiểm tra alignment và partition; đơn giản hóa EDA/scaler theo scope hiện tại. Bỏ KDE peak sensitivity, mô hình đối chứng GMM/K-Means và ARI khỏi quy trình B1; không thay dữ liệu nguồn.
- B2 chạy toàn bộ K=1…10 × 4 covariance; 40 candidate và CV 5-fold trên mọi candidate (200 fold). Bảng báo likelihood, BIC/AIC/ICL-MAP, certainty, CV, hội tụ và chẩn đoán; ΔBIC chỉ so trong cùng covariance. Không dùng Test, churn, Silhouette hoặc 1-SE để chọn.
- Thêm runner diagnostic mới, provenance/hash nguồn+dữ liệu, hai HTML report riêng, NumberStore projection và công cụ sinh bốn notebook B1/B2 cùng notebook kết hợp. Notebook kết hợp chạy hết 9 code cell. Colab được sinh nhưng chưa chạy trên runtime thật.
- Kết quả: dataset 10.127×21; Train/Test 8.101/2.026; không có missing/nonfinite/duplicate trong các kiểm tra dữ liệu; 40/40 candidate và 200/200 fold hợp lệ, không warning. BIC/AIC winner 8/full; ICL-MAP winner 4/full; CV LL winner 10/full; uncertainty winner 2/spherical. Proposal K=4/full giữ trạng thái `pending_review`; quyết định đã duyệt không đổi.
- Artifacts diagnostic: `outputs/.staging/combined_20261218_232912/diagnostic/`. Có `report_step1.html`, `report_step2.html`, CSV, figures, checkpoint, metadata và số diagnostic; không publish `outputs/numbers.json` official.
- Khóa số: giữ `b2.full.k{K}.*`, đồng thời ghi thêm `b2.{covariance}.k{K}.*` cho toàn grid. Không ghi đè số official. Contract B1 giữ X/indices/scaler/Z/churn/Credit_Limit để các bước sau dùng; B3 không được chạy lại.
- Kiểm chứng: 91 test B1/B2 targeted passed; notebook kết hợp 9/9 code cell chạy thành công. `git diff --check` sạch sau khi dọn whitespace cuối `config.py`; Git có thể hiện cảnh báo chuẩn hóa LF→CRLF trên một số file.

## v0.8 — 18/12/2026 · Hoàn thiện diễn giải và kiểm chứng B1
- Bổ sung thống kê mô tả Pandas, tham số `shuffle`, diễn giải thực tế sau kiểm tra dữ liệu, split, Pearson/Spearman, skewness, KDE, hội tụ và ARI.
- Hiển thị thuộc tính thật của `StandardScaler`, bảng trước/sau trên Train/Test và giải thích vì sao Test không cần có mean 0, std 1.
- Bổ sung giải thích toán học về khoảng cách, covariance, Jacobian và giới hạn ARI; thêm `run_metadata.json` ghi feature order, split, scaler, hash dữ liệu/chỉ số và phiên bản thư viện.
- Chạy sạch notebook local và notebook Colab theo nhánh local: toàn bộ cell hoàn tất. Lưu kết quả notebook local và 14 artifact tại `outputs/diagnostic/step1_supporting_20261218_final/`; notebook Colab tạo 20 artifact trong thư mục kiểm chứng tạm. Runtime Colab/Drive thật chưa được kiểm tra.
- Slide number keys bị ảnh hưởng: không có; các artifact chỉ ở chế độ diagnostic.

## v0.7 — 18/12/2026 · Step 1 notebook integration
- Bổ sung setup local/Colab với Google Drive tùy chọn, đường dẫn project/CSV/output/checkpoint có thể cấu hình và báo phiên bản thư viện.
- Đồng bộ mã nguồn B1 vào notebook Step 1 bằng các ô `%%writefile`; thêm bảng tham số, phần kết luận và handover sang Step 2.
- Giữ nguyên quyết định split/scaler, logic tiền xử lý và contract checkpoint Train. Điều chỉnh đường dẫn checkpoint Colab để tương thích `outputs/checkpoints/<mode>/train/` của notebook Step 2.
- Thêm công cụ `tools/build_step1_notebooks.py` và lệnh đồng bộ source B1 riêng trong `tools/build_notebook.py`.
- Slide number keys bị ảnh hưởng: không có; không tạo artifact thực nghiệm mới trong repo.
- Kiểm chứng: cấu trúc notebook/source-cell sync đã được rà; chưa chạy notebook thật trên Colab.

## v0.1 — 14/12/2026
- Dựng khung code base (chưa cài đặt thuật toán).
- Tổ chức src/ theo component: mỗi bước một thư mục (step1–step5, appendix) + shared/.
- Thêm tools/build_notebook.py: sinh notebook từ src/.
- Thêm tools/build_docs.py và docs/CODE_GUIDE.html: hướng dẫn từng file, từng hàm.

## v0.2 — 15/12/2026 · Step 0
- Hoàn thiện lõi EM NumPy với kiểm tra input, covariance xác định dương, xử lý cụm rỗng và quy ước likelihood history; thêm test số học.
- Chuẩn hóa model factories, ICL-MAP và thứ tự cụm không mutate estimator; làm NumberStore từ chối NaN/Infinity và lưu null kèm lý do.
- Thêm output routing cho official/fast/diagnostic/partial; khóa official theo gate split/scaler/model, staging/publish và run_metadata.json có provenance.
- Cập nhật test liên quan: 34 passed, 3 skipped; chưa chạy pipeline và chưa tạo numbers/tables/figures official.
- Sinh lại docs/CODE_GUIDE.html. Sinh notebook candidate để đối chiếu; notebook đang có thay đổi local chưa commit nên chưa đồng bộ đè tại chỗ.
- Slide number keys bị ảnh hưởng: không có; chưa phát sinh numbers.json mới.

## v0.3 — 15/12/2026 · Step 1
- Hoàn thiện B1 load/validate dữ liệu, positional split đã chốt `STRATIFY=False`, EDA Pearson/Spearman, skewness hiệu chỉnh và KDE có sensitivity theo bandwidth/prominence.
- Thêm Raw/StandardScaler/MinMaxScaler/RobustScaler fit Train-only; đối chứng GMM/K-Means K=4 trên cùng Train, ARI pairwise, diagnostics và bảng thống kê scale. Chốt StandardScaler; đồng bộ `N_INIT=20` theo Master Prompt.
- Hoàn thiện figures B1 và pipeline: Test chỉ transform một lần bằng scaler đã chọn; lưu split/EDA/KDE/preprocessing artifacts theo output mode. Bổ sung scaler/KDE settings vào run metadata snapshot.
- Kiểm tra liên quan: 60 passed, 2 skipped; B1 diagnostic trên Train=8101/Test=2026, không chạy pipeline đầy đủ hay official. Diagnostic artifacts có 6 CSV và 3 hình; chưa phát sinh numbers.json official.
- Sinh CODE_GUIDE.html và notebook candidate riêng trong outputs/.staging; 47/47 cell %%writefile khớp source. Notebook chính giữ nguyên diff local; candidate chưa execute.
- Slide number keys bị ảnh hưởng: không có khóa NumberStore mới do chưa xác minh mapping chi tiết; không có numbers.json official mới.

## v0.4 — 15/12/2026 · Step 2
- Hoàn thiện grid 40 tổ hợp K và covariance, đếm tham số, BIC/AIC thủ công đối chiếu sklearn, ICL-MAP và uncertainty.
- Thêm CV 5 fold với scaler fit riêng trên fold-train, bảng tiêu chí, chẩn đoán gán cụm và so sánh ứng viên theo từng tiêu chí.
- User đã chốt K=4/full sau review Train. BIC/AIC ưu tiên K=8/full, CV ưu tiên K=10/full, ICL-MAP ưu tiên K=4/full trong grid hợp lệ.
- Ghép pipeline B2, xuất bảng CSV, năm hình và NumberStore theo output mode. Đồng bộ gate split/scaler/model với các quyết định Step 1 và Step 2 đã duyệt.
- Kiểm tra Step 2 có 60 passed, 0 failed, 0 skipped. B2 diagnostic có 40/40 grid và 50/50 fold hợp lệ, lưu tại outputs/.staging/step2-2d-review-9a1c3d66bf84.
- Slide number keys bị ảnh hưởng gồm b2.full.k{1..10}.{bic,aic,icl_map,cv_mean_ll,mean_uncertainty,border_ratio}. Kết quả review có official=false.
- Sinh lại CODE_GUIDE và notebook candidate trong outputs/.staging để bảo toàn chỉnh sửa local của notebook chính. Candidate chưa execute.

## v0.5 — 15/12/2026 · Đồng bộ notebook Step 1
- Thêm hình tâm và ellipse covariance 2σ từ GMM đối chứng đã fit; pipeline lưu hình bổ sung theo output mode.
- Thêm checkpoint Train phiên bản 1 gồm X_train, Z_train và metadata scaler, split, SHA-256. Reader kiểm tra checksum, shape, feature và phép biến đổi.
- Pipeline lưu checkpoint khi dùng StandardScaler đã chốt; cập nhật mô tả eda, preprocessing_contrast và b1_artifacts trong contract B1.
- Bổ sung định tuyến publish hai file checkpoint từ staging cùng các artifact official.
- Không thêm khóa NumberStore. Notebook tổng được sinh vào staging để giữ các thay đổi local của notebook chính.

## v0.6 — 16/12/2026 · Step 3 và xác minh N_INIT
- Xác minh lại Step 3 với `N_INIT=20`: GMM K=4/full trên Train 8.101 mẫu hội tụ sau 6 vòng; actual mean LL = -1.218981220999141; trace winning restart được xác minh, không có cảnh báo.
- Xác nhận pipeline Step 3 ghi `n_init_diagnostics.status="not_run"` theo quyết định không so sánh n_init khác; mọi mode giữ `N_INIT=20`.
- Đồng bộ Master Prompt và design docs đang dùng để bỏ yêu cầu/tiêu chí `n_init=40/50` và khẳng định `FAST_N_INIT=20` là alias. Giữ nguyên tài liệu backup lịch sử.
- Toàn bộ test suite: 168 passed, 3 skipped. Chạy full pipeline diagnostic trong staging riêng; B1–B3 hoàn tất, lượt chạy dừng ở Step 4 do `src/step4_evaluation/pipeline.py::run` còn `NotImplementedError`. Không publish official outputs.
- Artifact Step 3 nằm tại `outputs/.staging/verify-ninit20-full/diagnostic/`; chưa tạo numbers/metadata hoàn tất cho toàn pipeline vì Step 4 chưa chạy.
- Slide number keys bị ảnh hưởng: không có khóa official mới; lượt xác minh này chỉ ghi diagnostic artifacts.

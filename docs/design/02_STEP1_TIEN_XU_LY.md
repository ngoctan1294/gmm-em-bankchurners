# 02 · `src/step1_preprocessing/` — B1 · Tiền xử lý

**Mục tiêu:** đọc dữ liệu, chia Train/Test, chuẩn hóa Z-score (chỉ học trên Train), khám phá dữ liệu.
**Dữ liệu dùng:** toàn bộ để đọc và chia; sau khi chia, mọi phép học chỉ trên Train.
**Slide:** 3, 20, 21, 22.

Thứ tự trong `pipeline.run`: `load` → `split` → `standardize` → `eda` → `zscore_contrast` → `figures`.

---

## `load.py`

### `load() -> dict`
- **Làm gì:** đọc CSV, kiểm tra dòng trùng, tách các mảng cần dùng.
- **Thư viện:** `pandas.read_csv(config.DATA_CSV)`; `DataFrame.duplicated().sum()`.
- **Trả về:**
  | Khóa | Kiểu | Ghi chú |
  |---|---|---|
  | `df` | `DataFrame` 10.127 × 21 | bản gốc, giữ cho phụ lục |
  | `X` | `ndarray (10127, 2)` float | `df[config.FEATURES]` |
  | `churn` | `ndarray (10127,)` int | `(df.Attrition_Flag == "Attrited Customer")` |
  | `credit_limit` | `ndarray (10127,)` float | `df.Credit_Limit` |
  | `n_duplicates` | `int` | kỳ vọng **0** |
- **Không** xóa dòng trùng một cách máy móc: chỉ đếm và ghi số. Bộ dữ liệu không có dòng trùng.
- **Bỏ** cột `CLIENTNUM` (định danh) và hai cột `Naive_Bayes_Classifier_*` cuối file (rò rỉ nhãn) khỏi mọi phân tích.

---

## `split.py`

### `split(X, y) -> (idx_train, idx_test)`
- **Làm gì:** chia 80/20.
- **Thuật toán (khớp code gốc của nhóm, để tái lập số đã kiểm chứng):**
  ```
  perm = np.random.RandomState(config.SEED).permutation(N)
  n_test = ceil(config.TEST_SIZE * N)        # 2.026
  idx_test, idx_train = perm[:n_test], perm[n_test:]
  ```
- **Nếu `config.STRATIFY = True`:** dùng `sklearn.model_selection.train_test_split(np.arange(N), test_size=..., random_state=..., stratify=y)`. Số liệu sẽ khác bản không stratify (BIC k=4 = 19.934,6 thay vì 19.956,9).
- **Thư viện:** `numpy` (hoặc `sklearn.model_selection.train_test_split`).
- **Kỳ vọng:** 8.101 / 2.026; churn trên Test 16,14%.

---

## `scale.py`

### `standardize(X_train, X_test) -> (scaler, Z_train, Z_test)`
- **Công thức:** `z = (x − μ) / σ`, μ và σ (ddof = 0) tính **trên Train**.
- **Thư viện:** `sklearn.preprocessing.StandardScaler().fit(X_train)`; `transform` cả hai.
- **Kỳ vọng:** μ = (64,91; 4.402,99), σ = (23,55; 3.401,50); Test sau chuẩn hóa có mean (−0,0104; 0,0016), không đúng bằng 0 — dấu hiệu không rò rỉ.

### `zscore_contrast(X_train, n_init) -> dict`
- **Làm gì:** đối chứng trước/sau chuẩn hóa (Checklist #6).
- **Thuật toán:**
  ```
  Z = StandardScaler().fit_transform(X_train)
  nhãn_GMM_thô = make_gmm(4).fit(X_train).predict(X_train)
  nhãn_GMM_Z   = make_gmm(4).fit(Z).predict(Z)
  nhãn_KM_thô  = make_kmeans(4).fit_predict(X_train)
  nhãn_KM_Z    = make_kmeans(4).fit_predict(Z)
  ari_gmm = ARI(nhãn_GMM_thô, nhãn_GMM_Z); ari_kmeans = ARI(nhãn_KM_thô, nhãn_KM_Z)
  ```
- **Thư viện:** `sklearn.metrics.adjusted_rand_score`; `shared.models.make_gmm`, `make_kmeans`.
- **Kỳ vọng:** `ari_gmm ≈ 0,97`, `ari_kmeans ≈ 0,50`.
- **Diễn giải đúng:** GMM `full` gần như bất biến với phép co giãn tuyến tính (Mahalanobis tự điều chỉnh theo Σ); ARI chưa đúng bằng 1 chỉ vì `tol=1e-3` dừng sớm (với `tol=1e-10` ARI = 1). K-Means dùng khoảng cách Euclid nên bị biến Amt lấn át. Z-score vẫn cần cho khởi tạo K-Means, cho `reg_covar` và để đọc tham số.

---

## `eda.py`

### `correlation(X_train) -> dict`
- **Thư viện:** `scipy.stats.pearsonr`, `scipy.stats.spearmanr`.
- **Kỳ vọng:** Pearson 0,8077, Spearman 0,8797.
- **Lưu ý diễn giải:** tương quan cao **không** đủ để "bác bỏ K-Means" hay chứng minh cần `full` (một GMM `diag` 4 cụm vẫn tạo tương quan chung 0,77). Chỉ dùng để mô tả dữ liệu.

### `skewness(X_train) -> dict`
- **Công thức:** `skew = mean(((x − x̄)/s)³)`, s với ddof = 0.
- **Thư viện:** `scipy.stats.skew(x)` (mặc định `bias=True`, khớp công thức trên).
- **Kỳ vọng:** Ct ≈ 0,15; **Amt ≈ 2,05** (lệch phải mạnh). Kế hoạch slide đang ghi 1,66 — cần sửa.

### `kde_peaks(X_train, grid_size=512) -> dict`
- **Làm gì:** ước lượng mật độ một chiều cho từng biến và tìm các đỉnh.
- **Thuật toán:** `kde = scipy.stats.gaussian_kde(x)` (bandwidth Scott mặc định); đánh giá trên lưới đều `linspace(min, max, grid_size)`; đỉnh là điểm có mật độ lớn hơn hai điểm kề (`scipy.signal.find_peaks`).
- **Thư viện:** `scipy.stats.gaussian_kde`, `scipy.signal.find_peaks`.
- **Kỳ vọng:** Ct có 3 đỉnh (~40, 75, 114); **Amt có 4 đỉnh (~1.949; 4.340; 7.937; 14.564)**, khớp 4 tâm cụm.
- **Giới hạn:** số đỉnh phụ thuộc bandwidth; ghi rõ bandwidth đã dùng.

---

## `figures.py`

| Hàm | Hình | Slide | Ghi chú |
|---|---|---|---|
| `plot_eda(X_train, corr, skews)` → `s21_eda.png` | Histogram 2 biến (tiêu đề ghi độ lệch) + scatter Ct × Amt (tiêu đề ghi Pearson, Spearman) | 21 | scatter có alpha nhỏ (~0,2) vì 8.101 điểm |
| `plot_kde(peaks)` → `s21_kde_amt.png` | Đường KDE của Amt, đánh dấu 4 đỉnh | 21 | ghi giá trị đỉnh trực tiếp |
| `plot_zscore(X_train, Z_train)` → `s22_zscore.png` | Scatter trước/sau chuẩn hóa; ô "trước" hai trục cùng khoảng [0, max] | 22 | thấy rõ chênh lệch thang đo |

Thư viện: `matplotlib.pyplot`; dùng `shared.style.setup()` và `save_fig()`.

---

## `pipeline.py`

### `run(ctx, store) -> ctx`
1. `data = load.load()`; ghi `data.n_total`, `data.n_duplicates`, `data.churn_pct` (%).
2. `idx_train, idx_test = split.split(data["X"], data["churn"])`; ghi `split.n_train`, `split.n_test`, `split.churn_test_pct`.
3. `scaler, Z_train, Z_test = scale.standardize(...)`; ghi `scale.mean.{ct,amt}`, `scale.std.{ct,amt}`, `scale.test_mean.{ct,amt}` (trung bình Z trên Test, gần 0 nhưng không bằng 0).
4. `eda.correlation`, `eda.skewness`, `eda.kde_peaks`; ghi `eda.pearson`, `eda.spearman`, `eda.skew.{ct,amt}`, `eda.kde.n_peaks_amt`, `eda.kde.peak{i}_amt`; `eda.describe` cho bảng.
5. `scale.zscore_contrast(X_train, ctx["n_init"])`; ghi `zscore.ari_gmm`, `zscore.ari_kmeans`.
6. Ghi bảng `tables/describe_train.csv` (mean, std, min, median, max của Train).
7. Gọi `figures`.
8. Thêm vào `ctx`: `df, X, X_train, X_test, idx_train, idx_test, scaler, Z_train, Z_test, churn, credit_limit, eda`.

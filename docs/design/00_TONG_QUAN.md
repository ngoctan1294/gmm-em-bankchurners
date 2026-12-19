# 00 · Tổng quan thiết kế code

Tài liệu thiết kế chi tiết cho từng file và từng hàm, viết **trước khi code**. Khi viết code, docstring của hàm lấy ý từ đây.

| File | Nội dung |
|---|---|
| `00_TONG_QUAN.md` | Kiến trúc, quy ước, thư viện, kiểu dữ liệu chung |
| `01_SHARED.md` | `src/shared/`: kho số, theme hình, EM tự cài |
| `02_STEP1_TIEN_XU_LY.md` | B1 · đọc dữ liệu, chia Train/Test, Z-score, EDA |
| `03_STEP2_CHON_MO_HINH.md` | B2 · lưới Σ × k, BIC, ICL, CV, chọn k |
| `04_STEP3_HUAN_LUYEN.md` | B3 · refit, chẩn đoán, `n_init`, tái hiện bảng EM |
| `05_STEP4_KIEM_CHUNG.md` | B4 · Test, entropy, ARI, baseline K-Means |
| `06_STEP5_HAU_KIEM.md` | B5 · hồ sơ cụm, Wilson, Fisher, đặt tên cụm |
| `07_PHU_LUC.md` | Yeo–Johnson, bộ 5 biến, k 9–15 |
| `08_TESTS_VA_TOOLS.md` | Kiểm chứng cài đặt, công cụ kiểm số slide, sinh notebook và tài liệu |

---

## 1. Luồng chạy

```
run_all.py
  ├─ config.py                                   (cấu hình)
  ├─ store = NumberStore()                        (kho số cho slide)
  ├─ ctx = {"n_init": ...}
  ├─ ctx = step1_preprocessing.run(ctx, store)   B1 · chỉ học trên Train
  ├─ ctx = step2_model_selection.run(ctx, store) B2 · chỉ dùng Train
  ├─ ctx = step3_training.run(ctx, store)        B3 · refit trên Train
  ├─ ctx = step4_evaluation.run(ctx, store)      B4 · MỞ TEST lần duy nhất
  ├─ ctx = step5_posthoc.run(ctx, store)         B5 · bắt đầu dùng nhãn churn
  ├─ ctx = appendix.run(ctx, store)              phụ lục
  └─ store.save("outputs/numbers.json")
```

Mỗi bước là một package trong `src/`, tổ chức như component frontend:

| File | Vai trò |
|---|---|
| `__init__.py` | Chỉ `from .pipeline import run` |
| `pipeline.py` | `run(ctx, store) -> ctx`: gọi các phần theo thứ tự, ghi số, ghi bảng CSV, gọi `figures` |
| `<phần>.py` | Hàm thuần (pure function): nhận mảng, trả mảng/dict, **không** đọc/ghi file, **không** ghi `store` |
| `figures.py` | Nhận kết quả đã tính, vẽ và lưu hình; không tính toán lại |

**Quy tắc tách trách nhiệm:** chỉ `pipeline.py` được ghi `store`, ghi CSV và gọi `figures`. Các hàm còn lại là hàm thuần để dễ test.

---

## 2. Quy tắc dữ liệu (bắt buộc)

1. **Chia Train/Test trước mọi phép học.** Scaler, GMM, K-Means chỉ `fit` trên Train.
2. **Test chỉ dùng ở B4** (và B5 cho hậu kiểm). B1–B3 không được đọc `X_test` ngoài phép `transform`.
3. **Nhãn churn và `Credit_Limit` chỉ dùng ở B5.** Không đưa vào mô hình, không dùng để chọn k hay Σ.
4. **Trong CV, scaler fit lại trong từng fold.**
5. **Thứ tự cụm cố định:** sau mọi lần fit dùng cho báo cáo, sắp cụm theo trung bình `Total_Trans_Amt` (đơn vị gốc) tăng dần. Cụm 1 = chi thấp nhất, cụm 4 = chi cao nhất.

---

## 3. Thư viện

| Thư viện | Dùng cho | Hàm/lớp chính |
|---|---|---|
| `numpy` | Mảng, đại số tuyến tính | `np.linalg.slogdet`, `np.linalg.inv`, `np.linalg.eigvalsh`, `np.random.RandomState` |
| `pandas` | Đọc CSV, bảng kết quả | `pd.read_csv`, `DataFrame.to_csv` |
| `scipy` | Thống kê | `scipy.stats.pearsonr`, `spearmanr`, `skew`, `gaussian_kde`, `fisher_exact`, `scipy.special.logsumexp` |
| `scikit-learn` | Mô hình và chỉ số | `GaussianMixture`, `KMeans`, `StandardScaler`, `PowerTransformer`, `train_test_split`, `KFold`, `silhouette_score`, `adjusted_rand_score` |
| `matplotlib` | Hình | `pyplot`, `patches.Ellipse` |
| `python-pptx` | Đọc slide để kiểm số | `Presentation` |
| `nbformat`, `nbclient` | Sinh và chạy notebook | `nbformat.v4`, `NotebookClient` |
| `pytest` | Kiểm chứng | `pytest.approx` |

**Mô hình chính dùng `sklearn.mixture.GaussianMixture`.** EM tự cài (`shared/em_scratch.py`) chỉ dùng để kiểm chứng (khớp sklearn) và minh họa từng vòng (slide 12–14).

---

## 4. Cấu hình (`config.py`)

| Hằng số | Giá trị | Dùng ở |
|---|---|---|
| `FEATURES` | `["Total_Trans_Ct", "Total_Trans_Amt"]` | B1 |
| `TEST_SIZE`, `SEED`, `STRATIFY` | `0.2`, `42`, `False` | B1 |
| `K_RANGE`, `COV_TYPES` | `range(1, 9)`, 4 kiểu | B2 |
| `K_CHOSEN`, `COV_CHOSEN` | `4`, `"full"` | B3 |
| `N_INIT`, `FAST_N_INIT` | `20`, `20` (FAST là alias) | mọi mode fit GMM; không chạy đối chứng n_init khác |
| `INIT_PARAMS`, `REG_COVAR`, `TOL`, `MAX_ITER` | `"kmeans"`, `1e-5`, `1e-3`, `300` | mọi lần fit GMM |
| `CV_FOLDS` | `5` | B2 |
| `BORDER_THRESHOLD` | `0.8` | B2, B4 |
| `N_SEEDS_STABILITY` | `10` | B4 |

Mọi lần tạo `GaussianMixture` phải đi qua **một hàm dựng chung** (`shared/models.py::make_gmm`, xem `01_SHARED.md`) để không lệch cấu hình giữa các bước.

---

## 5. Kiểu dữ liệu `ctx`

| Khóa | Kiểu | Tạo ở | Dùng ở |
|---|---|---|---|
| `n_init` | `int` | `run_all` | mọi bước |
| `df` | `DataFrame` (10.127 × 21) | B1 | phụ lục |
| `X`, `X_train`, `X_test` | `ndarray (n, 2)` đơn vị gốc | B1 | B2, B5 |
| `idx_train`, `idx_test` | `ndarray[int]` | B1 | B5, phụ lục |
| `scaler` | `StandardScaler` | B1 | B3, hình |
| `Z_train`, `Z_test` | `ndarray (n, 2)` đã chuẩn hóa | B1 | B2–B4 |
| `churn` | `ndarray[int]` 0/1 (toàn bộ) | B1 | B5 |
| `credit_limit` | `ndarray[float]` (toàn bộ) | B1 | B5 |
| `eda` | `dict` | B1 | hình |
| `grid` | `DataFrame` 32 dòng | B2 | hình |
| `criteria` | `DataFrame` 8 dòng | B2 | hình |
| `k_choice` | `dict[str, int]` | B2 | báo cáo |
| `model` | `GaussianMixture` đã sắp cụm | B3 | B4, B5 |
| `diagnostics` | `dict` | B3 | báo cáo |
| `holdout`, `stability`, `kmeans` | `dict` | B4 | hình |
| `profile` | `DataFrame` 4 dòng | B5 | hình |
| `cluster_names` | `list[str]` | B5 | hình |

---

## 6. Quy ước khóa số liệu (`numbers.json`)

Khóa dạng `<bước>.<nhóm>.<tên>`, chữ thường, không dấu. Ví dụ:

| Khóa | Ví dụ giá trị | Slide |
|---|---|---|
| `data.n_total` | 10.127 | 3, 20 |
| `eda.skew.amt` | 2,05 | 21 |
| `bic.full.k4` | 19.956,9 | 24, B4 |
| `icl.full.k4` | 20.301,0 | 17, 24 |
| `holdout.test_ll` | −1,2383 | 28 |
| `profile.c1.churn_pct` | 31,4 | 26 |

Định dạng hiển thị kiểu Việt do `shared/numbers.py::fmt_vn` lo: dấu chấm hàng nghìn, dấu phẩy thập phân, dấu trừ `−`.

---

## 7. Kết quả B1/B2 diagnostic (18/12/2026)

Lượt chạy dùng split 80/20 không stratify, `seed=42`, `n_init=20`, `reg_covar=1e-5`. Đây là kết quả diagnostic của B1/B2; xem `outputs/.staging/combined_20261218_232912/diagnostic/` và `UPDATE_SUMMARY.md`. Không dùng run này làm output official cho slide.

| Đại lượng | Giá trị |
|---|---|
| Dataset | 10.127 dòng × 21 cột |
| Train / Test | 8.101 / 2.026 |
| Pearson r / Spearman ρ (Train) | 0,807723 / 0,879745 |
| Adjusted skew Amt (Train) | 2,047951 |
| BIC nhỏ nhất | K=8/full · 19.266,049948 |
| AIC nhỏ nhất | K=8/full · 18.937,062037 |
| ICL-MAP nhỏ nhất | K=4/full · 20.301,116674 |
| CV mean LL lớn nhất | K=10/full · −1,170142989 |
| Mean uncertainty nhỏ nhất (K≥2) | K=2/spherical · 0,000120464 |
| Grid / CV | 40/40 candidates và 200/200 folds hợp lệ; không warning |

Test LL, Silhouette Test và phân bố churn theo cụm không được tính trong lượt này; Test không được mở để chọn mô hình.

# 03 · `src/step2_model_selection/` — B2 · Chọn mô hình

**Mục tiêu:** chọn kiểu hiệp phương sai Σ (2A, lưới Σ × k) rồi chọn số cụm k (2B, bảng tiêu chí).
**Dữ liệu dùng:** chỉ Train (`Z_train`; riêng CV dùng `X_train` đơn vị gốc vì phải fit scaler theo fold).
**Slide:** 17, 18, 24, backup B4.

Thứ tự trong `pipeline.run`: `grid` → `criteria` → `pick_k` → `figures`.

**Lưu ý quan trọng:** mỗi ô (Σ, k) là **một lần chạy EM** để có log-likelihood rồi mới tính BIC/ICL. EM không chạy "sau khi chọn k" mà chạy **bên trong** việc chọn k (trả lời câu hỏi của cô). Sau khi chốt, B3 refit một lần nữa.

---

## `grid.py` — 2A · Lưới Σ × k

### `count_params(k, d, cov_type) -> int`
- **Công thức:** `p = (k − 1) + k·d + p_Σ`, với
  | Kiểu | p_Σ | p tại k=4, d=2 |
  |---|---|---|
  | `full` | k·d(d+1)/2 | 23 |
  | `tied` | d(d+1)/2 | 14 |
  | `diag` | k·d | 19 |
  | `spherical` | k | 15 |
- **Thư viện:** không. Phải khớp `GaussianMixture._n_parameters()` (dùng làm test).

### `grid_bic(Z_train, n_init) -> DataFrame (32 dòng)`
- **Thuật toán:**
  ```
  for cov in config.COV_TYPES:
      for k in config.K_RANGE:
          g = make_gmm(k, cov, n_init).fit(Z_train)
          dòng = {cov, k, p, ll_total = g.score(Z)·N, BIC = g.bic(Z), AIC = g.aic(Z),
                  ICL = icl_map(g, Z), converged = g.converged_, n_iter = g.n_iter_}
  ```
- **Công thức:** `BIC = −2·ℓ + p·ln N`; `AIC = −2·ℓ + 2p`; ℓ là tổng log-likelihood.
- **Thư viện:** `GaussianMixture.bic`, `.aic`, `.score`; `shared.models.icl_map`.
- **Kết quả kỳ vọng:** `full` có BIC thấp nhất ở mọi k ≥ 2; ô BIC nhỏ nhất toàn lưới là (`full`, 8) = 19.266; `diag` k=8 (19.834) thấp hơn `full` k=4 (19.957), nên **không** được nói "full luôn tốt nhất".
- **Thời gian:** ~0,6 phút với `n_init=50`.

### `cv_by_cov(X_train, k, n_init) -> dict` *(thêm vào grid.py)*
- **Làm gì:** CV log-likelihood cho 4 kiểu Σ tại k=4 (Checklist #5).
- **Thuật toán:** gọi `criteria.cv_loglik(X_train, k, cov, n_init)` cho từng kiểu.
- **Kỳ vọng:** full −1,2217 > tied −1,3333 > diag −1,3885 > spherical −1,6732.
- **Ghi chú:** tương đương `GridSearchCV(Pipeline([StandardScaler, GaussianMixture]), {"covariance_type": [...]}, cv=KFold(5))` với điểm mặc định là log-likelihood trung bình. Có thể dùng `GridSearchCV` để đúng chữ trong Checklist, kết quả như nhau.

---

## `criteria.py` — 2B · Tiêu chí theo k (Σ = full)

### `cv_loglik(X_train_raw, k, cov_type, n_init) -> (mean, std)`
- **Thuật toán:**
  ```
  for (tr, va) in KFold(5, shuffle=True, random_state=SEED).split(X_train_raw):
      sc = StandardScaler().fit(X_train_raw[tr])          # fit lại TRONG TỪNG FOLD
      g  = make_gmm(k, cov_type, n_init).fit(sc.transform(X_train_raw[tr]))
      điểm.append(g.score(sc.transform(X_train_raw[va])))  # LL trung bình mỗi mẫu
  return mean(điểm), std(điểm)                              # std với ddof = 0
  ```
- **Thư viện:** `sklearn.model_selection.KFold`, `StandardScaler`, `GaussianMixture.score`.
- **Ghi chú:** đây là CV log-likelihood (mật độ dự báo), **không** phải CV BIC. Log-likelihood trên phần kiểm định đã tự phạt mô hình quá phức tạp, không cộng thêm phạt BIC.

### `assignment_certainty(model, Z) -> dict`
- **Làm gì:** đo mức chắc chắn khi gán cụm.
- **Thuật toán:** `P = model.predict_proba(Z)`; `c = P.max(1)`.
  | Khóa | Công thức |
  |---|---|
  | `uncertainty` | `mean(1 − c)` |
  | `p10` | `percentile(c, 10)` |
  | `pct_below_08` | `mean(c < 0.8) · 100` |
  | `min_cluster_size` | `min(bincount(P.argmax(1)))` |
  | `entropy_norm` | `mean(−Σ_k P ln P / ln K)` (K>1) |
- **Thư viện:** `numpy`.
- **Kỳ vọng k=4:** uncertainty 0,0182; P10 0,9717; dưới 0,8: 3,33%; nhóm nhỏ nhất 540.

### `criteria_table(X_train, Z_train, n_init) -> DataFrame (8 dòng)`
- **Thuật toán:** với mỗi k = 1…8 (full): fit `make_gmm(k)` trên `Z_train`; tính BIC, AIC, ICL, `assignment_certainty`, Silhouette (k ≥ 2), `cv_loglik`. Sau đó thêm cột:
  - `dbic_prev = BIC(k−1) − BIC(k)` (dương = cải thiện) và `dbic_prev_pct`;
  - `dbic_min = BIC(k) − min BIC`.
- **Silhouette:** `sklearn.metrics.silhouette_score(Z_train, P.argmax(1))`. Với 8.101 điểm tính được trực tiếp (~0,5 GB bộ nhớ cho ma trận khoảng cách); nếu thiếu bộ nhớ dùng `sample_size=5000, random_state=SEED`.
- **Kỳ vọng (k=4):** BIC 19.956,9; ΔBIC so với k=3: 3.828,6 (16,1%); ICL 20.301,0; CV −1,2216; Silhouette 0,557.
- **Thời gian:** ~0,8 phút.

---

## `pick_k.py`

### `pick_k(table) -> dict[str, int]`
| Tiêu chí | Quy tắc | Kỳ vọng |
|---|---|---|
| BIC, AIC, ICL | argmin | 8, 8, **4** |
| CV | argmax `cv_mean` | 8 |
| 1-SE | k nhỏ nhất có `cv_mean ≥ cv_best − std_best/√5` (ESL tr. 244) | 6 (ngưỡng −1,1844) |
| Uncertainty | argmin, chỉ xét k ≥ 2 | 4 |
| Silhouette | argmax, chỉ xét k ≥ 2 | 3 |
| Điểm gãy cuối | k lớn nhất có `dbic_prev_pct ≥ 5%` (heuristic, ESL tr. 519) | 4 |

- **Không** trả về "k tốt nhất": k = 4 là quyết định có lý do, ghi ở `config.K_CHOSEN` và giải thích trong `LY_DO_CHON_K4.md`. Hàm này chỉ báo mỗi tiêu chí chọn gì.
- Thêm cảnh báo nếu `config.K_CHOSEN` khác ICL (để nhóm biết khi đổi dữ liệu).

---

## `figures.py`

| Hàm | Hình | Slide |
|---|---|---|
| `plot_bic_grid(grid)` | 4 đường BIC theo k (mỗi kiểu Σ một đường, `full` đậm) | 24 |
| `plot_dbic(criteria)` | Cột ΔBIC (so với k trước), tô bước 3→4 | 24 |
| `plot_bic_vs_icl(criteria)` | Hai biểu đồ cạnh nhau (không dùng 2 trục y): BIC theo k và ICL theo k, đánh dấu cực tiểu (8 và 4) | 17, 24 |
| `plot_cov_types()` | 4 ô minh họa dạng elip của 4 kiểu Σ trên dữ liệu thật k=4 | 18 |

Thư viện: `matplotlib`; `shared.style.draw_ellipse`.

---

## `pipeline.py`

### `run(ctx, store) -> ctx`
1. `grid = grid.grid_bic(Z_train, n_init)` → `tables/bic_grid_32.csv`; ghi `bic.<cov>.k<k>`.
2. `cv = grid.cv_by_cov(X_train, 4, n_init)` → ghi `cv.<cov>.k4`.
3. `criteria = criteria.criteria_table(...)` → `tables/criteria_k.csv`; ghi `icl.full.k*`, `dbic.*`, `cert.*`.
4. `k_choice = pick_k.pick_k(criteria)` → ghi `pick.<tiêu chí>`.
5. Gọi `figures`.
6. Thêm `grid, criteria, k_choice` vào `ctx`.

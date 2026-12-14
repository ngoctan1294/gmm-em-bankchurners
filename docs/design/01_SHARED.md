# 01 · `src/shared/` — Phần dùng chung

---

## `shared/numbers.py` — Kho số liệu cho slide *(đã viết)*

### `fmt_vn(x, dec=1) -> str`
- **Làm gì:** định dạng số kiểu Việt.
- **Thuật toán:** `f"{abs(x):,.{dec}f}"` rồi đổi `,`↔`.`; thêm `−` (U+2212) nếu âm.
- **Ví dụ:** `19956.93 → "19.956,9"`, `-1.2383 (dec=4) → "−1,2383"`.
- **Thư viện:** không.

### `class NumberStore`
| Phương thức | Làm gì |
|---|---|
| `__init__(official=True)` | `official=False` khi chạy `--fast` (đánh dấu số không dùng cho slide) |
| `put(key, value, dec=1, slides=())` | Lưu `{"value", "display", "slides"}` theo khóa |
| `save(path)` | Ghi JSON (`ensure_ascii=False`, `indent=2`) |

**Bổ sung khi code:** `put` nên báo lỗi nếu ghi trùng khóa với giá trị khác (tránh hai bước ghi đè nhau).

---

## `shared/models.py` — Hàm dựng mô hình *(cần thêm file này)*

Mọi lần tạo GMM và K-Means đi qua đây để không lệch cấu hình.

### `make_gmm(k, cov_type="full", n_init=None, seed=None, **overrides) -> GaussianMixture`
- **Thư viện:** `sklearn.mixture.GaussianMixture`.
- **Tham số mặc định lấy từ `config`:** `covariance_type`, `n_init=config.N_INIT`, `init_params=config.INIT_PARAMS`, `reg_covar=config.REG_COVAR`, `tol=config.TOL`, `max_iter=config.MAX_ITER`, `random_state=config.SEED`.
- `overrides` cho phép đổi `tol`, `reg_covar`… trong các thí nghiệm (vd. `tol=1e-6` ở B3).

### `make_kmeans(k, n_init=10, seed=None) -> KMeans`
- **Thư viện:** `sklearn.cluster.KMeans(n_clusters=k, n_init=..., random_state=...)`.

### `sort_by_feature(model, scaler, feat_idx=1) -> (model, order)`
- **Làm gì:** sắp lại thành phần theo trung bình biến `feat_idx` (mặc định Amt) ở **đơn vị gốc** tăng dần.
- **Thuật toán:** `means_orig = scaler.inverse_transform(model.means_)`; `order = np.argsort(means_orig[:, feat_idx])`; hoán vị `weights_`, `means_`, `covariances_`, `precisions_`, `precisions_cholesky_` theo `order`.
- **Lưu ý:** với `tied` không hoán vị `covariances_` (dùng chung). Phải hoán vị cả `precisions_cholesky_`, nếu không `predict_proba` sai.
- **Vì sao:** EM có K! nghiệm tương đương (Bishop tr. 434–435); cố định thứ tự để nhãn cụm 1–4 nhất quán trên mọi bảng và hình.

### `icl_map(model, Z) -> float`
- **Công thức:** `ICL = BIC − 2 · Σᵢ ln(maxₖ γᵢₖ)`, γ = `model.predict_proba(Z)`.
- **Thuật toán:** `p = model.predict_proba(Z).max(1)`; `model.bic(Z) - 2 * np.log(np.maximum(p, 1e-300)).sum()`.
- **Nguồn:** Biernacki, Celeux & Govaert (2000); cùng công thức với `mclust::icl`.
- Đặt ở `shared` vì dùng ở B2, B3 và phụ lục.

---

## `shared/style.py` — Theme hình *(khung)*

### Hằng số
- `CLUSTER_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"]`, `CLUSTER_MARKERS = ["o", "s", "^", "D"]`.
- **Ràng buộc:** bốn màu không đạt mức phân biệt cho người mù màu khi đứng cạnh nhau (ΔE nhỏ nhất 6,1 < 8), nên **mọi hình phải kèm marker khác nhau và nhãn tên cụm trực tiếp**.

### `setup() -> None`
- **Thư viện:** `matplotlib.pyplot.rcParams`.
- Font sans hệ thống, cỡ chữ 11, lưới mảnh màu nhạt, bỏ khung trên/phải, `figure.dpi=150`, nền trắng.

### `save_fig(fig, slide, name) -> Path`
- Lưu `config.FIG_DIR / f"s{slide:02d}_{name}.png"` (`slide` có thể là `"B4"` → `sB4_name.png`), `bbox_inches="tight"`, rồi `plt.close(fig)`.

### `draw_ellipse(ax, mean, cov, color, n_std=2.0) -> None` *(cần thêm)*
- **Thuật toán:** `vals, vecs = np.linalg.eigh(cov)`; góc = `degrees(arctan2(vecs[1, -1], vecs[0, -1]))`; bán trục = `n_std * sqrt(vals)`; vẽ `matplotlib.patches.Ellipse`.
- Dùng ở B2 (4 dạng Σ), B3 (4 cụm, các vòng EM).

---

## `shared/em_scratch.py` — EM tự cài *(khung)*

Mục đích: **kiểm chứng** (khớp sklearn) và **minh họa** từng vòng. Không dùng cho số chính thức. Chỉ cần kiểu `full`.

Ký hiệu: N mẫu, d chiều, K cụm; `weights (K,)`, `means (K,d)`, `covs (K,d,d)`, `gamma (N,K)`.

### `log_gaussian(X, mu, Sigma) -> ndarray (N,)`
- **Công thức:** `log N(x|μ,Σ) = −½ [ d·ln(2π) + ln|Σ| + (x−μ)ᵀ Σ⁻¹ (x−μ) ]`. Số hạng cuối là bình phương khoảng cách Mahalanobis.
- **Thư viện:** `np.linalg.slogdet(Sigma)` cho `ln|Σ|` (ổn định số học); `np.linalg.inv` hoặc tốt hơn `np.linalg.solve`.
- **Vector hóa:** `diff = X - mu`; `m2 = np.sum((diff @ inv(Sigma)) * diff, axis=1)`.
- **Nguồn:** MML tr. 349 (Eq. 11.3); Bishop §2.3.

### `e_step(X, weights, means, covs) -> (mean_ll, gamma)`
- **Thuật toán:**
  ```
  a[i,k] = ln π_k + log_gaussian(X, μ_k, Σ_k)[i]          # (N,K)
  log_p[i] = logsumexp_k a[i,k]                            # ln p(x_i)
  gamma = exp(a − log_p[:,None])                           # mỗi hàng cộng = 1
  mean_ll = mean(log_p)
  ```
- **Thư viện:** `scipy.special.logsumexp(a, axis=1)` (hoặc tự cài `m + log Σ exp(a − m)`).
- **Vì sao log-sum-exp:** mật độ ở điểm xa rất nhỏ, cộng trực tiếp bị underflow thành 0.
- **Nguồn:** Bishop tr. 438 (Eq. 9.23); MML Eq. 11.17.

### `m_step(X, gamma, reg_covar=1e-5) -> (weights, means, covs)`
- **Thuật toán (MLE có trọng số):**
  ```
  N_k = Σ_i γ_ik              (+ 10·eps tránh chia 0, như sklearn)
  π_k = N_k / N
  μ_k = (γᵀ X)_k / N_k
  Σ_k = Σ_i γ_ik (x_i − μ_k)(x_i − μ_k)ᵀ / N_k + reg_covar·I
  ```
- **Thư viện:** chỉ `numpy` (`gamma.T @ X`, `(gamma[:, [k]] * diff).T @ diff`).
- **Nguồn:** Bishop tr. 438–439 (Eq. 9.24–9.26); MML Thm 11.1–11.3, tr. 352–356.

### `kmeans_init(X, k, rng) -> gamma (N,K) one-hot`
- **Thuật toán:** K-Means++ chọn tâm (xác suất ∝ khoảng cách bình phương tới tâm gần nhất), lặp Lloyd tới khi tâm không đổi, trả ma trận one-hot theo nhãn.
- **Tương đương** `init_params="kmeans"` của sklearn (sklearn gọi `KMeans(n_init=1)`).
- **Nguồn:** Bishop tr. 427, 438 (khởi tạo GMM bằng K-Means).

### `fit(X, k, n_init, max_iter, tol, reg_covar, seed) -> dict`
- **Thuật toán:**
  ```
  rng = RandomState(seed)
  lặp n_init lần:
      gamma = kmeans_init(X, k, rng); (π, μ, Σ) = m_step(X, gamma)
      prev = −∞
      lặp tối đa max_iter vòng:
          ll, gamma = e_step(...); ghi ll vào lịch sử
          (π, μ, Σ) = m_step(X, gamma)
          nếu |ll − prev| < tol: hội tụ, dừng
          prev = ll
      ll_cuối = e_step(...) 
  giữ lần chạy có ll_cuối cao nhất
  ```
- **Trả về:** `{"weights", "means", "covs", "ll_history", "n_iter", "converged", "mean_ll"}`.
- **Bất biến phải đúng:** `ll_history` không giảm (Bishop §9.4, tr. 450–452: ln p = L(q,θ) + KL ≥ L).

---

## `shared/context.py` — Danh sách khóa `ctx`
Chỉ là ghi chú (docstring), xem bảng ở `00_TONG_QUAN.md` mục 5. Không có hàm.

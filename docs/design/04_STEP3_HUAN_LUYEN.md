# 04 · `src/step3_training/` — B3 · Refit & chẩn đoán EM

**Mục tiêu:** fit lại mô hình đã chốt (k=4, `full`) một lần trên toàn bộ Train để có mô hình chính thức; chẩn đoán EM.
**Dữ liệu dùng:** chỉ Train.
**Slide:** 15, 25, backup B8.

Thứ tự trong `pipeline.run`: `fit` → `diagnostics` → `ninit_check` → `figures`.

---

## `fit.py`

### `fit_final(Z_train, scaler, n_init) -> (model, order)`
- **Làm gì:** refit cấu hình `config.K_CHOSEN`, `config.COV_CHOSEN` trên toàn bộ Train, rồi cố định thứ tự cụm.
- **Thuật toán:** `g = make_gmm(K_CHOSEN, COV_CHOSEN, n_init).fit(Z_train)`; `g, order = sort_by_feature(g, scaler, feat_idx=1)`.
- **Thư viện:** `sklearn.mixture.GaussianMixture` qua `shared.models`.
- **Kỳ vọng (sau sắp xếp):**
  | Cụm | π | Tâm (gốc) Ct; Amt |
  |---|---|---|
  | 1 | 0,3862 | 41,4; 1.927,7 |
  | 2 | 0,4726 | 74,3; 4.284,5 |
  | 3 | 0,0665 | 83,9; 8.074,2 |
  | 4 | 0,0747 | 110,4; 14.682,5 |
- **Vì sao refit:** các mô hình ở B2 (đặc biệt trong CV) chỉ để chấm điểm; refit dùng 100% Train và cho **một** mô hình cố định cho B4, B5 và mọi hình.
- **Quy tắc:** refit trên Train, **không** trên Train + Test.

---

## `diagnostics.py`

### `diagnostics(model, Z_train) -> dict`
| Khóa | Cách tính | Kỳ vọng |
|---|---|---|
| `converged`, `n_iter` | `model.converged_`, `model.n_iter_` | True, 6 |
| `mean_ll` | `model.score(Z_train)` | −1,2190 |
| `min_eig` | `min(np.linalg.eigvalsh(S).min() for S in model.covariances_)` | 0,0128 (≫ `reg_covar`) |
| `min_pi` | `model.weights_.min()` | 0,0665 |
| `ll_history` | xem dưới | tăng đơn điệu |

- **Lịch sử LL:** sklearn chỉ giữ `lower_bound_` cuối. Lấy lịch sử bằng cách fit lặp `GaussianMixture(max_iter=1, warm_start=True, n_init=1)` và ghi `score` sau mỗi lần, **hoặc** dùng `shared.em_scratch.fit` (có sẵn `ll_history`). Chọn cách thứ hai cho đơn giản.
- **Dừng sớm:** fit thêm với `tol=1e-6`: kỳ vọng 32 vòng, LL −1,2180 (cao hơn ~0,001). Ghi rõ "hội tụ ở vòng 6" là do `tol=1e-3`.
- **Thư viện:** `numpy.linalg.eigvalsh`.

---

## `ninit_check.py`

### `double_check(Z_train, n_init) -> dict`
- **Làm gì:** kiểm tra `n_init` đủ chưa theo thủ tục thực tế.
- **Thuật toán:** fit với `n_init` và `2·n_init` (cùng seed); so LL và ARI giữa hai bộ nhãn.
- **Kỳ vọng:** chênh LL < 1e-4, ARI = 1.
- **Thư viện:** `sklearn.metrics.adjusted_rand_score`.

### `stuck_evidence(X, n_init_small=10, n_init_big=50, seeds=range(5)) -> DataFrame`
- **Làm gì:** bằng chứng `n_init=10` có thể kẹt nghiệm (backup B8, trả lời "sao biết 10 là không đủ").
- **Thuật toán:** với mỗi seed, fit k=4 trên **split 1** (`RandomState(1)`) với `n_init` 10 và 50; ghi LL, đánh dấu "kẹt" nếu chênh > 0,002; tính ICL k=4 và k=5 với seed 42.
- **Kỳ vọng:** seed 42 với `n_init=10` kẹt (LL −1,2567 thay vì −1,2330), ICL chọn k=5; với `n_init=50` cả 5 seed ra −1,2330 và ICL chọn k=4.
- **Ghi chú:** dùng split khác Train chính, chỉ để minh họa; không ảnh hưởng mô hình chính.

---

## `figures.py`

| Hàm | Hình | Slide |
|---|---|---|
| `plot_clusters(model, X_train, labels)` | Scatter 4 cụm (đơn vị gốc), elip 2σ, tâm, nhãn tên cụm | 25 |

Thư viện: `matplotlib`; `shared.style.draw_ellipse`. Elip ở đơn vị gốc: biến đổi Σ bằng `D Σ D` với `D = diag(scaler.scale_)`.

---

## `pipeline.py`

### `run(ctx, store) -> ctx`
1. `model, order = fit.fit_final(...)` → `tables/params_k4.csv` (π, μ chuẩn hóa và gốc, Σ); ghi `model.pi.c*`, `model.mean.c*`.
2. `diag = diagnostics.diagnostics(model, Z_train)` → ghi `diag.*`.
3. `ninit_check.double_check`, `stuck_evidence` → `tables/ninit_evidence.csv`; ghi `ninit.*`.
4. Gọi `figures`.
5. Thêm `model, order, labels_train, diagnostics` vào `ctx`.

**Đã bỏ (15/12, nhóm review):** `em_trace.py` (tái hiện bảng Excel EM k=2, slide 12–14, B6). Excel chia Train bằng `RAND()` nên số không khớp với code; slide 12–14 dùng bảng Excel của Hiếu.

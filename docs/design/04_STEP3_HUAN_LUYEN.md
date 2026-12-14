# 04 · `src/step3_training/` — B3 · Refit & chẩn đoán EM

**Mục tiêu:** fit lại mô hình đã chốt (k=4, `full`) một lần trên toàn bộ Train để có mô hình chính thức; chẩn đoán EM; minh họa từng vòng EM.
**Dữ liệu dùng:** chỉ Train.
**Slide:** 12–15, 25, backup B6, B8.

Thứ tự trong `pipeline.run`: `fit` → `diagnostics` → `ninit_check` → `em_trace` → `figures`.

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

## `em_trace.py` — Tái hiện bảng tính tay EM trong Excel

Mục đích: slide 12–14 và backup B6 dùng **đúng** số của bảng Excel của Hiếu, nhưng do code sinh ra.

### `trace(Z, n_iter=25) -> dict`
- **Khởi tạo cố định (như Excel):** k=2; π = (0,5; 0,5); μ₁ = (−1, −1), μ₂ = (1, 1); Σ₁ = Σ₂ = I.
- **Thuật toán:** lặp `e_step` → `m_step` của `shared.em_scratch` (`reg_covar=0` cho khớp Excel), lưu sau mỗi vòng: π, μ, Σ, det Σ, tổng LL, ΔL; dừng khi ΔL < 1e-3 (Excel dừng ở vòng 21, ΔL = 0,00062).
- **Thư viện:** `shared.em_scratch`.
- **Trả về:** danh sách tham số theo vòng; γ, d², mật độ của 5 khách hàng đầu ở vòng 1.

### `export_tables(trace_result) -> None`
- `tables/em_trace_iter1.csv`: 5 khách hàng × (Zx, Zy, d₁², d₂², N₁, N₂, π·N, mẫu số, γ₁, γ₂, ln mẫu).
- `tables/em_trace_ll.csv`: vòng × (tổng LL, ΔL, π₁, μ₁, Σ₁…).
- **Kiểm:** vòng 1 phải khớp Excel sheet 2.1; vòng cuối khớp sheet 2.21 (LL −12.256,17).

---

## `figures.py`

| Hàm | Hình | Slide |
|---|---|---|
| `plot_em_snapshots(trace_result, Z)` | 4 ô: vòng 0, 1, 5, cuối — elip 2 thành phần trên nền điểm dữ liệu | 14 |
| `plot_ll_curve(trace_result)` | Tổng LL theo vòng (đường tăng đơn điệu, đi ngang khi hội tụ) | 14 |
| `plot_clusters(model, X_train, labels)` | Scatter 4 cụm (đơn vị gốc), elip 2σ, tâm, nhãn tên cụm | 25 |

Thư viện: `matplotlib`; `shared.style.draw_ellipse`. Elip ở đơn vị gốc: biến đổi Σ bằng `D Σ D` với `D = diag(scaler.scale_)`.

---

## `pipeline.py`

### `run(ctx, store) -> ctx`
1. `model, order = fit.fit_final(...)` → `tables/params_k4.csv` (π, μ chuẩn hóa và gốc, Σ); ghi `model.pi.c*`, `model.mean.c*`.
2. `diag = diagnostics.diagnostics(model, Z_train)` → ghi `diag.*`.
3. `ninit_check.double_check`, `stuck_evidence` → `tables/ninit_evidence.csv`; ghi `ninit.*`.
4. `tr = em_trace.trace(Z_train)`; `em_trace.export_tables(tr)`.
5. Gọi `figures`.
6. Thêm `model, order, diagnostics` vào `ctx`.

# 07 · `src/appendix/` — Phụ lục

**Mục tiêu:** các thí nghiệm dự phòng cho phần hỏi đáp; không ảnh hưởng kết quả chính.
**Dữ liệu dùng:** Train.
**Slide:** backup B5, B9.

Thứ tự trong `pipeline.run`: `yeo_johnson` → `five_vars` → `wide_k` → `figures`.

---

## `yeo_johnson.py`

### `yeo_johnson(X_train, n_init) -> dict`
- **Làm gì:** giảm độ lệch của Amt rồi chọn lại k, để trả lời "sao không khử lệch phải?".
- **Hai biến thể:**
  1. **log-Amt:** thay Amt bằng `np.log(Amt)` (Amt > 0 nên dùng được).
  2. **Yeo–Johnson** cho cả hai biến: `sklearn.preprocessing.PowerTransformer(method="yeo-johnson", standardize=True)`, fit trên Train.
- **Thuật toán:** sau biến đổi, Z-score; quét k = 1…8 (full), tính BIC và ICL (`shared.models.icl_map`); ARI giữa nhãn k=4 gốc và k=4 sau biến đổi.
- **Thư viện:** `numpy.log`, `sklearn.preprocessing.PowerTransformer`, `scipy.stats.skew`.
- **Kỳ vọng (log-Amt):** skew 2,05 → 0,26; ICL chọn **k = 3**; BIC chọn 7; ARI(k4 gốc, k4 log) ≈ 0,73.
- **Lưu ý:**
  - **Không so BIC giữa dữ liệu gốc và dữ liệu đã biến đổi** (mật độ ở hai không gian khác nhau, khác Jacobian).
  - Chỉ log riêng Amt cho kết quả ổn định; log cả hai cột thì argmin ICL dao động theo seed.
  - Kết luận đúng: "k phụ thuộc cách biểu diễn biến", không phải "k thật là 3".

---

## `five_vars.py`

### `five_vars(df, idx_train, base_labels, n_init) -> dict`
- **Làm gì:** Checklist #10 — thêm biến xem phân cụm có đổi nhiều không (trả lời "sao chọn 2 đặc trưng?").
- **Bộ biến (không dính `Credit_Limit`):** `Total_Trans_Ct`, `Total_Trans_Amt`, `Total_Ct_Chng_Q4_Q1`, `Total_Amt_Chng_Q4_Q1`, `Customer_Age`.
  - **Không dùng** `Avg_Utilization_Ratio` và `Total_Revolving_Bal` cùng lúc: hai biến này tái tạo `Credit_Limit` (sai số trung vị 0,07%), làm rò rỉ biến hậu kiểm.
- **Thuật toán:** Z-score fit trên Train; `make_gmm(4, n_init=20)` theo cấu hình dùng chung; ARI giữa nhãn 5 biến và nhãn 2 biến (`base_labels`) trên Train; kiểm suy biến (min π, min λ).
- **Thư viện:** `StandardScaler`, `GaussianMixture`, `adjusted_rand_score`, `numpy.linalg.eigvalsh`.
- **Kỳ vọng:** LL −5,0289; **ARI ≈ 0,81**; min π 0,087, min λ 0,011 (không suy biến).
- Theo quyết định người dùng, không dùng `n_init=50` và không chạy đối chứng n_init khác; các con số kỳ vọng trong tài liệu cũ không phải tiêu chí nghiệm thu hiện hành.

### `degeneracy_demo(df, idx_train) -> DataFrame` *(tùy chọn)*
- **Làm gì:** minh họa suy biến thật: bộ 5 biến cũ (có Util, RevBal), k=7, so BIC với `reg_covar` 1e-6 / 1e-5 / 1e-3.
- **Kỳ vọng:** BIC 13.587 → 27.335 → 54.922, tức kết quả phụ thuộc mạnh `reg_covar` khi có thành phần suy biến.

---

## `wide_k.py`

### `wide_k(Z_train, n_init, k_range=range(9, 16)) -> DataFrame`
- **Làm gì:** quét k 9–15 (full) để cho thấy tiêu chí mật độ tiếp tục ưu tiên thêm cụm.
- **Thuật toán:** như `criteria_table` nhưng chỉ BIC, ICL, CV LL, P10, nhóm nhỏ nhất.
- **Kỳ vọng:** CV LL còn tăng nhẹ tới k 12–14; P10 giảm dưới 0,6; nhóm nhỏ nhất ~140.
- **Lưu ý:** giữ `N_INIT=20` theo cấu hình chung; không chạy đối chứng n_init khác.

---

## `figures.py`

| Hàm | Hình | Slide |
|---|---|---|
| `plot_yeo_johnson(result)` | Histogram Amt trước/sau log; ICL theo k ở hai cách biểu diễn (hai ô riêng) | B5 |
| `plot_five_vars(result)` | Bảng chéo nhãn 2 biến × 5 biến (heatmap số khách) | B9 |

Khung code hiện có một hàm chung `plot_appendix(ctx)`; khi code tách thành hai hàm trên.

---

## `pipeline.py`

### `run(ctx, store) -> ctx`
1. `yj = yeo_johnson.yeo_johnson(X_train, n_init)` → ghi `appendix.yj.*`.
2. `fv = five_vars.five_vars(df, idx_train, model.predict(Z_train), n_init)` → ghi `appendix.five.*`.
3. `wk = wide_k.wide_k(Z_train, n_init)` → `tables/wide_k.csv`.
4. Gọi `figures`.
5. Thêm `yeo_johnson, five_vars, wide_k` vào `ctx`.

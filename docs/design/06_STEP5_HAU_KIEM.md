# 06 · `src/step5_posthoc/` — B5 · Hậu kiểm & diễn giải

**Mục tiêu:** dùng biến **ngoài mô hình** (nhãn churn, hạn mức) để xem các cụm có ý nghĩa thực tế không, và đặt tên cụm.
**Dữ liệu dùng:** Test (chính) và Train (đối chiếu). Đây là bước **đầu tiên** được dùng nhãn churn.
**Slide:** 26, 29, backup B7.

Thứ tự trong `pipeline.run`: `profile` → `stats_tests` → `naming` → `figures`.

---

## `profile.py`

### `profile(labels, X_raw, churn, credit_limit, proba=None) -> DataFrame (4 dòng)`
- **Làm gì:** hồ sơ từng cụm.
- **Thuật toán:** với mỗi cụm j (thứ tự đã cố định ở B3):
  | Cột | Cách tính |
  |---|---|
  | `n`, `pct` | số khách, tỷ lệ |
  | `median_ct`, `median_amt`, `mean_ct`, `mean_amt` | trung vị và trung bình (đơn vị gốc) |
  | `median_amt_per_trans` | trung vị của `Amt / Ct` theo từng khách |
  | `mean_limit` | trung bình `credit_limit` |
  | `churn_k`, `churn_pct` | số khách rời bỏ và tỷ lệ |
  | `ci_lo`, `ci_hi` | Wilson 95% (gọi `stats_tests.wilson_ci`) |
  | `max_prob` | trung bình max γ (nếu có `proba`) |
- **Thư viện:** `numpy`, `pandas`.
- **Kỳ vọng (Test):**
  | Cụm | n | Churn | Wilson 95% | Hạn mức TB |
  |---|---|---|---|---|
  | 1 | 778 | 244 (31,4%) | [28,2; 34,7] | 8.084 |
  | 2 | 942 | 25 (2,7%) | [1,8; 3,9] | 7.262 |
  | 3 | 164 | 58 (35,4%) | [28,5; 42,9] | 14.263 |
  | 4 | 142 | 0 (0,0%) | [0,0; 2,6] | 13.954 |

---

## `stats_tests.py`

### `wilson_ci(k, n, z=1.96) -> (lo, hi)` (đơn vị %)
- **Công thức:**
  ```
  p = k/n;  mẫu = 1 + z²/n
  tâm = (p + z²/(2n)) / mẫu
  nửa = z·sqrt(p(1−p)/n + z²/(4n²)) / mẫu
  (lo, hi) = (max(0, tâm − nửa), min(1, tâm + nửa))
  ```
- **Thư viện:** không (hoặc `statsmodels.stats.proportion.proportion_confint(method="wilson")` nếu cài).
- **Vì sao Wilson thay vì Wald:** với 0/142 khách rời bỏ, Wald cho khoảng [0; 0] vô nghĩa; Wilson cho [0,0; 2,6].
- **Nguồn:** Wilson (1927), JASA 22(158).

### `fisher_tests(profile_df, pairs=None) -> DataFrame`
- **Làm gì:** kiểm định Fisher chính xác cho tỷ lệ churn giữa các cặp cụm.
- **Thuật toán:** với cặp (a, b): bảng 2×2 `[[k_a, n_a − k_a], [k_b, n_b − k_b]]` → `scipy.stats.fisher_exact(bảng)[1]` (hai phía). Mặc định kiểm mọi cặp; báo cáo các cặp churn gần nhau.
- **Thư viện:** `scipy.stats.fisher_exact`.
- **Kỳ vọng:** cụm 1 vs 3: p = 0,357 (Test), 0,236 (Train) → **không khác nhau**; cụm 2 vs 4: p = 0,064.
- **Hệ quả:** không xếp hạng hai cụm churn cao ("CẤP CỨU #1/#2" là sai).

---

## `naming.py`

### `name_clusters(profile_df, base_rate) -> list[str]`
- **Làm gì:** đặt tên cụm từ dữ liệu, không gán cứng chỉ số.
- **Thuật toán:**
  1. Phần chính theo thứ hạng `median_amt`: hạng thấp nhất "Ít giao dịch, giá trị thấp"; cao nhất "Giao dịch thường xuyên nhất, giá trị cao nhất"; ở giữa theo thứ hạng.
  2. Gắn nhãn churn nếu Wilson CI tách khỏi tỷ lệ nền: `ci_lo > base_rate` → "· churn cao"; `ci_hi < base_rate` → "· churn thấp".
- **Ràng buộc (dùng làm test):** không chứa "CẤP CỨU" hay "#"; đổi thứ tự cụm thì tên đi theo cụm.
- **Thư viện:** không.

---

## `figures.py`

| Hàm | Hình | Slide |
|---|---|---|
| `plot_churn(profile_df, base_rate)` | Điểm + đoạn Wilson 95% cho tỷ lệ churn từng cụm, đường ngang tỷ lệ nền 16,14%; nhãn tên cụm trên trục | 26 |

Dạng điểm + khoảng (forest plot) thay vì cột, để thấy rõ hai khoảng của cụm 1 và cụm 3 chồng nhau.

---

## `pipeline.py`

### `run(ctx, store) -> ctx`
1. `labels_te = model.predict(Z_test)`; `proba_te = model.predict_proba(Z_test)`.
2. `prof = profile.profile(labels_te, X_test, churn[idx_test], credit_limit[idx_test], proba_te)`; làm thêm bản Train để đối chiếu.
3. `fisher = stats_tests.fisher_tests(prof)`.
4. `names = naming.name_clusters(prof, base_rate=churn[idx_test].mean()*100)`.
5. Ghi `tables/profile_test.csv`, `tables/profile_train.csv`, `tables/fisher.csv`; ghi `profile.c*.*`, `fisher.*`.
6. Gọi `figures`.
7. Thêm `profile, cluster_names` vào `ctx`.

**Giới hạn phải ghi trên slide:** kết quả mang tính mô tả, không nhân quả; chỉ dùng 2 biến; k phụ thuộc cách biểu diễn biến (log-Amt cho k=3).

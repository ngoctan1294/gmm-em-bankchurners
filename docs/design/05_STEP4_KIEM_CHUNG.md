# 05 · `src/step4_evaluation/` — B4 · Kiểm chứng nội

**Mục tiêu:** đánh giá mô hình chỉ bằng dữ liệu đầu vào (không dùng nhãn churn): khả năng khái quát, độ dứt khoát khi gán cụm, độ tái lập, so với baseline.
**Dữ liệu dùng:** **mở Test lần duy nhất ở đây**. Không fit lại gì trên Test.
**Slide:** 27, 28.

Thứ tự trong `pipeline.run`: `holdout` → `stability` → `kmeans_baseline` → `figures`.

---

## `holdout.py`

### `holdout(model, Z_train, Z_test) -> dict`
| Khóa | Cách tính | Kỳ vọng |
|---|---|---|
| `train_ll`, `test_ll` | `model.score(Z)` (LL trung bình mỗi mẫu) | −1,2190 / −1,2383 |
| `gap` | `train_ll − test_ll` | 0,0193 |
| `gap_se` | sai số chuẩn của chênh lệch: `sqrt(var(ll_tr)/n_tr + var(ll_te)/n_te)` với `ll = model.score_samples(Z)` | ~0,033 |
| `ent_tr`, `ent_te` | entropy chuẩn hóa trung bình (xem `assignment_certainty`) | 0,0338 / 0,0331 |
| `border_tr`, `border_te` | `% max γ < config.BORDER_THRESHOLD` | 3,33% / 3,21% |
| `sil_tr`, `sil_te` | `silhouette_score(Z, model.predict(Z))` | 0,557 / 0,545 |

- **Thư viện:** `GaussianMixture.score`, `.score_samples`, `.predict_proba`; `sklearn.metrics.silhouette_score`.
- **Diễn giải đúng:** gap (0,019) nhỏ hơn sai số (~0,033, z ≈ 0,59), nên viết "**không thấy dấu hiệu overfit rõ**", không viết "0% overfitting".

---

## `stability.py`

### `seed_stability(Z_train, n_init, seeds=range(config.N_SEEDS_STABILITY)) -> dict`
- **Thuật toán:** với mỗi seed, `make_gmm(4, n_init=n_init, seed=s).fit(Z_train).predict(Z_train)`; ARI cho mọi cặp seed (45 cặp).
- **Trả về:** `mean`, `std`, `min` của ARI.
- **Thư viện:** `sklearn.metrics.adjusted_rand_score`, `itertools.combinations`.
- Dùng cấu hình GMM đã khóa với `N_INIT=20` cho mọi seed; không so sánh các giá trị n_init khác. ARI seed stability mô tả độ tái lập giữa seed, không phải đối chứng n_init.
- **Diễn giải đúng:** ARI = 1 nghĩa là **tối ưu hóa tái lập** nhờ `n_init` lớn, **không** chứng minh cụm ổn định khi đổi dữ liệu. Bằng chứng ổn định theo dữ liệu nằm ở B2 (ICL 11/11 split).

---

## `kmeans_baseline.py`

### `kmeans_baseline(Z_train, Z_test, gmm_model, k=4) -> dict`
- **Làm gì:** baseline bắt buộc (Checklist #7).
- **Thuật toán:**
  ```
  km = make_kmeans(k).fit(Z_train)                 # fit chỉ trên Train
  lab_tr, lab_te = km.labels_, km.predict(Z_test)  # predict Test, không fit lại
  sil_tr, sil_te = silhouette(Z_train, lab_tr), silhouette(Z_test, lab_te)
  ari_vs_gmm = ARI(lab_tr, gmm_model.predict(Z_train))
  ```
- **Thư viện:** `sklearn.cluster.KMeans`, `sklearn.metrics.silhouette_score`, `adjusted_rand_score`.
- **Kỳ vọng:** Silhouette Test K-Means 0,494 < GMM 0,545; ARI(K-Means, GMM) ≈ 0,52; inertia ≈ 1.717.
- **Diễn giải đúng:** ARI giữa hai mô hình chỉ là **mức đồng thuận**, không phải thước chất lượng. Silhouette dùng khoảng cách Euclid nên ưu ái K-Means; GMM vẫn cao hơn là điểm cộng.
- **Không dùng** "Test LL của `spherical`" làm đại diện K-Means.
- **DBSCAN:** không làm baseline chính vì `sklearn.cluster.DBSCAN` không có `predict` cho điểm mới (chỉ `fit_predict`), nên không theo được quy trình fit Train → predict Test. Ghi lý do trên slide.

---

## `figures.py`

| Hàm | Hình | Slide |
|---|---|---|
| `plot_border(model, X_test, Z_test)` | Scatter Test, tô nổi khách hàng vùng biên (max γ < 0,8), còn lại mờ | 27 |
| `plot_gmm_vs_kmeans(model, km_labels, X_test)` | Hai ô cạnh nhau: nhãn GMM và nhãn K-Means trên Test | 28 |

Thư viện: `matplotlib`; dùng `CLUSTER_MARKERS` để không phụ thuộc màu.

---

## `pipeline.py`

### `run(ctx, store) -> ctx`
1. `h = holdout.holdout(model, Z_train, Z_test)` → ghi `holdout.*`.
2. `s = stability.seed_stability(Z_train, n_init)` → ghi `stability.*`.
3. `km = kmeans_baseline.kmeans_baseline(...)` → `tables/gmm_vs_kmeans.csv`; ghi `kmeans.*`.
4. Gọi `figures`.
5. Thêm `holdout, stability, kmeans` vào `ctx`.

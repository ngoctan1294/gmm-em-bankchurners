# 08 · `tests/` và `tools/`

---

## `tests/` — Kiểm chứng cài đặt

Chạy: `pytest`. Mục tiêu: trả lời "sao biết code đúng?" mà không dựa vào cảm tính.

### `test_em_scratch.py`
| Test | Kiểm | Cách |
|---|---|---|
| `test_hand_calculation` | E-step và M-step một vòng đúng công thức | Ví dụ 1D, K=2, N=5 (lấy từ tài liệu lý thuyết của Trang); so với số tính tay |
| `test_loglik_monotone` | LL không giảm qua các vòng | `np.all(np.diff(ll_history) > -1e-8)` |
| `test_responsibilities_sum_to_one` | Mỗi hàng γ cộng bằng 1 | `np.allclose(gamma.sum(1), 1)` |
| `test_covariances_spd` | Σ đối xứng xác định dương | `np.linalg.cholesky` không báo lỗi |
| `test_k1_closed_form` | K=1 → μ, Σ bằng trung bình và hiệp phương sai mẫu (chia N) | `np.cov(X.T, bias=True)` |
| `test_log_gaussian_scipy` | `log_gaussian` khớp `scipy.stats.multivariate_normal.logpdf` | `np.allclose` |

### `test_vs_sklearn.py`
| Test | Kiểm |
|---|---|
| `test_match_sklearn` | Cùng tham số → `e_step` khớp `predict_proba` và `score` của sklearn |
| `test_mstep_match_sklearn` | `m_step` khớp `sklearn.mixture._gaussian_mixture._estimate_gaussian_parameters` |
| `test_bic_match` | `count_params` khớp `_n_parameters()`; BIC tự tính khớp `.bic()` |
| `test_icl_formula` | `icl_map` với k=1 bằng BIC (γ ≡ 1) |

### `test_synthetic.py`
| Test | Kiểm |
|---|---|
| `test_recover_params` | Sinh 3 cụm Gaussian 2D biết trước (`np.random.multivariate_normal`, ~6.000 điểm); EM tìm lại π trong ±0,01 và μ trong ±0,06 (so sau khi ghép cụm bằng `scipy.optimize.linear_sum_assignment`) |

### `test_reproducible.py`
| Test | Kiểm |
|---|---|
| `test_same_numbers` | Chạy pipeline (chế độ nhanh) hai lần → `numbers.json` giống hệt |
| Kiểm tra cấu hình n_init | Xác nhận mọi mode truyền `N_INIT=20`; không chạy hoặc yêu cầu đối chứng n_init khác |
| `test_no_test_leakage` | Scaler của B1 có `mean_` đúng bằng trung bình Train (không phải toàn bộ) |
| `test_expected_numbers` | Một số mốc chính khớp `00_TONG_QUAN.md` mục 7 (BIC k=4, ICL k=4, Test LL) với dung sai nhỏ |

---

## `tools/check_slide_numbers.py` *(khung)*

### `extract_numbers(pptx_path) -> list[dict]`
- **Thư viện:** `pptx.Presentation`.
- **Thuật toán:** duyệt mọi slide → mọi shape có `text_frame` (và bảng: `shape.has_table`) + `slide.notes_slide`; tìm số bằng regex kiểu Việt `[−-]?\d{1,3}(\.\d{3})*(,\d+)?%?`; trả về `{slide, text, number}`.

### `compare(found, numbers_json) -> list[dict]`
- **Thuật toán:** chuẩn hóa chuỗi (bỏ dấu chấm hàng nghìn, đổi phẩy thành chấm) rồi so với tập `display` trong `numbers.json`; báo:
  - số trên slide không có trong `numbers.json` (có thể là số gõ tay);
  - số có khóa ghi `slides=[n]` nhưng không xuất hiện ở slide n.
- **Đầu ra:** bảng in ra màn hình và `outputs/slide_check.csv`.
- **Giới hạn:** số chung chung (năm, số thứ tự, "5 fold") sẽ bị báo nhầm → có danh sách bỏ qua.

---

## `tools/build_notebook.py` *(đã viết)*
- Sinh `notebooks/GMM_EM_BankChurners.ipynb`: mỗi file trong `src/` một ô `%%writefile`, sau mỗi bước một ô chạy.
- `--execute`: chạy trong thư mục tạm bằng `nbclient.NotebookClient`, lưu kết quả vào notebook.
- **Thư viện:** `nbformat`, `nbclient`, `ast`.

## `tools/build_docs.py` *(đã viết)*
- Sinh `docs/CODE_GUIDE.html` từ docstring, chữ ký hàm, hằng số trong code.
- **Thư viện:** `ast`, `html`.
- **Cần sửa:** đang tính file "xong" khi không có `NotImplementedError`; với file khung không có hàm thật (vd. `check_slide_numbers.py`) cần đánh dấu theo nội dung thực.

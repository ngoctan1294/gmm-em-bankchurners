# GMM–EM · Phân khúc khách hàng thẻ tín dụng (BankChurners)

Code cho đồ án môn Toán cho Khoa học máy tính (CS115). Phụ trách code: Tân.

**Nguyên tắc:** code là nguồn số liệu duy nhất cho slide. Mọi con số trên slide lấy từ `outputs/numbers.json`, mọi hình lấy từ `outputs/figures/`. Không gõ tay số vào slide.

> **Trạng thái:** mới dựng khung. Các hàm còn `raise NotImplementedError`; cấu hình đánh dấu "CHỜ CHỐT" trong `config.py` cần nhóm thống nhất trước khi chạy số liệu chính thức.

## Cài đặt

```bash
pip install -r requirements.txt
```

## Chạy

```bash
python run_all.py           # chạy B1 → B5 + phụ lục, xuất outputs/
python run_all.py --fast    # thử nhanh (n_init nhỏ), KHÔNG dùng số này cho slide
python run_all.py --step 1  # chạy riêng một bước để kiểm output (bước sau nạp ctx đã lưu ở outputs/steps/)
python run_all.py --until 3 # chạy B1 → B3
pytest                      # kiểm chứng cài đặt EM
python tools/check_slide_numbers.py slides.pptx   # so số trên slide với numbers.json
python tools/build_notebook.py              # sinh notebooks/GMM_EM_BankChurners.ipynb từ src/
python tools/build_notebook.py --execute    # sinh và chạy luôn (lưu kết quả vào notebook)
python tools/build_docs.py                  # sinh docs/CODE_GUIDE.html (giải thích từng file, từng hàm)
```

## Cấu trúc

`src/` tổ chức theo kiểu component của frontend: **mỗi bước một thư mục**, `__init__.py` chỉ export `run` (như `index.js`), `pipeline.py` ghép các phần trong bước, `figures.py` vẽ hình riêng của bước đó. Phần dùng chung nằm trong `shared/` (như `components/common` + theme).

```
code_gmm/
├── config.py                    # mọi tham số (một chỗ duy nhất)
├── run_all.py                   # chạy lần lượt các bước, truyền ctx
├── data/BankChurners.csv
├── src/
│   ├── shared/                  # dùng chung
│   │   ├── numbers.py           # kho số cho slide (khóa → giá trị → chuỗi hiển thị kiểu Việt)
│   │   ├── style.py             # màu + marker 4 cụm, font, lưu hình theo số slide
│   │   ├── em_scratch.py        # EM tự cài (NumPy) cho tests và minh họa
│   │   └── context.py           # danh sách khóa trong ctx của từng bước
│   ├── step1_preprocessing/     # B1 · load, split, scale (+ đối chứng Z-score), eda, figures
│   ├── step2_model_selection/   # B2 · grid (Σ × k), criteria (BIC, ΔBIC, ICL, CV, P10…), pick_k, figures
│   ├── step3_training/          # B3 · fit, diagnostics, ninit_check, figures
│   ├── step4_evaluation/        # B4 · holdout, stability, kmeans_baseline, figures
│   ├── step5_posthoc/           # B5 · profile, stats_tests (Wilson, Fisher), naming, figures
│   └── appendix/                # phụ lục · yeo_johnson, five_vars, wide_k, figures
├── tests/                       # kiểm chứng: tính tay, LL đơn điệu, khớp sklearn, dữ liệu tổng hợp, tái lập
├── tools/
│   ├── check_slide_numbers.py
│   ├── build_notebook.py        # src/ → notebook (mỗi file một ô %%writefile, mỗi bước một ô chạy)
│   └── build_docs.py            # src/ → docs/CODE_GUIDE.html
├── docs/CODE_GUIDE.html         # hướng dẫn code, sinh tự động — không sửa tay
├── notebooks/                   # notebook sinh tự động — không sửa tay
└── outputs/                     # sinh ra khi chạy: numbers.json, tables/*.csv, figures/*.png
```

Mỗi thư mục bước có dạng:

```
stepN_xxx/
├── __init__.py      # from .pipeline import run   (chỉ export run)
├── pipeline.py      # run(ctx, store): gọi các phần bên dưới, ghi số, trả ctx
├── <phần>.py        # logic từng phần (ví dụ grid.py, criteria.py)
└── figures.py       # hình của bước này → outputs/figures/sNN_*.png
```

## Pipeline

| Bước | Module | Dùng dữ liệu | Slide |
|---|---|---|---|
| B1 · Tiền xử lý | `step1_preprocessing/` | Train (Test chỉ được transform) | 3, 20–22 |
| B2 · Chọn mô hình | `step2_model_selection/` | Train (CV theo fold) | 17, 18, 24, B4 |
| B3 · Refit & chẩn đoán EM | `step3_training/` | Train | 12–15, 25, B6, B8 |
| B4 · Kiểm chứng nội | `step4_evaluation/` | **Mở Test đúng một lần** | 27, 28 |
| B5 · Hậu kiểm | `step5_posthoc/` | Test + nhãn churn, hạn mức | 26, 29, B7 |
| Phụ lục | `appendix/` | Train | B5, B9 |

Bảng ánh xạ đầy đủ slide ↔ module ↔ output: `PLAN_CODE_VA_SLIDE.md` (mục 3), trong thư mục `Tân/04_Plan_Code`.

## Quy tắc

1. Test chỉ mở một lần, ở B4. Nhãn churn chỉ dùng ở B5.
2. Scaler fit trên Train; trong CV thì fit lại theo từng fold.
3. Thứ tự cụm cố định: sắp theo trung bình `Total_Trans_Amt` tăng dần. Mỗi cụm một màu và một kiểu marker cố định trên mọi hình.
4. Số trong `numbers.json` có chuỗi hiển thị kiểu Việt (`19.956,9`); slide copy đúng chuỗi đó.
5. Sau khi chốt bản v1.0, mọi thay đổi code ghi vào `CHANGELOG.md` kèm danh sách số bị ảnh hưởng.

## Tài liệu liên quan
- `LY_DO_CHON_K4.md`: lý do chọn K = 4.
- `PLAN_CODE_VA_SLIDE.md`: plan, cấu hình chung đề xuất, ánh xạ slide.
- Research kiểm chứng: `RESEARCH_TAN_BO_SUNG.md`, `VERIFY_FLOW.md`.

## Notebook

`notebooks/GMM_EM_BankChurners.ipynb` sinh tự động từ `src/` bằng `tools/build_notebook.py`. Mỗi file trong `src/` thành một ô `%%writefile` (code giống hệt), sau mỗi bước có một ô chạy bước đó để hiện kết quả. Notebook tự chứa nên chạy được trên Colab chỉ cần thêm `data/BankChurners.csv`. **Nguồn chính vẫn là `src/`**: sửa code ở `src/` rồi chạy lại script, không sửa tay notebook.

### Mở trên Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ngoctan1294/gmm-em-bankchurners/blob/main/notebooks/GMM_EM_BankChurners.ipynb)

Colab đọc notebook trực tiếp từ GitHub (bản mới nhất của nhánh `main`; xem nhánh khác thì thay `main` trong link). Repo private nên lần đầu Colab hỏi quyền GitHub, bấm *Authorize*.

Dữ liệu: ô **Cài đặt** tự tải `data/BankChurners.csv` từ repo bằng token trong Colab Secrets.
1. Tạo token: GitHub → Settings → Developer settings → *Fine-grained tokens* → chỉ chọn repo `gmm-em-bankchurners`, quyền **Contents: Read-only**.
2. Trên Colab: 🔑 (Secrets) → *Add new secret* → tên `GITHUB_TOKEN`, dán token → bật *Notebook access*.
3. *Runtime → Run all*.

Không có token thì ô Cài đặt hỏi upload file tay. Không bao giờ dán token vào ô code.

Cập nhật bản trên Colab: sửa `src/` → `python tools/build_notebook.py` → commit, push (PR vào `main`) → mở lại link.

## Hướng dẫn code

`docs/CODE_GUIDE.html` giải thích từng file và chức năng từng hàm, kèm trạng thái (xong / chưa viết). Nội dung đọc từ docstring trong code, nên sửa code rồi chạy lại `python tools/build_docs.py` là tài liệu cập nhật.

"""Chạy toàn bộ pipeline B1 → B5 và phụ lục, xuất mọi số liệu, bảng và hình vào outputs/.

Mỗi bước là một "component" trong src/ (như components/ của frontend): thư mục riêng,
__init__.py chỉ export run(ctx, store). ctx là dict truyền qua các bước (giống props/state);
danh sách khóa xem src/shared/context.py.

Cách chạy:
    python run_all.py           # số liệu chính thức (n_init theo config)
    python run_all.py --fast    # thử nhanh với n_init nhỏ, không dùng cho slide
"""
import argparse

import config
from src import appendix, step1_preprocessing, step2_model_selection, step3_training, step4_evaluation, step5_posthoc
from src.shared.numbers import NumberStore

PIPELINE = [
    step1_preprocessing,      # B1 · Train/Test, Z-score, EDA
    step2_model_selection,    # B2 · lưới Σ × k, bảng tiêu chí → k
    step3_training,           # B3 · refit k=4, chẩn đoán, minh họa EM
    step4_evaluation,         # B4 · mở Test, baseline K-Means
    step5_posthoc,            # B5 · churn, Wilson, tên cụm
    appendix,                 # phụ lục
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="dùng n_init nhỏ để thử nhanh")
    args = parser.parse_args()

    store = NumberStore(official=not args.fast)
    ctx = {"n_init": config.FAST_N_INIT if args.fast else config.N_INIT}
    for step in PIPELINE:
        ctx = step.run(ctx, store)
    store.save(config.NUMBERS_JSON)


if __name__ == "__main__":
    main()

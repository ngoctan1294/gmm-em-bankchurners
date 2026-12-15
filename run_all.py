"""Chạy toàn bộ pipeline B1 → B5 và phụ lục, xuất mọi số liệu, bảng và hình vào outputs/.

Mỗi bước là một "component" trong src/ (như components/ của frontend): thư mục riêng,
__init__.py chỉ export run(ctx, store). ctx là dict truyền qua các bước (giống props/state);
danh sách khóa xem src/shared/context.py.

Cách chạy:
    python run_all.py           # số liệu chính thức (n_init theo config)
    python run_all.py --fast    # thử nhanh với n_init nhỏ, không dùng cho slide
    python run_all.py --until 3 # chạy B1 → B3
    python run_all.py --step 2  # chỉ chạy B2, dùng ctx đã lưu của B1 (chạy --step 1 trước)

Chạy từng bước để kiểm output: mỗi bước lưu outputs/steps/stepN_numbers.json (số của riêng
bước đó) và outputs/steps/stepN_ctx.pkl (ctx sau bước đó, để bước sau nạp lại không phải chạy lại).
numbers.json được gộp lại từ mọi stepN_numbers.json đang có.

Không chạy trực tiếp src/stepN_*/pipeline.py: file đó dùng import tương đối trong package
nên phải chạy từ thư mục gốc qua run_all.py.
"""
import argparse
import pickle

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


def run_step(n, ctx, fast):
    """Chạy một bước, lưu số và ctx của riêng bước đó vào outputs/steps/, in số ra màn hình.

    Args:
        n (int): số thứ tự bước, 1-based (1–5, 6 = phụ lục).
        ctx (dict): kết quả các bước trước (xem src/shared/context.py).
        fast (bool): True nếu chạy với --fast (số không chính thức).

    Returns:
        dict: ctx đã thêm kết quả của bước n.
    """
    store = NumberStore(official=not fast)
    ctx = PIPELINE[n - 1].run(ctx, store)
    config.STEP_DIR.mkdir(parents=True, exist_ok=True)
    store.save(config.STEP_DIR / f"step{n}_numbers.json")
    with open(config.STEP_DIR / f"step{n}_ctx.pkl", "wb") as f:
        pickle.dump(ctx, f)
    print(f"── B{n} · {PIPELINE[n - 1].__name__.split('.')[-1]} ──")
    for key, item in store.items():
        print(f"  {key:30s} {item['display']:>14s}   slide {item['slides']}")
    return ctx


def load_ctx(n):
    """Nạp ctx đã lưu sau bước n (outputs/steps/stepN_ctx.pkl).

    Args:
        n (int): số thứ tự bước đã chạy trước đó.

    Returns:
        dict: ctx sau bước n. Thoát chương trình kèm hướng dẫn nếu chưa có file.
    """
    path = config.STEP_DIR / f"step{n}_ctx.pkl"
    if not path.exists():
        raise SystemExit(f"Chưa có {path.name}: chạy `python run_all.py --step {n}` trước.")
    with open(path, "rb") as f:
        return pickle.load(f)


def merge_numbers():
    """Gộp mọi outputs/steps/stepN_numbers.json thành outputs/numbers.json.

    official chỉ True khi mọi bước đều chạy chính thức (không --fast).

    Returns:
        None. Ghi file config.NUMBERS_JSON.
    """
    merged = NumberStore()
    for n in range(1, len(PIPELINE) + 1):
        path = config.STEP_DIR / f"step{n}_numbers.json"
        if path.exists():
            part = NumberStore.load(path)
            merged.official &= part.official
            for key, item in part.items():
                merged._items[key] = item
    merged.save(config.NUMBERS_JSON)


def main():
    """Đọc tham số dòng lệnh (--fast, --until N, --step N) rồi chạy các bước tương ứng.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="dùng n_init nhỏ để thử nhanh")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--until", type=int, choices=range(1, len(PIPELINE) + 1), default=len(PIPELINE),
                       help="chạy từ B1 tới bước này (1–5, 6 = phụ lục); mặc định chạy tất cả")
    group.add_argument("--step", type=int, choices=range(1, len(PIPELINE) + 1),
                       help="chỉ chạy một bước, nạp ctx đã lưu của bước trước")
    args = parser.parse_args()
    n_init = config.FAST_N_INIT if args.fast else config.N_INIT

    if args.step:
        ctx = {"n_init": n_init} if args.step == 1 else load_ctx(args.step - 1)
        ctx["n_init"] = n_init
        run_step(args.step, ctx, args.fast)
    else:
        ctx = {"n_init": n_init}
        for n in range(1, args.until + 1):
            ctx = run_step(n, ctx, args.fast)
    merge_numbers()


if __name__ == "__main__":
    main()

"""Sinh Jupyter notebook của đồ án từ code trong src/.

Cấu trúc notebook:
    1. Ô cài đặt (tạo thư mục, tải dữ liệu nếu thiếu).
    2. Với mỗi bước trong run_all.PIPELINE (B1 → B5, phụ lục):
         - ô markdown: tên bước + docstring của bước;
         - mỗi file của bước một ô `%%writefile` (hiện đầy đủ code, ghi lại đúng file vào src/);
         - một ô chạy bước đó: ctx = <bước>.run(ctx, store), để hiện kết quả ngay dưới code.
    3. Ô lưu numbers.json.

Vì dùng `%%writefile`, notebook tự chứa (chạy được trên Colab chỉ với BankChurners.csv),
code trong notebook giống hệt src/, và không bị trùng tên hàm giữa các bước.
Nguồn chính vẫn là src/: sửa code ở src/ rồi sinh lại notebook, không sửa tay notebook.

Cách chạy (từ thư mục code_gmm):
    python tools/build_notebook.py              # → notebooks/GMM_EM_BankChurners.ipynb
    python tools/build_notebook.py --execute    # sinh rồi chạy luôn, lưu kết quả vào notebook
    python tools/build_notebook.py -o khac.ipynb
"""
import argparse
import ast
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TITLE = "GMM–EM · Phân khúc khách hàng thẻ tín dụng (BankChurners)"
DATA_URL = ""   # điền link tải BankChurners.csv nếu muốn notebook tự tải khi chạy trên Colab


def pipeline_steps():
    """Thứ tự bước lấy đúng từ run_all.PIPELINE, để notebook và script luôn khớp nhau."""
    sys.path.insert(0, str(ROOT))
    import run_all
    return [m.__name__.split(".")[-1] for m in run_all.PIPELINE]


def docstring(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return (ast.get_docstring(tree) or "").strip()


def writefile_cell(path):
    rel = path.relative_to(ROOT).as_posix()
    return new_code_cell(f"%%writefile {rel}\n" + path.read_text(encoding="utf-8").rstrip("\n"))


def step_files(folder):
    """__init__ → các phần (theo tên) → figures → pipeline."""
    files = sorted(folder.glob("*.py"))
    first = [f for f in files if f.name == "__init__.py"]
    last = [f for f in files if f.name in ("figures.py", "pipeline.py")]
    last.sort(key=lambda f: f.name != "figures.py")
    return first + [f for f in files if f not in first + last] + last


def build(out_path):
    steps = pipeline_steps()
    cells = [new_markdown_cell(
        f"# {TITLE}\n\n"
        "Notebook sinh tự động từ `src/` bằng `tools/build_notebook.py`. **Không sửa tay**: sửa trong `src/` rồi sinh lại.\n\n"
        "Mỗi ô `%%writefile` hiện đầy đủ code của một file; ô ngay sau mỗi bước chạy bước đó và hiện kết quả.\n\n"
        "Thứ tự: cấu hình → phần dùng chung → " + " → ".join(steps) + " → lưu số liệu.")]

    cells += [new_markdown_cell("## Cài đặt\n\nTạo thư mục; cần file `data/BankChurners.csv`."),
              new_code_cell(
                  "from pathlib import Path\n"
                  "for d in ['src/shared', 'data', 'outputs/figures', 'outputs/tables', "
                  + ", ".join(repr(f"src/{s}") for s in steps) + "]:\n"
                  "    Path(d).mkdir(parents=True, exist_ok=True)\n"
                  f"DATA_URL = {DATA_URL!r}\n"
                  "if not Path('data/BankChurners.csv').exists():\n"
                  "    if DATA_URL:\n"
                  "        import urllib.request; urllib.request.urlretrieve(DATA_URL, 'data/BankChurners.csv')\n"
                  "    else:\n"
                  "        print('Cần đặt BankChurners.csv vào thư mục data/')")]

    cells += [new_markdown_cell("## Cấu hình\n\n" + docstring(ROOT / "config.py")),
              writefile_cell(ROOT / "config.py"),
              writefile_cell(SRC / "__init__.py")]

    cells.append(new_markdown_cell("## Phần dùng chung (`src/shared/`)"))
    for f in step_files(SRC / "shared"):
        if f.name != "__init__.py":
            cells.append(new_markdown_cell(f"### `shared/{f.name}`\n\n" + docstring(f)))
        cells.append(writefile_cell(f))

    cells.append(new_code_cell(
        "import importlib, sys\n"
        "sys.path.insert(0, '.')\n"
        "import config\n"
        "from src.shared.numbers import NumberStore\n\n"
        "FAST = False   # True: thử nhanh với n_init nhỏ (không dùng số này cho slide)\n"
        "store = NumberStore(official=not FAST)\n"
        "ctx = {'n_init': config.FAST_N_INIT if FAST else config.N_INIT}"))

    for step in steps:
        folder = SRC / step
        cells.append(new_markdown_cell(f"## {step}\n\n" + docstring(folder / "__init__.py")))
        for f in step_files(folder):
            if f.name != "__init__.py":
                cells.append(new_markdown_cell(f"### `{step}/{f.name}`\n\n" + docstring(f)))
            cells.append(writefile_cell(f))
        cells.append(new_code_cell(
            f"import src.{step} as {step}\n"
            f"importlib.reload({step})\n"
            f"ctx = {step}.run(ctx, store)"))

    cells += [new_markdown_cell("## Lưu số liệu cho slide"),
              new_code_cell("store.save(config.NUMBERS_JSON)\nprint('Đã lưu', config.NUMBERS_JSON)")]

    nb = new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"}})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, out_path)
    return nb


def execute(path):
    """Chạy notebook trong một thư mục tạm (để %%writefile không ghi đè src/ gốc), lưu kết quả vào notebook."""
    import tempfile
    from nbclient import NotebookClient
    nb = nbformat.read(path, as_version=4)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "data").mkdir()
        (Path(tmp) / "data" / "BankChurners.csv").write_bytes((ROOT / "data" / "BankChurners.csv").read_bytes())
        NotebookClient(nb, timeout=None, kernel_name="python3", allow_errors=True,
                       resources={"metadata": {"path": tmp}}).execute()
    nbformat.write(nb, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--output", default=str(ROOT / "notebooks" / "GMM_EM_BankChurners.ipynb"))
    ap.add_argument("--execute", action="store_true", help="chạy notebook sau khi sinh và lưu kết quả")
    args = ap.parse_args()
    out = Path(args.output)
    nb = build(out)
    print(f"Đã sinh {out} ({len(nb.cells)} ô)")
    if args.execute:
        execute(out)
        print("Đã chạy và lưu kết quả vào notebook")


if __name__ == "__main__":
    main()

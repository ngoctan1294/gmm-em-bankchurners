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

STEP1_SOURCE_START = "<!-- STEP1_SOURCE_START -->"
STEP1_SOURCE_END = "<!-- STEP1_SOURCE_END -->"
STEP1_NOTEBOOKS = (
    ROOT / "notebooks" / "01_Data_Preprocessing.ipynb",
    ROOT / "notebooks" / "01_Data_Preprocessing_Colab.ipynb",
)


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
    source = path.read_text(encoding="utf-8").rstrip("\n")
    if not source:
        # IPython rejects an empty %%writefile body; keep the empty source file exact.
        return new_code_cell(
            "from pathlib import Path\n"
            f"Path({rel!r}).parent.mkdir(parents=True, exist_ok=True)\n"
            f"Path({rel!r}).write_text('', encoding='utf-8')"
        )
    return new_code_cell(f"%%writefile {rel}\n" + source)


def step_files(folder):
    """__init__ → các phần (theo tên) → figures → pipeline."""
    files = sorted(folder.glob("*.py"))
    first = [f for f in files if f.name == "__init__.py"]
    last = [f for f in files if f.name in ("figures.py", "pipeline.py")]
    last.sort(key=lambda f: f.name != "figures.py")
    return first + [f for f in files if f not in first + last] + last


def step1_source_files():
    """Liệt kê đúng source cần để B1 chạy độc lập, không kéo theo step chưa dùng."""
    paths = [
        ROOT / "config.py",
        SRC / "__init__.py",
        SRC / "shared" / "__init__.py",
        SRC / "shared" / "models.py",
        SRC / "shared" / "style.py",
    ]
    paths.extend(step_files(SRC / "step1_preprocessing"))
    return paths


def step1_source_cells():
    """Tạo các ô mã B1 trực tiếp từ source để notebook không giữ bản chép tay."""
    cells = [new_markdown_cell(
        f"{STEP1_SOURCE_START}\n"
        "## Mã nguồn Bước 1 (đồng bộ tự động)\n\n"
        "Các ô dưới đây ghi đúng mã nguồn hiện hành vào thư mục dự án trước khi import. "
        "Sửa thuật toán trong `src/`, sau đó chạy `python tools/build_notebook.py --sync-step1-sources`.\n"
    )]
    for path in step1_source_files():
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu source B1 cần đồng bộ: {path}")
        cells.append(writefile_cell(path))
    cells.append(new_markdown_cell(STEP1_SOURCE_END))
    return cells


def sync_step1_sources(notebook_paths=STEP1_NOTEBOOKS):
    """Cập nhật riêng vùng source B1, giữ nguyên nội dung và output notebook khác."""
    for notebook_path in notebook_paths:
        if not notebook_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy notebook B1: {notebook_path}")
        nb = nbformat.read(notebook_path, as_version=4)
        start = next((i for i, cell in enumerate(nb.cells)
                      if cell.cell_type == "markdown" and STEP1_SOURCE_START in cell.source), None)
        end = next((i for i, cell in enumerate(nb.cells)
                    if cell.cell_type == "markdown" and STEP1_SOURCE_END in cell.source), None)
        replacement = step1_source_cells()
        if start is not None and end is not None and start < end:
            nb.cells[start:end + 1] = replacement
        elif start is None and end is None:
            anchor = next((i for i, cell in enumerate(nb.cells)
                           if "gmm-step1-source-anchor" in cell.metadata.get("tags", [])), None)
            if anchor is None:
                raise ValueError(
                    f"Notebook cần ô import được gắn tag gmm-step1-source-anchor: {notebook_path}"
                )
            nb.cells[anchor:anchor] = replacement
        else:
            raise ValueError(f"Marker source B1 không đầy đủ trong {notebook_path}")
        nbformat.write(nb, notebook_path)
        print(f"Đã đồng bộ source B1: {notebook_path}")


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
                  "for d in ['src/shared', 'data', "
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
              writefile_cell(ROOT / "run_all.py"),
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
        "RUN_MODE = 'official'   # official / fast / diagnostic / partial\n"
        "import uuid\n"
        "if RUN_MODE == 'official': config.require_official_gates()\n"
        "paths = config.activate_output_mode(RUN_MODE, staging=(RUN_MODE == 'official'), "
        "run_id=(uuid.uuid4().hex if RUN_MODE == 'official' else None))\n"
        "store = NumberStore(official=(RUN_MODE == 'official'))\n"
        "ctx = {'n_init': config.N_INIT, "
        "'run_mode': RUN_MODE, 'output_paths': paths}"))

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
              new_code_cell("import run_all\n"
                            "paths = ctx['output_paths']\n"
                            "store.save(paths.numbers_json)\n"
                            "run_all.write_run_metadata(ctx, paths, RUN_MODE)\n"
                            "if RUN_MODE == 'official':\n"
                            "    run_all.publish_staged_outputs(paths, config.output_paths('official'))\n"
                            "print('Đã lưu', paths.numbers_json)")]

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
    ap.add_argument("--sync-step1-sources", action="store_true",
                    help="tương thích ngược: sinh lại notebook B1/B2 và notebook gộp từ source hiện hành")
    ap.add_argument("--build-step-notebooks", action="store_true",
                    help="sinh hai notebook B1, hai notebook B2 và GMM_EM_Step1_Step2.ipynb")
    args = ap.parse_args()
    if args.sync_step1_sources or args.build_step_notebooks:
        if args.execute:
            ap.error("Sinh notebook Step 1/2 không kết hợp với --execute")
        from build_step_notebooks import build as build_step_notebooks
        build_step_notebooks()
        return
    out = Path(args.output)
    nb = build(out)
    print(f"Đã sinh {out} ({len(nb.cells)} ô)")
    if args.execute:
        execute(out)
        print("Đã chạy và lưu kết quả vào notebook")


if __name__ == "__main__":
    main()

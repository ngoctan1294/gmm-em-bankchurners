"""Sinh đúng 2 notebook 3 lớp tách bạch (Local & Google Colab) cho Step 1 → Step 3.

Hai file đầu ra duy nhất trong ``notebooks/``:
- ``notebooks/GMM_EM_BankChurners.ipynb`` (chạy Local Python / Jupyter)
- ``notebooks/GMM_EM_BankChurnersColab.ipynb`` (chạy trực tiếp trên Google Colab từ GitHub)

Kiến trúc 3 lớp độc lập:
- Lớp 1 — Logic tính toán: 100% trong ``src/step*/pipeline.py``, ``grid.py``, ``criteria.py``...
- Lớp 2 — Design biểu đồ: 100% trong ``src/shared/style.py`` và ``src/step*/figures.py`` (chỉ dùng ``ctx``/cache, không fit).
- Lớp 3 — Nhận xét, lập luận kết luận & báo cáo HTML tự chứa: 100% trong ``src/shared/conclusions.py``.
"""

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"

GITHUB_OWNER = "ngoctan1294"
GITHUB_REPO = "gmm-em-bankchurners"
GITHUB_BRANCH = "ep/step-1-and-step-2-cp-141227"
GITHUB_REPO_URL = f"https://github.com/{GITHUB_OWNER}/{GITHUB_REPO}.git"

LOCAL_NOTEBOOK = NOTEBOOKS / "GMM_EM_BankChurners.ipynb"
COLAB_NOTEBOOK = NOTEBOOKS / "GMM_EM_BankChurnersColab.ipynb"
NOTEBOOK_TARGETS = (LOCAL_NOTEBOOK, COLAB_NOTEBOOK)


def colab_url(notebook_filename: str = COLAB_NOTEBOOK.name) -> str:
    """URL mở trực tiếp file notebook Colab trên GitHub nhánh hiện hành."""
    return (
        f"https://colab.research.google.com/github/{GITHUB_OWNER}/{GITHUB_REPO}"
        f"/blob/{GITHUB_BRANCH}/notebooks/{notebook_filename}"
    )


def colab_badge(notebook_filename: str = COLAB_NOTEBOOK.name) -> str:
    """Markdown badge Open in Colab trỏ tới đúng file notebook trên GitHub."""
    return f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_url(notebook_filename)})"


def _cover_markdown(*, colab: bool) -> str:
    """Trang bìa & mục lục chuẩn đồ án tiếng Việt kèm kiến trúc 3 lớp và badge Open in Colab."""
    runtime_label = "Google Colab (tự clone GitHub)" if colab else "Local Python / Jupyter"
    return f"""# ĐỒ ÁN MÔN HỌC: PHÂN CỤM KHÁCH HÀNG THẺ TÍN DỤNG BẰNG GAUSSIAN MIXTURE MODEL (GMM – EM)

{colab_badge(COLAB_NOTEBOOK.name)}

---

| Hạng mục | Thông tin |
| :--- | :--- |
| **Phiên bản notebook** | **{runtime_label}** — Toàn chuỗi Step 1 → Step 2 → Step 3 |
| **Đề tài** | Phân cụm hành vi giao dịch khách hàng thẻ tín dụng bằng mô hình hỗn hợp Gaussian (GMM – EM) |
| **Học phần** | Toán cho Khoa học Máy tính (CS115) |
| **Bộ dữ liệu** | `BankChurners.csv` — Hai biến giao dịch: `Total_Trans_Ct` (Số lượt giao dịch) và `Total_Trans_Amt` (Tổng giá trị giao dịch, USD) |
| **Phạm vi thực nghiệm** | **Bước 1** (Kiểm định dữ liệu, EDA, 4 phép scale, Trước/Sau Z-score & KDE Scott×1), **Bước 2** (Grid 40 mô hình, 5-Fold CV 200 folds, đa tiêu chí, Fitted GMM Standardized & Original Space), **Bước 3** (Refit K=4/full, 4 tiêu chí chống suy biến EM, độ nhạy `tol`, Winning-Restart Trace & NumPy EM K=2) — Dừng trước Step 4, giữ kín tập Test |
| **Kiến trúc 3 lớp độc lập** | **Lớp 1** Logic tính toán (`src/step*/pipeline.py`) → **Lớp 2** Biểu đồ (`src/shared/style.py`, `src/step*/figures.py`) → **Lớp 3** Nhận xét, kết luận & HTML tự chứa (`src/shared/conclusions.py`) |
| **Nhánh GitHub** | [`{GITHUB_BRANCH}`](https://github.com/{GITHUB_OWNER}/{GITHUB_REPO}/tree/{GITHUB_BRANCH}) |

---

### Quy tắc bất biến & Chỉnh nhanh không cần chạy lại mô hình
- **Bất biến cấu hình (`config.py`):** Giữ nguyên 100% logic và tham số đã duyệt (`TEST_SIZE=0.2`, `SEED=42`, `STRATIFY=False`, `SCALER_CHOSEN='standard'`, `K=1..10`, `4 covariance`, `K_CHOSEN=4`, `COV_CHOSEN='full'`, `N_INIT=20`, `REG_COVAR=1e-5`, `TOL=1e-3`, `MAX_ITER=300`, `CV_FOLDS=5`, `BORDER_THRESHOLD=0.8`).
- **Kỷ luật tách biệt dữ liệu:** Không mở tập `Test`, không dùng `Attrition_Flag` hay `Credit_Limit` ở Bước 1–3; chạy chế độ `diagnostic` trong `outputs/.staging/<RUN_ID>/`, không publish hay ghi đè `outputs/` official.
- **Chỉnh nhanh biểu đồ / nhận xét (không chạy lại Grid/CV/Trace):** Sau khi sửa `src/shared/style.py`, `src/step*/figures.py` hoặc `src/shared/conclusions.py` và push lên nhánh `{GITHUB_BRANCH}`, chỉ cần đặt `RUN_QUICK_SYNC = True` ở **Cell 0.2** (`sync_and_reload()`), rồi chạy lại **đúng cell Lớp 2 (biểu đồ)** hoặc **cell Lớp 3 (nhận xét / HTML)** — toàn bộ `ctx` và model cache vẫn giữ nguyên trong RAM.

### Mục lục nội dung
- **Phần 0.** Thiết lập môi trường (`scikit-learn==1.10.0`), nạp mã nguồn GitHub & `sync_and_reload()` (`0.0` → `0.2`)
- **Chương 1. Phân tích dữ liệu và Tiền xử lý (Step 1)** (`1.1` → `1.6`)
- **Chương 2. Lựa chọn mô hình GMM – EM (Step 2)** (`2.1` → `2.6`)
- **Chương 3. Huấn luyện mô hình chốt, Chẩn đoán suy biến EM & Minh họa (Step 3)** (`3.1` → `3.6`)
- **Phần Bàn giao [Lớp 3].** Tổng hợp lập luận kết luận, báo cáo HTML tự chứa & gói nén `.zip`

> **Hướng dẫn chạy trên Google Colab:** Chọn **Runtime → Run all** (`Ctrl + F9`). Cell `0.0` tự đồng bộ `scikit-learn==1.10.0` (kiểm tra cả ổ đĩa lẫn RAM), Cell `0.1` tự `git clone` mã nguồn từ nhánh `{GITHUB_BRANCH}` mà không cần `drive.mount()`.
"""


def _setup_cell_0_0() -> str:
    """Cell 0.0 — Đồng bộ scikit-learn==1.10.0 (kiểm tra ổ đĩa trước import & RAM sau import)."""
    return '''# =============================================================================
# CELL 0.0 — ĐỒNG BỘ SCIKIT-LEARN==1.10.0 (KIỂM TRA Ổ ĐĨA TRƯỚC IMPORT & RAM SAU IMPORT)
# =============================================================================
import importlib
import importlib.metadata
import importlib.util
import subprocess
import sys

REQUIRED_SKLEARN = "1.10.0"

try:
    IN_COLAB = "google.colab" in sys.modules or importlib.util.find_spec("google.colab") is not None
except (ImportError, ModuleNotFoundError):
    IN_COLAB = False

try:
    disk_sklearn = importlib.metadata.version("scikit-learn")
except importlib.metadata.PackageNotFoundError:
    disk_sklearn = None

print(f"[Cell 0.0] Runtime: {'Google Colab' if IN_COLAB else 'Local Python'} | Python {sys.version.split()[0]}")
print(f"[Cell 0.0] scikit-learn trên ổ đĩa trước khi import: {disk_sklearn!r} (yêu cầu: {REQUIRED_SKLEARN!r})")

if disk_sklearn != REQUIRED_SKLEARN:
    if IN_COLAB:
        print(f"[Cell 0.0] Đang cài đặt scikit-learn=={REQUIRED_SKLEARN} trên Colab...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", f"scikit-learn=={REQUIRED_SKLEARN}"])
        importlib.invalidate_caches()
        disk_sklearn = importlib.metadata.version("scikit-learn")
        print(f"[Cell 0.0] Đã cài đặt xong trên ổ đĩa: scikit-learn=={disk_sklearn}")
    else:
        raise RuntimeError(
            f"Môi trường Local đang dùng scikit-learn=={disk_sklearn!r}, cần =={REQUIRED_SKLEARN}. "
            "Hãy chạy `pip install -r requirements.txt` trong .venv rồi chạy lại."
        )

import sklearn

ram_sklearn = sklearn.__version__
print(f"[Cell 0.0] scikit-learn đang nạp trong RAM: {ram_sklearn}")
if ram_sklearn != REQUIRED_SKLEARN:
    raise RuntimeError(
        f"Phiên bản scikit-learn trong RAM vẫn là {ram_sklearn!r} (yêu cầu {REQUIRED_SKLEARN!r}) "
        "do phiên làm việc cũ đã import bản trước đó. "
        "Vui lòng bấm `Runtime -> Restart session` (Ctrl+M .) ngay bây giờ rồi chạy lại từ Cell 0.0!"
    )

print(f"[Cell 0.0] OK — scikit-learn=={ram_sklearn} đã sẵn sàng trên cả ổ đĩa và RAM.")
'''


def _setup_cell_0_1() -> str:
    """Cell 0.1 — Clone GitHub không cần Drive mount, cung cấp reload_modules() & sync_and_reload()."""
    return f'''# =============================================================================
# CELL 0.1 — NẠP SOURCE TRỰC TIẾP TỪ GITHUB, RELOAD_MODULES(), SYNC_AND_RELOAD() & CSV
# =============================================================================
import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

try:
    IN_COLAB = "google.colab" in sys.modules or importlib.util.find_spec("google.colab") is not None
except (ImportError, ModuleNotFoundError):
    IN_COLAB = False

GITHUB_REPO_URL = "{GITHUB_REPO_URL}"
GITHUB_BRANCH = "{GITHUB_BRANCH}"
COLAB_CLONE_DIR = Path("/content/{GITHUB_REPO}")

# Mặc định KHÔNG mount Google Drive để tránh lỗi OAuth credential propagation trên Colab.
# Chỉ đổi thành True nếu bạn chủ động muốn sao lưu kết quả dài hạn lên Google Drive.
MOUNT_GOOGLE_DRIVE = False
PROJECT_ROOT_OVERRIDE = None  # Đường dẫn tùy chỉnh nếu muốn dùng thư mục có sẵn.
DATASET_PATH_OVERRIDE = None  # Mặc định dùng data/BankChurners.csv trong PROJECT_ROOT.
AUTO_DOWNLOAD_ZIP = True      # Tự tải gói .zip bàn giao khi chạy trên Colab.

if IN_COLAB and MOUNT_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")


def _is_project_root(path: Path) -> bool:
    return (
        (path / "config.py").is_file()
        and (path / "src" / "step1_preprocessing").is_dir()
        and (path / "requirements.txt").is_file()
        and (path / "run_all.py").is_file()
    )


def _sync_github_repo(target_dir: Path, branch: str = GITHUB_BRANCH) -> Path:
    """Clone mới hoặc đồng bộ nhánh mới nhất trực tiếp từ GitHub vào /content/."""
    if (target_dir / ".git").is_dir():
        print(f"[Cell 0.1] Đồng bộ nhánh origin/{{branch}} tại {{target_dir}}...")
        subprocess.check_call(["git", "-C", str(target_dir), "fetch", "origin", branch, "--depth", "1"])
        subprocess.check_call(["git", "-C", str(target_dir), "checkout", "-B", branch, f"origin/{{branch}}"])
        subprocess.check_call(["git", "-C", str(target_dir), "reset", "--hard", f"origin/{{branch}}"])
    else:
        if target_dir.exists():
            shutil.rmtree(target_dir)
        print(f"[Cell 0.1] Cloning {{GITHUB_REPO_URL}} (branch={{branch}}) -> {{target_dir}}...")
        subprocess.check_call([
            "git", "clone", "--branch", branch, "--depth", "1",
            GITHUB_REPO_URL, str(target_dir),
        ])
    return target_dir.resolve()


project_override = PROJECT_ROOT_OVERRIDE or os.getenv("GMM_EM_PROJECT_ROOT")
if project_override:
    PROJECT_ROOT = Path(project_override).expanduser()
    PROJECT_ROOT = (Path.cwd() / PROJECT_ROOT).resolve() if not PROJECT_ROOT.is_absolute() else PROJECT_ROOT.resolve()
    if not _is_project_root(PROJECT_ROOT):
        raise FileNotFoundError(f"PROJECT_ROOT không phải gốc dự án hợp lệ: {{PROJECT_ROOT}}")
elif IN_COLAB:
    PROJECT_ROOT = _sync_github_repo(COLAB_CLONE_DIR, GITHUB_BRANCH)
    if not _is_project_root(PROJECT_ROOT):
        raise FileNotFoundError(f"Thư mục clone từ GitHub không hợp lệ: {{PROJECT_ROOT}}")
else:
    cwd = Path.cwd().resolve()
    candidates = [cwd, *cwd.parents]
    PROJECT_ROOT = next((path.resolve() for path in candidates if _is_project_root(path)), None)
    if PROJECT_ROOT is None:
        raise FileNotFoundError(
            "Không tìm thấy gốc dự án (cần config.py, src/step1_preprocessing, requirements.txt và run_all.py). "
            "Hãy mở notebook từ trong repo hoặc đặt PROJECT_ROOT_OVERRIDE."
        )

os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Kiểm tra các thư viện lõi còn lại (KHÔNG đụng scikit-learn đã khóa ở Cell 0.0).
package_modules = {{
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "threadpoolctl": "threadpoolctl",
    "packaging": "packaging",
}}
missing = [dist for mod, dist in package_modules.items() if importlib.util.find_spec(mod) is None]
if missing:
    if not IN_COLAB:
        raise ImportError(f"Thiếu thư viện {{missing}}. Cài requirements.txt vào kernel .venv rồi chạy lại.")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    importlib.invalidate_caches()


def reload_modules(prefixes=("config", "src", "tools")):
    """Tải lại module 3 lớp bằng importlib.reload (tương thích Python 3.13, KHÔNG dùng autoreload/imp)."""
    loaded = [
        name for name, mod in list(sys.modules.items())
        if mod is not None and any(name == p or name.startswith(p + ".") for p in prefixes)
    ]

    def _reload_priority(name: str):
        if name == "config":
            return (0, 0, name)
        if name == "src.shared.style":
            return (1, 0, name)
        if name.startswith("src.shared"):
            return (2, name.count("."), name)
        return (3, name.count("."), name)

    reloaded = []
    for name in sorted(loaded, key=_reload_priority):
        mod = sys.modules.get(name)
        if mod is not None and getattr(mod, "__spec__", None) is not None:
            importlib.reload(mod)
            reloaded.append(name)
    return reloaded


def sync_and_reload(branch: str = GITHUB_BRANCH, *, pull: bool = True):
    """Kéo code mới nhất từ GitHub rồi reload toàn bộ module (chạy lại riêng cell biểu đồ / kết luận, không refit)."""
    commit = "local"
    if pull and (PROJECT_ROOT / ".git").is_dir():
        subprocess.check_call(["git", "-C", str(PROJECT_ROOT), "fetch", "origin", branch, "--depth", "1"])
        if IN_COLAB:
            subprocess.check_call(["git", "-C", str(PROJECT_ROOT), "reset", "--hard", f"origin/{{branch}}"])
        else:
            subprocess.check_call(["git", "-C", str(PROJECT_ROOT), "pull", "--ff-only", "origin", branch])
        commit = subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    reloaded = reload_modules()
    print(f"[sync_and_reload] HEAD={{commit}} | Đã reload {{len(reloaded)}} module (ctx & model cache giữ nguyên trong RAM).")
    return reloaded


import numpy as np
import pandas as pd
import config
from IPython.display import Image, Markdown, display
from src.shared import conclusions, style

dataset_value = DATASET_PATH_OVERRIDE or os.getenv("GMM_EM_DATASET_PATH") or Path("data") / "BankChurners.csv"
DATASET_PATH = Path(dataset_value).expanduser()
DATASET_PATH = (PROJECT_ROOT / DATASET_PATH).resolve() if not DATASET_PATH.is_absolute() else DATASET_PATH.resolve()

# Tự mở hộp thoại upload trên Colab nếu data/BankChurners.csv chưa có trong bản clone.
if not DATASET_PATH.is_file() and IN_COLAB:
    from google.colab import files as colab_files
    print("Chưa tìm thấy data/BankChurners.csv trong bản clone. Vui lòng chọn tệp BankChurners.csv để tải lên:")
    uploaded = colab_files.upload()
    csv_names = [fname for fname in uploaded.keys() if fname.lower().endswith(".csv")]
    chosen_name = next((n for n in csv_names if "bankchurners" in n.lower()), csv_names[0] if csv_names else None)
    if chosen_name is None:
        raise FileNotFoundError("Không có tệp .csv nào được tải lên Google Colab!")
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATASET_PATH.write_bytes(uploaded[chosen_name])
    print(f"[Cell 0.1] Đã nạp tệp '{{chosen_name}}' -> {{DATASET_PATH}}")

config.DATA_CSV = DATASET_PATH

print({{
    "runtime": "Google Colab" if IN_COLAB else "Local Python",
    "branch": GITHUB_BRANCH,
    "project_root": str(PROJECT_ROOT),
    "dataset_exists": DATASET_PATH.is_file(),
    "dataset_path": str(DATASET_PATH),
    "features": list(config.FEATURES),
    "mount_drive": MOUNT_GOOGLE_DRIVE,
    "python": sys.version.split()[0],
}})
'''


def _setup_cell_0_2() -> str:
    """Cell 0.2 — Tiện ích cập nhật nhanh từ GitHub & reload module không chạy lại mô hình."""
    return '''# =============================================================================
# CELL 0.2 — CẬP NHẬT NHANH BIỂU ĐỒ / KẾT LUẬN TỪ GITHUB (KHÔNG CHẠY LẠI MÔ HÌNH)
# =============================================================================
# Sau khi sửa `src/shared/style.py`, `src/step*/figures.py` hoặc `src/shared/conclusions.py`
# rồi push lên nhánh GitHub: đặt RUN_QUICK_SYNC = True và chạy riêng cell này,
# sau đó chỉ cần chạy lại ĐÚNG cell Lớp 2 (biểu đồ) hoặc Lớp 3 (nhận xét / xuất HTML).
RUN_QUICK_SYNC = False

if RUN_QUICK_SYNC:
    sync_and_reload()
else:
    print("Bỏ qua quick-sync khi Run All. Đặt RUN_QUICK_SYNC = True khi cần kéo cập nhật nhanh không refit.")
'''


def _build_cells(*, colab: bool) -> list:
    """Dựng đầy đủ các cell 3 lớp tách bạch cho toàn chuỗi Step 1 → Step 2 → Step 3."""
    run_label = "colab_b1_b3" if colab else "local_b1_b3"
    return [
        # ---- TRANG BÌA & PHẦN 0 ----
        new_markdown_cell(_cover_markdown(colab=colab)),
        new_markdown_cell(
            "---\n"
            "# PHẦN 0. THIẾT LẬP MÔI TRƯỜNG & NẠP MÃ NGUỒN 3 LỚP TỪ GITHUB\n\n"
            "- **Cell 0.0:** Đồng bộ `scikit-learn==1.10.0` (kiểm tra đĩa trước `import sklearn` và xác minh RAM sau import).\n"
            f"- **Cell 0.1:** Clone nhánh `{GITHUB_BRANCH}` trực tiếp từ GitHub (`MOUNT_GOOGLE_DRIVE = False`), cung cấp `reload_modules()` và `sync_and_reload()` (không dùng `%load_ext autoreload`).\n"
            "- **Cell 0.2:** Tiện ích `git pull` + `reload_modules()` để chạy lại riêng cell biểu đồ (Lớp 2) hoặc kết luận (Lớp 3) mà không refit mô hình."
        ),
        new_code_cell(_setup_cell_0_0()),
        new_code_cell(_setup_cell_0_1()),
        new_code_cell(_setup_cell_0_2()),

        # ---- CHƯƠNG 1 (STEP 1) ----
        new_markdown_cell(
            "---\n"
            "# CHƯƠNG 1. PHÂN TÍCH DỮ LIỆU VÀ TIỀN XỬ LÝ (STEP 1)\n\n"
            "## 1.1. [Lớp 1] Thực thi pipeline B1 (`src.step1_preprocessing`) & [Lớp 3] Kiểm định chất lượng dữ liệu\n\n"
            "Chạy duy nhất **Lớp 1** (`b1.run`) để kiểm định dữ liệu, chia Train/Test, tính EDA, 4 phép scale, "
            "lưu bảng CSV và Checkpoint Train vào `ctx`. Các cell `1.3–1.5` gọi trực tiếp **Lớp 2** (`figures.py`) "
            "và **Lớp 3** (`conclusions.py`) từ `ctx` nên có thể chỉnh sửa và chạy lại độc lập."
        ),
        new_code_cell(f'''from datetime import datetime
import time
from threadpoolctl import threadpool_limits
from src.shared.numbers import NumberStore
from src.step1_preprocessing import pipeline as b1
from src.step1_preprocessing import figures as b1_figures

RUN_MODE = "diagnostic"  # Artifact lưu cô lập trong outputs/.staging/; không publish official.
RUN_ID = "{run_label}_" + datetime.now().strftime("%Y%m%d_%H%M%S")
config.OUT_DIR = PROJECT_ROOT / "outputs" / ".staging" / RUN_ID
OUTPUT_PATHS = config.activate_output_mode(RUN_MODE)
OUTPUT_PATHS.root.mkdir(parents=True, exist_ok=False)
RUN_STARTED = time.perf_counter()
store = NumberStore(official=False)
print("Thư mục staging của lần chạy:", OUTPUT_PATHS.root)

if not DATASET_PATH.is_file():
    raise FileNotFoundError(
        f"Không tìm thấy BankChurners.csv tại {{DATASET_PATH}}. "
        "Đặt tệp trong data/ hoặc sửa DATASET_PATH_OVERRIDE."
    )

with threadpool_limits(limits=1):
    STEP1_STARTED = time.perf_counter()
    ctx = b1.run({{
        "n_init": config.N_INIT,
        "run_mode": RUN_MODE,
        "output_paths": OUTPUT_PATHS,
        "include_preprocessing_diagnostics": False,
    }}, store)
    STEP1_RUNTIME = time.perf_counter() - STEP1_STARTED

df, idx_train, idx_test = ctx["df"], ctx["idx_train"], ctx["idx_test"]
X_train, X_test = ctx["X_train"], ctx["X_test"]
Z_train, Z_test = ctx["Z_train"], ctx["Z_test"]
scaler, churn, credit_limit = ctx["scaler"], ctx["churn"], ctx["credit_limit"]

data_schema = pd.read_csv(OUTPUT_PATHS.tables / "data_schema.csv")
data_quality = pd.read_csv(OUTPUT_PATHS.tables / "data_quality.csv")
display(data_schema)
display(data_quality)
conclusions.render_b1_quality_note(data_quality)
'''),
        new_markdown_cell(
            "---\n"
            "## 1.2. [Lớp 3] Phân chia tập Train / Test (80/20)\n\n"
            "Hiển thị bảng `split_summary.csv` đã tính ở Lớp 1 và nhận xét động từ `conclusions.py`."
        ),
        new_code_cell('''split_summary = pd.read_csv(OUTPUT_PATHS.tables / "split_summary.csv")
display(split_summary)
display(split_summary[["train_test_disjoint", "coverage_complete", "reproducible"]].T.rename(columns={0: "Kiểm định"}))
conclusions.render_b1_split_note(split_summary)
'''),
        new_markdown_cell(
            "---\n"
            "## 1.3. [Lớp 2 → Lớp 3] Phân tích khám phá dữ liệu (EDA trên `X_train`, đơn vị gốc)\n\n"
            "Gọi trực tiếp hàm vẽ **Lớp 2** (`b1_figures.plot_eda`, histogram `bins='fd'`) từ `ctx['X_train']` và nhận xét **Lớp 3** (`conclusions.render_b1_eda_note`)."
        ),
        new_code_cell('''train_eda = pd.read_csv(OUTPUT_PATHS.tables / "train_eda.csv")
correlation = pd.read_csv(OUTPUT_PATHS.tables / "correlation.csv")
display(train_eda)
display(correlation)

# Lớp 2: Vẽ trực tiếp từ X_train đã tính trong ctx (không fit lại).
eda_fig_path = str(b1_figures.plot_eda(ctx["X_train"]))
ctx["b1_artifacts"]["figures"]["eda"] = eda_fig_path
display(Image(filename=eda_fig_path))

# Lớp 3: Nhận xét động từ bảng CSV & ctx.
conclusions.render_b1_eda_note(train_eda, correlation, ctx=ctx)
'''),
        new_markdown_cell(
            "---\n"
            "## 1.4. [Lớp 2 → Lớp 3] So sánh 4 phương pháp tiền xử lý (`raw`, `standard`, `minmax`, `robust`)\n\n"
            "Gọi trực tiếp `b1_figures.plot_scalers` từ dữ liệu đã biến đổi trong `ctx['preprocessing_contrast']` (mỗi panel dùng hệ trục riêng)."
        ),
        new_code_cell('''scale_stats = pd.read_csv(OUTPUT_PATHS.tables / "preprocessing_scale_stats.csv")
display(scale_stats)

# Lớp 2: Vẽ trực tiếp từ kết quả 4 scaler đã lưu trong ctx.
prep_fig_path = str(b1_figures.plot_scalers(ctx["X_train"], ctx["preprocessing_contrast"]["transformed"]))
ctx["b1_artifacts"]["figures"]["preprocessing"] = prep_fig_path
display(Image(filename=prep_fig_path))

# Lớp 3: Nhận xét động.
conclusions.render_b1_scalers_note(scale_stats)
'''),
        new_markdown_cell(
            "---\n"
            "## 1.5. [Lớp 2 → Lớp 3] Trực quan hóa Trước/Sau `StandardScaler` (`aspect='equal'` & KDE Scott × 1)\n\n"
            "Gọi trực tiếp các hàm vẽ **Lớp 2** từ `src.step1_preprocessing.figures` (không refit scaler): "
            "scatter cùng tỉ lệ hai trục (`aspect='equal'`), lưới 2×3 (`bins='fd'`) và mật độ biên KDE Scott × 1 (peak prominence 5%, đuôi ±3×bw)."
        ),
        new_code_cell('''# Lớp 2: Vẽ toàn bộ bộ hình Trước/Sau StandardScaler & KDE từ X_train, Z_train trong ctx.
b1_extra_figs = {
    "before_after_equal_scale": str(b1_figures.plot_before_after_equal_scale(ctx["X_train"], ctx["Z_train"])),
    "before_after_distributions": str(b1_figures.plot_before_after_distributions(ctx["X_train"], ctx["Z_train"])),
    "kde_peaks_raw": str(b1_figures.plot_kde_peaks(ctx["X_train"], standardized=False)),
    "kde_peaks_standardized": str(b1_figures.plot_kde_peaks(ctx["Z_train"], standardized=True)),
}
ctx["b1_artifacts"]["figures"].update(b1_extra_figs)
ctx["b1_artifacts"]["kde_peaks_summary"] = b1_figures.summarize_kde_peaks(ctx["X_train"], ctx["Z_train"])

for fig_path in b1_extra_figs.values():
    display(Image(filename=fig_path))

# Lớp 3: Nhận xét động (đọc peak KDE trực tiếp từ ctx).
conclusions.render_b1_before_after_note(ctx)
'''),
        new_markdown_cell(
            "---\n"
            "## 1.6. [Lớp 3] Quyết định chuẩn hóa đã duyệt, Data Contract & Kết luận Chương 1\n\n"
            "Tổng hợp cấu hình scaler đã khóa (`SCALER_CHOSEN = 'standard'`), Data Contract và bàn giao checkpoint Train sang Step 2."
        ),
        new_code_cell('''display(pd.Series({
    "SCALER_CHOSEN": config.SCALER_CHOSEN,
    "scaler_class": type(scaler).__name__,
    "train_shape": Z_train.shape,
    "test_shape": Z_test.shape,
    "train_mean": scaler.mean_.tolist(),
    "train_scale": scaler.scale_.tolist(),
    "runtime_seconds": round(STEP1_RUNTIME, 3),
}, name="Giá trị đã duyệt").to_frame())

contract = pd.DataFrame([
    {"key": key, "type": type(value).__name__, "shape": str(getattr(value, "shape", "—")),
     "dtype": str(getattr(value, "dtype", "—"))}
    for key, value in {
        "df": df, "idx_train": idx_train, "idx_test": idx_test,
        "X_train": X_train, "X_test": X_test, "Z_train": Z_train,
        "Z_test": Z_test, "scaler": scaler, "churn": churn,
        "credit_limit": credit_limit,
    }.items()
])
display(contract)
display(pd.Series(ctx["b1_artifacts"]["checkpoint"], name="Checkpoint files").to_frame())
conclusions.render_b1_summary_note(ctx, runtime_seconds=STEP1_RUNTIME)
'''),

        # ---- CHƯƠNG 2 (STEP 2) ----
        new_markdown_cell(
            "---\n"
            "# CHƯƠNG 2. LỰA CHỌN MÔ HÌNH GMM – EM (STEP 2)\n\n"
            "## 2.1. [Lớp 1] Cơ sở toán học GMM–EM, số tham số tự do & cấu hình live\n\n"
            "Với $D = 2$, số tham số tự do gồm trọng số `K − 1`, tâm `K·D` và hiệp phương sai (`full`, `tied`, `diag`, `spherical`). "
            "$\\mathrm{BIC} = -2\\ell + p\\ln N$, $\\mathrm{AIC} = -2\\ell + 2p$, $\\Delta\\mathrm{BIC}(K) = \\mathrm{BIC}(K-1) - \\mathrm{BIC}(K)$ (riêng từng covariance, $K=1$ để NA), "
            "$\\mathrm{ICL}_{\\mathrm{MAP}} = \\mathrm{BIC} - 2\\sum_i \\ln(\\max_k \\gamma_{ik})$. "
            "5-Fold CV fit lại `StandardScaler` riêng trên từng `fold-train` và báo cáo `mean ± sample SD` (`ddof=1`)."
        ),
        new_code_cell('''display(pd.Series({
    "train_shape": Z_train.shape,
    "K_RANGE": list(config.K_RANGE),
    "COV_TYPES": list(config.COV_TYPES),
    "N_INIT": config.N_INIT,
    "INIT_PARAMS": config.INIT_PARAMS,
    "REG_COVAR": config.REG_COVAR,
    "TOL": config.TOL,
    "MAX_ITER": config.MAX_ITER,
    "CV_FOLDS": config.CV_FOLDS,
    "BORDER_THRESHOLD": config.BORDER_THRESHOLD,
    "K_CHOSEN (approved)": config.K_CHOSEN,
    "COV_CHOSEN (approved)": config.COV_CHOSEN,
}, name="Cấu hình B2 đang dùng").to_frame())
assert X_train.shape == Z_train.shape and X_train.shape[1] == len(config.FEATURES)
'''),
        new_markdown_cell(
            "---\n"
            "## 2.2. [Lớp 1] Thực nghiệm Grid Search (40 mô hình) & 5-Fold CV (200 folds)\n\n"
            "Chạy **Lớp 1** (`b2.run`) **một lần duy nhất** để fit 40 mô hình + 200 fold CV, lưu toàn bộ CSV và cache `ctx['grid']['models']`. "
            "Các cell `2.3–2.5` chỉ tái sử dụng cache từ `ctx` để vẽ biểu đồ (Lớp 2) và diễn giải (Lớp 3) mà không fit lại."
        ),
        new_code_cell('''from src.step2_model_selection import pipeline as b2
from src.step2_model_selection import figures as b2_figures

B2_CTX = dict(ctx)
B2_CTX.update({
    "X_train": X_train,
    "Z_train": Z_train,
    "scaler": scaler,
    "n_init": config.N_INIT,
    "run_mode": RUN_MODE,
    "output_paths": OUTPUT_PATHS,
    "include_fitted_visualizations": False,  # Lớp 2 vẽ tách riêng ở cell 2.4 & 2.5 từ cache ctx["grid"]
})

with threadpool_limits(limits=1):
    STEP2_STARTED = time.perf_counter()
    ctx = b2.run(B2_CTX, store)
    STEP2_RUNTIME = time.perf_counter() - STEP2_STARTED

store.save(OUTPUT_PATHS.numbers_json)
grid_table = pd.read_csv(OUTPUT_PATHS.tables / "grid_bic.csv")
criteria_table = pd.read_csv(OUTPUT_PATHS.tables / "criteria_table.csv")
cv_folds = pd.read_csv(OUTPUT_PATHS.tables / "cv_folds.csv")
print(f"Hoàn tất Lớp 1 B2 trong {STEP2_RUNTIME:.2f}s | Grid valid: {int(grid_table['valid'].sum())}/{len(grid_table)} | CV valid: {int(cv_folds['valid'].sum())}/{len(cv_folds)}")
conclusions.render_b2_grid_cv_note(ctx)
'''),
        new_markdown_cell(
            "---\n"
            "## 2.3. [Lớp 2 → Lớp 3] Tổng hợp đa tiêu chí & 5 biểu đồ đối chứng 4 Covariance\n\n"
            "Gọi trực tiếp 5 hàm vẽ **Lớp 2** từ `b2_figures` bằng dữ liệu trong `ctx` và nhận xét **Lớp 3** (`conclusions.render_b2_multicriteria_note`)."
        ),
        new_code_cell('''display(ctx["b2_selection"]["criteria_winners"])
display(pd.DataFrame([ctx["k_choice"]["proposal"]]))
display(criteria_table)

# Lớp 2: Vẽ lại toàn bộ 5 biểu đồ tiêu chí trực tiếp từ ctx (không refit).
b2_core_figs = {
    "bic_grid": str(b2_figures.plot_bic_grid(ctx["grid"])),
    "bic_vs_icl": str(b2_figures.plot_bic_vs_icl(ctx["criteria"])),
    "delta_bic": str(b2_figures.plot_dbic(ctx["criteria"])),
    "selection_metrics": str(b2_figures.plot_selection_metrics(ctx["criteria"])),
    "cov_types": str(b2_figures.plot_cov_types()),
}
ctx["b2_artifacts"]["figures"].update(b2_core_figs)
for fig_path in b2_core_figs.values():
    display(Image(filename=fig_path))

# Lớp 3: Phân tích đa tiêu chí động.
conclusions.render_b2_multicriteria_note(ctx)
'''),
        new_markdown_cell(
            "---\n"
            "## 2.4. [Lớp 2 → Lớp 3] Trực quan hóa Fitted GMM theo $K = 1 \\dots 10$ (`full`, tái dùng cache)\n\n"
            "Gọi trực tiếp `b2_figures.plot_fitted_k_grid` từ model cache `ctx['grid']['models']` trên cả **Standardized Space (`aspect='equal'`)** "
            "và **Original Space** ($\\boldsymbol{\\Sigma}_{\\text{orig}} = S\\boldsymbol{\\Sigma}_z S$, ellipse $2\\sigma$ tham số)."
        ),
        new_code_cell('''# Lớp 2: Vẽ K-grid trực tiếp từ model cache (không refit).
k_grid_std = str(b2_figures.plot_fitted_k_grid(
    ctx["Z_train"], ctx["grid"], highlight_k=config.K_CHOSEN,
))
k_grid_orig = str(b2_figures.plot_fitted_k_grid(
    ctx["Z_train"], ctx["grid"],
    X_train=ctx["X_train"], scaler=ctx["scaler"],
    space="original", highlight_k=config.K_CHOSEN,
))
ctx["b2_artifacts"]["figures"].update({
    "fitted_k_grid": k_grid_std,
    "fitted_k_grid_original": k_grid_orig,
})
display(Image(filename=k_grid_std))
display(Image(filename=k_grid_orig))

# Lớp 3: Nhận xét động.
conclusions.render_b2_fitted_k_grid_note(ctx)
'''),
        new_markdown_cell(
            "---\n"
            "## 2.5. [Lớp 2 → Lớp 3] Trực quan hóa so sánh 4 cấu trúc Covariance tại $K = 4$ (tái dùng cache)\n\n"
            "Gọi trực tiếp `b2_figures.plot_fitted_covariance_comparison` từ model cache `ctx['grid']['models']` "
            "trên cả **Standardized Space (`aspect='equal'`)** và **Original Space**."
        ),
        new_code_cell('''# Lớp 2: Vẽ so sánh 4 covariance tại K_CHOSEN trực tiếp từ cache (không refit).
cov_cmp_std = str(b2_figures.plot_fitted_covariance_comparison(
    ctx["Z_train"], ctx["grid"], config.K_CHOSEN, highlight_cov=config.COV_CHOSEN,
))
cov_cmp_orig = str(b2_figures.plot_fitted_covariance_comparison(
    ctx["Z_train"], ctx["grid"], config.K_CHOSEN,
    X_train=ctx["X_train"], scaler=ctx["scaler"],
    space="original", highlight_cov=config.COV_CHOSEN,
))
ctx["b2_artifacts"]["figures"].update({
    "fitted_covariance": cov_cmp_std,
    "fitted_covariance_original": cov_cmp_orig,
})
display(Image(filename=cov_cmp_std))
display(Image(filename=cov_cmp_orig))

# Lớp 3: Nhận xét động.
conclusions.render_b2_fitted_covariance_note(ctx)
'''),
        new_markdown_cell(
            "---\n"
            "## 2.6. [Lớp 3] Kết luận Chương 2 & Khóa cấu hình sang Step 3"
        ),
        new_code_cell('''conclusions.render_b2_summary_note(ctx)
'''),

        # ---- CHƯƠNG 3 (STEP 3) ----
        new_markdown_cell(
            "---\n"
            "# CHƯƠNG 3. HUẤN LUYỆN MÔ HÌNH CHỐT, CHẨN ĐOÁN SUY BIẾN EM & MINH HỌA (STEP 3)\n\n"
            "## 3.1. [Lớp 1] Cơ sở toán học EM, kỷ luật B3 & kiểm tra phiên bản `scikit-learn==1.10.0`\n\n"
            "- **E-step (log-domain bằng `logsumexp`):** "
            "$\\gamma_{ik} = \\frac{\\pi_k \\,\\mathcal{N}(\\mathbf{z}_i \\mid \\boldsymbol{\\mu}_k, \\boldsymbol{\\Sigma}_k)}{\\sum_{j=1}^{K} \\pi_j \\,\\mathcal{N}(\\mathbf{z}_i \\mid \\boldsymbol{\\mu}_j, \\boldsymbol{\\Sigma}_j)}$\n"
            "- **M-step (regularization $\\lambda = 10^{-5}$):** "
            "$N_k = \\sum_i \\gamma_{ik},\\; \\pi_k = N_k / N,\\; \\boldsymbol{\\mu}_k = \\frac{1}{N_k}\\sum_i \\gamma_{ik}\\mathbf{z}_i,\\; "
            "\\boldsymbol{\\Sigma}_k = \\frac{1}{N_k}\\sum_i \\gamma_{ik}(\\mathbf{z}_i - \\boldsymbol{\\mu}_k)(\\mathbf{z}_i - \\boldsymbol{\\mu}_k)^\\top + \\lambda I$.\n"
            "- **Kỷ luật B3:** Chỉ dùng `Z_train`, giữ `N_INIT = 20`, tách bạch `actual_mean_ll` với `lower_bound_`, không mutate model."
        ),
        new_code_cell('''import json
import sklearn
from src.step3_training import fit as b3_fit

if sklearn.__version__ != b3_fit.SUPPORTED_TRACE_SKLEARN:
    raise RuntimeError(
        f"Trace B3 yêu cầu scikit-learn=={b3_fit.SUPPORTED_TRACE_SKLEARN}; "
        f"môi trường hiện tại là {sklearn.__version__}."
    )

display(pd.Series({
    "train_shape": Z_train.shape,
    "features": list(config.FEATURES),
    "K_CHOSEN": config.K_CHOSEN,
    "COV_CHOSEN": config.COV_CHOSEN,
    "N_INIT": config.N_INIT,
    "INIT_PARAMS": config.INIT_PARAMS,
    "REG_COVAR": config.REG_COVAR,
    "TOL": config.TOL,
    "MAX_ITER": config.MAX_ITER,
    "SEED": config.SEED,
    "sklearn_version": sklearn.__version__,
}, name="Cấu hình B3 đang dùng").to_frame())
'''),
        new_markdown_cell(
            "---\n"
            "## 3.2. [Lớp 1 → Lớp 3] Thực thi pipeline B3, mô hình chính (`K = 4`, `full`) & 4 tiêu chí chống suy biến EM\n\n"
            "Chạy **Lớp 1** (`b3.run`) một lần duy nhất để refit + trace winning restart + đối chứng `tol` + minh họa NumPy `K=2`, "
            "lưu toàn bộ CSV/JSON và model vào `ctx`. Sau đó gọi **Lớp 3** (`conclusions.render_b3_degeneracy_note`)."
        ),
        new_code_cell('''from src.step3_training import pipeline as b3
from src.step3_training import figures as b3_figures

B3_CTX = dict(ctx)
B3_CTX.update({
    "X_train": X_train,
    "Z_train": Z_train,
    "scaler": scaler,
    "n_init": config.N_INIT,
    "run_mode": RUN_MODE,
    "output_paths": OUTPUT_PATHS,
})

with threadpool_limits(limits=1):
    STEP3_STARTED = time.perf_counter()
    ctx = b3.run(B3_CTX, store)
    STEP3_RUNTIME = time.perf_counter() - STEP3_STARTED

model = ctx["model"]
order = ctx["order"]
summary = ctx["diagnostics"]["summary"]
means_orig = scaler.inverse_transform(model.means_)
map_counts = summary["map_count_by_component"]
min_eigs = summary["minimum_eigenvalue_by_component"]

summary_scalars = pd.Series({
    "n_samples (Train)": summary["n_samples"],
    "k / covariance_type": f'{summary["k"]} / {summary["covariance_type"]}',
    "n_init / init_params / seed": f'{summary["n_init"]} / {summary["init_params"]} / {summary["seed"]}',
    "converged": summary["converged"],
    "n_iter": summary["n_iter"],
    "actual_mean_ll (model.score)": summary["actual_mean_ll"],
    "actual_total_ll": summary["actual_total_ll"],
    "sklearn lower_bound_ (tách riêng)": summary["lower_bound"],
    "minimum_weight": summary["minimum_weight"],
    "weight_sum": summary["weight_sum"],
    "min_eigenvalue_overall": min(min_eigs),
    "minimum_map_cluster_size": summary["minimum_map_cluster_size"],
    "warnings": "; ".join(ctx["diagnostics"]["warnings"]) or "None",
    "step3_runtime_seconds": round(STEP3_RUNTIME, 3),
}, name="Giá trị quan sát").to_frame()
display(summary_scalars)

component_rows = []
for display_rank, comp_id in enumerate(order, start=1):
    cov = model.covariances_[comp_id]
    component_rows.append({
        "display_cluster": f"C{display_rank}",
        "sklearn_component_id": int(comp_id),
        "weight_pi": float(model.weights_[comp_id]),
        "mean_z_ct": float(model.means_[comp_id, 0]),
        "mean_z_amt": float(model.means_[comp_id, 1]),
        "mean_orig_ct": float(means_orig[comp_id, 0]),
        "mean_orig_amt": float(means_orig[comp_id, 1]),
        "cov_11": float(cov[0, 0]),
        "cov_12": float(cov[0, 1]),
        "cov_22": float(cov[1, 1]),
        "min_eigenvalue": float(min_eigs[comp_id]),
        "map_count_train": int(map_counts[comp_id]),
    })
display(pd.DataFrame(component_rows))
conclusions.render_b3_degeneracy_note(ctx)
'''),
        new_markdown_cell(
            "---\n"
            "## 3.3. [Lớp 3] Độ nhạy `tol` (`1e-3` vs `1e-6`) và quyết định `N_INIT = 20`"
        ),
        new_code_cell('''tol_df = pd.read_csv(OUTPUT_PATHS.tables / "tol_sensitivity.csv")
display(tol_df)
display(pd.Series(ctx["n_init_diagnostics"], name="n_init_diagnostics").to_frame())
conclusions.render_b3_tol_ninit_note(ctx, tol_df=tol_df)
'''),
        new_markdown_cell(
            "---\n"
            "## 3.4. [Lớp 2 → Lớp 3] Winning-Restart Trajectory (`scikit-learn==1.10.0`) & 3 biểu đồ hội tụ\n\n"
            "Gọi trực tiếp `b3_figures.plot_em_snapshots` và `b3_figures.plot_ll_curve` từ `ctx['diagnostics']['trace']` "
            "(không chạy lại EM/Trace), sau đó gọi nhận xét **Lớp 3** (`conclusions.render_b3_trace_note`)."
        ),
        new_code_cell('''trace_meta = ctx["diagnostics"]["trace"]
restart_df = pd.DataFrame(trace_meta["restart_summaries"])
restart_df["is_winner"] = restart_df["restart_id"] == trace_meta["restart_id"]
print(
    f"Tổng số restart: {len(restart_df)} | Winning restart ID: {trace_meta['restart_id']} "
    f"| Số M-step thực tế: {trace_meta['n_iter']} | Converged: {trace_meta['converged']}"
)
display(restart_df.sort_values("lower_bound", ascending=False).head(10))

trace_params_df = pd.read_csv(OUTPUT_PATHS.tables / "em_trace_parameters.csv")
ll_by_iter = (
    trace_params_df[["iteration", "phase", "actual_mean_ll", "actual_total_ll",
                     "sklearn_lower_bound", "lower_bound_delta", "converged_at_iteration"]]
    .drop_duplicates()
    .sort_values("iteration")
)
display(ll_by_iter)

# Lớp 2: Vẽ lại 3 biểu đồ trajectory trực tiếp từ trace trong ctx (không refit).
plot_trace_ctx = b3.build_plot_trace_context(trace_meta, ctx["Z_train"], ctx["order"])
em_snap_figs = b3_figures.plot_em_snapshots(plot_trace_ctx)
em_ll_fig = b3_figures.plot_ll_curve(trace_meta)
ctx["b3_artifacts"]["figures"].update({"em_snapshots": em_snap_figs, "em_ll_curve": em_ll_fig})

display(Image(filename=em_snap_figs["panel"]))
display(Image(filename=em_snap_figs["mean_trajectory"]))
display(Image(filename=em_ll_fig))

# Lớp 3: Nhận xét động.
conclusions.render_b3_trace_note(ctx)
'''),
        new_markdown_cell(
            "---\n"
            "## 3.5. [Lớp 3] Minh họa NumPy EM (`K = 2`) — Tách biệt khỏi mô hình chính"
        ),
        new_code_cell('''em_k2_tables = {
    name: pd.read_csv(ctx["b3_artifacts"]["tables"][f"em_k2_{name}"])
    for name in ("init_parameters", "e_step_sample_1", "m_step_1", "ll_history", "final_parameters")
}
for label, key in (
    ("Init parameters (K=2)", "init_parameters"),
    ("E-step vòng 1 trên 10 mẫu cố định (log-domain & gamma)", "e_step_sample_1"),
    ("M-step vòng 1 trên toàn bộ N dòng Train", "m_step_1"),
    ("Lịch sử actual LL (NumPy K=2)", "ll_history"),
    ("Final parameters (K=2)", "final_parameters"),
):
    print(f"\\n--- {label} ---")
    display(em_k2_tables[key])
conclusions.render_b3_numpy_k2_note(ctx)
'''),
        new_markdown_cell(
            "---\n"
            "## 3.6. [Lớp 2 → Lớp 3] Biểu đồ phân cụm cuối trên Train (`aspect='equal'`, ellipse $2\\sigma$) & Handoff Step 4\n\n"
            "Gọi trực tiếp `b3_figures.plot_clusters(ctx['model'], ctx['Z_train'])` (không refit) và nhận xét tổng kết **Lớp 3**."
        ),
        new_code_cell('''# Lớp 2: Vẽ lại biểu đồ phân cụm cuối trực tiếp từ model đã khóa trong ctx.
final_cluster_fig = b3_figures.plot_clusters(ctx["model"], ctx["Z_train"])
ctx["b3_artifacts"]["figures"]["final_clusters"] = final_cluster_fig
display(Image(filename=final_cluster_fig))

integration_meta = json.loads(
    (OUTPUT_PATHS.root / "step3_integration_metadata.json").read_text(encoding="utf-8")
)
display(pd.Series({
    "run_id": integration_meta["run_id"],
    "mode": integration_meta["mode"],
    "official": integration_meta["official"],
    "train_shape": integration_meta["train"]["shape"],
    "train_sha256": integration_meta["train"]["sha256"][:16] + "...",
    "b2_grid_reference_status": integration_meta["b2_grid_reference"]["status"],
    "n_init_diagnostics_status": integration_meta["n_init_diagnostics"]["status"],
}, name="Step 3 Integration Metadata").to_frame())

b3_contract = pd.DataFrame([
    {"ctx_key": key, "type": type(ctx[key]).__name__,
     "detail": str(getattr(ctx[key], "shape", list(ctx[key].keys()) if isinstance(ctx[key], dict) else "fitted estimator"))}
    for key in ("model", "order", "diagnostics", "em_trace", "n_init_diagnostics", "b3_artifacts")
])
display(b3_contract)

# Lớp 3: Kết luận Chương 3 & Handoff sang Step 4.
conclusions.render_b3_final_summary_note(ctx, runtime_seconds=STEP3_RUNTIME)
'''),

        # ---- PHẦN BÀN GIAO (LỚP 3) ----
        new_markdown_cell(
            "---\n"
            "# PHẦN BÀN GIAO [LỚP 3]. TỔNG HỢP KẾT LUẬN, BÁO CÁO HTML TỰ CHỨA & GÓI `.ZIP`\n\n"
            "Hiển thị lập luận tổng hợp kết luận xuyên suốt Step 1–3, xuất `run_metadata.json`, "
            "xuất báo cáo HTML tự chứa bằng `conclusions.export_self_contained_html_report(...)` và các báo cáo từng bước từ `tools/build_step_reports.py`, "
            "nén toàn bộ CSV/JSON/PNG/HTML thành `.zip` và tự động tải xuống khi chạy trên Google Colab."
        ),
        new_code_cell('''import hashlib
import importlib.metadata
import platform

from tools.build_step_reports import build as build_step_reports

source_paths = [
    "config.py",
    "src/shared/style.py",
    "src/shared/conclusions.py",
    "src/step1_preprocessing/pipeline.py",
    "src/step1_preprocessing/load.py",
    "src/step1_preprocessing/split.py",
    "src/step1_preprocessing/eda.py",
    "src/step1_preprocessing/scale.py",
    "src/step1_preprocessing/figures.py",
    "src/step2_model_selection/pipeline.py",
    "src/step2_model_selection/grid.py",
    "src/step2_model_selection/criteria.py",
    "src/step2_model_selection/pick_k.py",
    "src/step2_model_selection/figures.py",
    "src/step3_training/pipeline.py",
    "src/step3_training/fit.py",
    "src/step3_training/diagnostics.py",
    "src/step3_training/em_trace.py",
    "src/step3_training/figures.py",
]
runtime_info = {
    "step1": round(float(STEP1_RUNTIME), 3),
    "step2": round(float(STEP2_RUNTIME), 3),
    "step3": round(float(STEP3_RUNTIME), 3),
    "total": round(float(time.perf_counter() - RUN_STARTED), 3),
}

# Lớp 3: Hiển thị lập luận tổng hợp kết luận xuyên suốt.
conclusions.render_overall_synthesis_note(ctx, runtime_info=runtime_info)

metadata = {
    "run_id": RUN_ID,
    "run_mode": RUN_MODE,
    "result_status": "diagnostic; approved config unchanged; official outputs untouched",
    "dataset": {
        "path": str(config.DATA_CSV.relative_to(PROJECT_ROOT)) if config.DATA_CSV.is_relative_to(PROJECT_ROOT) else str(config.DATA_CSV),
        "sha256": hashlib.sha256(config.DATA_CSV.read_bytes()).hexdigest(),
        "n_rows": len(ctx["df"]),
        "n_columns": ctx["df"].shape[1],
    },
    "config": {
        "features": list(config.FEATURES),
        "test_size": config.TEST_SIZE,
        "shuffle": True,
        "stratify": config.STRATIFY,
        "seed": config.SEED,
        "scaler_chosen": config.SCALER_CHOSEN,
        "k_range": list(config.K_RANGE),
        "covariance_types": list(config.COV_TYPES),
        "n_init": config.N_INIT,
        "reg_covar": config.REG_COVAR,
        "tol": config.TOL,
        "max_iter": config.MAX_ITER,
        "cv_folds": config.CV_FOLDS,
        "border_threshold": config.BORDER_THRESHOLD,
        "approved_decision": {"K": config.K_CHOSEN, "covariance": config.COV_CHOSEN, "status": "kept unchanged"},
    },
    "split": {
        "n_train": len(ctx["idx_train"]),
        "n_test": len(ctx["idx_test"]),
        "train_indices_sha256": hashlib.sha256(np.asarray(ctx["idx_train"], dtype="<i8").tobytes()).hexdigest(),
    },
    "step2_proposal": ctx["k_choice"]["proposal"],
    "grid": {
        "candidates": len(grid_table),
        "valid": int(grid_table["valid"].sum()),
        "converged": int(grid_table["converged"].sum()),
        "with_warnings": int(grid_table["warnings"].fillna("").ne("").sum()),
    },
    "cross_validation": {
        "candidates": int(cv_folds[["K", "covariance_type"]].drop_duplicates().shape[0]),
        "fold_rows": len(cv_folds),
        "valid_folds": int(cv_folds["valid"].sum()),
        "folds_per_candidate": config.CV_FOLDS,
        "with_warnings": int(cv_folds["warnings"].fillna("").ne("").sum()),
    },
    "runtime_seconds": runtime_info,
    "python": platform.python_version(),
    "packages": {
        name: importlib.metadata.version(name)
        for name in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "threadpoolctl")
    },
    "source_files": {
        name: hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest()
        for name in source_paths
        if (PROJECT_ROOT / name).is_file()
    },
    "artifacts_root": str(OUTPUT_PATHS.root.relative_to(PROJECT_ROOT)),
}
OUTPUT_PATHS.metadata_json.write_text(
    json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
)

# Lớp 3: Xuất báo cáo HTML tự chứa tổng hợp + các báo cáo HTML theo bước + gói .zip bàn giao.
combined_html = conclusions.export_self_contained_html_report(OUTPUT_PATHS.root, ctx, metadata)
step_htmls = build_step_reports(OUTPUT_PATHS.root, ctx, metadata)
zip_path = conclusions.bundle_outputs_zip(OUTPUT_PATHS.root, zip_name=f"{RUN_ID}_bundle.zip")

artifact_paths = sorted(path for path in OUTPUT_PATHS.root.rglob("*") if path.is_file())
display(pd.DataFrame([
    {"file": path.name, "relative_path": path.relative_to(OUTPUT_PATHS.root).as_posix(), "bytes": path.stat().st_size}
    for path in artifact_paths
]))
print("Báo cáo HTML tự chứa tổng hợp (Lớp 3):", combined_html)
print("Báo cáo HTML theo từng bước:", [str(p) for p in step_htmls])
print("Gói nén bàn giao (.zip):", zip_path, f"({zip_path.stat().st_size / 1024:.1f} KB)")

if IN_COLAB and AUTO_DOWNLOAD_ZIP:
    from google.colab import files as colab_files
    colab_files.download(str(zip_path))
'''),
    ]


def _write_notebook(path: Path, cells: list, *, colab: bool) -> None:
    notebook = new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
        "colab": {"name": path.name, "provenance": []} if colab else {},
    })
    nbformat.write(notebook, path)


def build(*, targets=NOTEBOOK_TARGETS) -> list[Path]:
    """Sinh đúng 2 notebook 3 lớp: GMM_EM_BankChurners.ipynb (Local) và GMM_EM_BankChurnersColab.ipynb (Colab)."""
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    built = []
    for path in targets:
        path = Path(path)
        is_colab = "colab" in path.stem.lower()
        _write_notebook(path, _build_cells(colab=is_colab), colab=is_colab)
        cell_count = len(nbformat.read(path, as_version=4).cells)
        print(f"Built {path} ({cell_count} cells)")
        built.append(path)
    return built


if __name__ == "__main__":
    build()

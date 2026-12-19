"""Generate concise, source-driven B1/B2 notebooks and a combined B1+B2 notebook."""

from datetime import datetime
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
REQUESTED = (
    NOTEBOOKS / "01_Data_Preprocessing.ipynb",
    NOTEBOOKS / "01_Data_Preprocessing_Colab.ipynb",
    NOTEBOOKS / "02_Model_Selection.ipynb",
    NOTEBOOKS / "02_Model_Selection_Colab.ipynb",
    NOTEBOOKS / "GMM_EM_Step1_Step2.ipynb",
    NOTEBOOKS / "GMM_EM_Colab_Updated.ipynb",
)


def _setup(*, colab=False):
    """Find the real project root, mount Drive on Colab, and validate dependencies."""
    code = '''import os, sys
import importlib
import importlib.util
import subprocess
from pathlib import Path

try:
    IN_COLAB = "google.colab" in sys.modules or importlib.util.find_spec("google.colab") is not None
except (ImportError, ModuleNotFoundError):
    IN_COLAB = False
MOUNT_GOOGLE_DRIVE = IN_COLAB  # Local không mount; Colab dùng Drive theo mặc định.
PROJECT_ROOT_OVERRIDE = None  # Nếu cần, đặt đúng thư mục có config.py, src/, requirements.txt.
DATASET_PATH_OVERRIDE = None  # CSV mặc định là data/BankChurners.csv trong project root.
if IN_COLAB and MOUNT_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")

def _is_project_root(path):
    return (
        (path / "config.py").is_file()
        and (path / "src" / "step1_preprocessing").is_dir()
        and (path / "requirements.txt").is_file()
        and (path / "run_all.py").is_file()
    )

project_override = PROJECT_ROOT_OVERRIDE or os.getenv("GMM_EM_PROJECT_ROOT")
if project_override:
    PROJECT_ROOT = Path(project_override).expanduser()
    if not PROJECT_ROOT.is_absolute():
        PROJECT_ROOT = (Path.cwd() / PROJECT_ROOT).resolve()
    else:
        PROJECT_ROOT = PROJECT_ROOT.resolve()
    if not _is_project_root(PROJECT_ROOT):
        raise FileNotFoundError(f"PROJECT_ROOT không phải gốc dự án hợp lệ: {PROJECT_ROOT}")
else:
    cwd = Path.cwd().resolve()
    candidates = [cwd, *cwd.parents]
    if IN_COLAB:
        candidates.extend([
            Path("/content/drive/MyDrive/GMM_EM_Project_Main/gmm-em-bankchurners"),
            Path("/content/drive/MyDrive/gmm-em-bankchurners"),
            Path("/content/GMM_EM_Project_Main/gmm-em-bankchurners"),
            Path("/content/gmm-em-bankchurners"),
        ])
    PROJECT_ROOT = next((path.resolve() for path in candidates if _is_project_root(path)), None)
    if PROJECT_ROOT is None:
        raise FileNotFoundError(
            "Không tìm thấy gốc dự án (cần config.py, src/step1_preprocessing, "
            "requirements.txt và run_all.py). Đặt PROJECT_ROOT_OVERRIDE."
        )

os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
package_modules = {
    "numpy": "numpy", "pandas": "pandas", "scipy": "scipy",
    "sklearn": "scikit-learn", "matplotlib": "matplotlib",
    "threadpoolctl": "threadpoolctl", "packaging": "packaging",
}
missing = [distribution for module, distribution in package_modules.items()
           if importlib.util.find_spec(module) is None]
if missing:
    if not IN_COLAB:
        raise ImportError(
            f"Thiếu thư viện {missing}. Cài requirements.txt vào kernel .venv rồi chạy lại."
        )
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(PROJECT_ROOT / "requirements.txt")])
for module in package_modules:
    importlib.import_module(module)

import numpy as np
import pandas as pd
import config
from IPython.display import Image, Markdown, display

dataset_value = DATASET_PATH_OVERRIDE or os.getenv("GMM_EM_DATASET_PATH") or Path("data") / "BankChurners.csv"
DATASET_PATH = Path(dataset_value).expanduser()
if not DATASET_PATH.is_absolute():
    DATASET_PATH = (PROJECT_ROOT / DATASET_PATH).resolve()
else:
    DATASET_PATH = DATASET_PATH.resolve()
config.DATA_CSV = DATASET_PATH

print({"runtime": "Google Colab" if IN_COLAB else "Local Python",
       "project_root": str(PROJECT_ROOT), "dataset_path": str(DATASET_PATH),
       "features": list(config.FEATURES), "python": sys.executable})
'''
    if not colab:
        code = code.replace("MOUNT_GOOGLE_DRIVE = IN_COLAB", "MOUNT_GOOGLE_DRIVE = False")
    return code


def _output_setup(run_label):
    return f'''from datetime import datetime
import time
from threadpoolctl import threadpool_limits
from src.shared.numbers import NumberStore

RUN_MODE = "diagnostic"  # Artifact ở staging; không publish output official.
RUN_ID = "{run_label}_" + datetime.now().strftime("%Y%m%d_%H%M%S")
config.OUT_DIR = PROJECT_ROOT / "outputs" / ".staging" / RUN_ID
OUTPUT_PATHS = config.activate_output_mode(RUN_MODE)
OUTPUT_PATHS.root.mkdir(parents=True, exist_ok=False)
RUN_STARTED = time.perf_counter()
store = NumberStore(official=False)
print("Run output:", OUTPUT_PATHS.root)
'''


def _step1_cells(*, colab=False, include_setup=True, run_label="step1_notebook"):
    cells = [
        new_markdown_cell("""# 01 · Data Preprocessing — GMM–EM BankChurners

## 1. Introduction & Objectives

Bước 1 kiểm tra dữ liệu, tạo positional split đã duyệt, mô tả hai feature trên Train và chuẩn bị đầu vào cho Step 2. `Attrition_Flag` và `Credit_Limit` luôn nằm ngoài ma trận feature `X`.
"""),
        new_markdown_cell("""### Execution flow

```text
CSV → load & validate → positional Train/Test split → EDA trên Train
    → so sánh thang đo trên Train → StandardScaler đã duyệt
    → checkpoint Train cho Step 2
```

Notebook gọi pipeline B1 trong source một lần. Các phần sau trình bày kết quả theo từng chủ đề để giữ luồng review rõ ràng mà không sao chép lại thuật toán vào notebook.
"""),
        new_markdown_cell("""### Data contract

| Biến | Shape | Vai trò |
|---|---|---|
| `df` | `(N, 21)` | Bảng gốc theo thứ tự dòng CSV |
| `X_train`, `X_test` | `(N_train/N_test, 2)` | Hai feature theo thứ tự `config.FEATURES` |
| `Z_train`, `Z_test` | tương ứng với `X` | Dữ liệu sau StandardScaler đã fit trên Train |
| `churn`, `credit_limit` | `(N,)` | Biến hậu kiểm, giữ ngoài `X` |

Checkpoint cho Step 2 chỉ chứa Train và metadata cần thiết; không chứa Test, churn hoặc hạn mức.
"""),
    ]
    if include_setup:
        cells.extend([
            new_markdown_cell("## 2. Imports & Configuration\n\nChạy trực tiếp từ source trong project. Colab mount Drive mặc định; đặt `PROJECT_ROOT_OVERRIDE` nếu project nằm ở đường dẫn khác. Thư viện thiếu được cài từ `requirements.txt` trên Colab."),
            new_code_cell(_setup(colab=colab)),
        ])
    cells.extend([
        new_markdown_cell("## 3. Load & Validate Dataset\n\n`load()` kiểm tra schema, missing, duplicate, CLIENTNUM và giá trị hữu hạn. Pipeline giữ nguyên thứ tự dòng, không xóa khách hàng hay outlier."),
        new_code_cell(_output_setup(run_label) + '''\nimport numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display
from src.step1_preprocessing import pipeline as b1

with threadpool_limits(limits=1):
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy BankChurners.csv tại {DATASET_PATH}. "
            "Đặt tệp trong data/ hoặc sửa DATASET_PATH_OVERRIDE."
        )
    STEP1_STARTED = time.perf_counter()
    ctx = b1.run({"n_init": config.N_INIT, "run_mode": RUN_MODE,
                  "output_paths": OUTPUT_PATHS}, store)
    STEP1_RUNTIME = time.perf_counter() - STEP1_STARTED

df, idx_train, idx_test = ctx["df"], ctx["idx_train"], ctx["idx_test"]
X_train, X_test = ctx["X_train"], ctx["X_test"]
Z_train, Z_test = ctx["Z_train"], ctx["Z_test"]
scaler, churn, credit_limit = ctx["scaler"], ctx["churn"], ctx["credit_limit"]
display(pd.read_csv(OUTPUT_PATHS.tables / "data_schema.csv"))
display(pd.read_csv(OUTPUT_PATHS.tables / "data_quality.csv"))
print("Nạp và kiểm tra xong:", df.shape, "| runtime:", round(STEP1_RUNTIME, 2), "s")
'''),
        new_markdown_cell("## 4. Train/Test Split\n\nSplit giữ positional index theo dòng CSV, dùng `TEST_SIZE`, `SEED`, `STRATIFY` trong `config.py` và shuffle=True. Churn rate ở Train chỉ là mô tả; không điều khiển split hay model."),
        new_code_cell('''split_summary = pd.read_csv(OUTPUT_PATHS.tables / "split_summary.csv")
display(split_summary)
print("Train:", X_train.shape, "| Test:", X_test.shape)
'''),
        new_markdown_cell("### Tổng kết nhóm N2\n\nPipeline xác nhận Train/Test không giao nhau, bao phủ toàn bộ positional index và tái lập được với cùng seed. EDA và fit scaler chỉ dùng Train; Test chỉ được transform sau khi chọn scaler."),
        new_markdown_cell("## 5. Exploratory Data Analysis\n\nEDA mô tả Train ở đơn vị gốc. Pearson đo liên hệ tuyến tính; Spearman đo liên hệ thứ hạng/đơn điệu. Skewness dùng hiệu chỉnh Fisher–Pearson (`bias=False`). Tương quan không chứng minh nhân quả. Source B1 hiện không tính KDE peaks; KDE không phải tiêu chí chọn K."),
        new_code_cell('''train_eda = pd.read_csv(OUTPUT_PATHS.tables / "train_eda.csv")
correlation = pd.read_csv(OUTPUT_PATHS.tables / "correlation.csv")
correlation_interpretation = pd.read_csv(OUTPUT_PATHS.tables / "correlation_interpretation.csv")
display(train_eda)
display(correlation)
display(correlation_interpretation)
display(Image(filename=ctx["b1_artifacts"]["figures"]["eda"]))
'''),
        new_markdown_cell("## 6. Preprocessing Experiments\n\nRaw là baseline; StandardScaler dùng trung bình và độ lệch chuẩn tổng thể (`ddof=0`) của Train; MinMaxScaler dùng min/max Train; RobustScaler dùng median/IQR Train. Tất cả phép biến đổi dùng cùng mẫu Train và không fit trên Test."),
        new_code_cell('''scale_stats = pd.read_csv(OUTPUT_PATHS.tables / "preprocessing_scale_stats.csv")
display(scale_stats)
display(Image(filename=ctx["b1_artifacts"]["figures"]["preprocessing"]))
'''),
        new_markdown_cell("### Tổng kết nhóm N4\n\nBảng cho thấy thống kê từng feature sau mỗi phép biến đổi. Hình dùng hệ trục riêng cho từng phương án; StandardScaler chuẩn hóa thang đo nhưng không làm dữ liệu thành Gaussian."),
        new_markdown_cell("## 7. GMM & K-Means Preprocessing Contrast\n\nPhần đối chứng GMM/K-Means từng xuất hiện trong bố cục notebook cũ nhưng không còn được chạy bởi source B1 hiện tại. B1 hiện chỉ so sánh các phép biến đổi; fit và chọn cấu hình GMM thuộc Step 2. Notebook không trình bày số liệu contrast cũ như kết quả của lần chạy này."),
        new_markdown_cell("## 8. Select Final Preprocessing\n\nQuyết định đã duyệt là `SCALER_CHOSEN=standard`. Scaler fit trên Train; Test chỉ transform bằng cùng scaler. Kết quả này giữ nguyên quyết định dự án và không chọn K/covariance."),
        new_code_cell('''display(pd.Series({
    "SCALER_CHOSEN": config.SCALER_CHOSEN,
    "scaler_class": type(scaler).__name__,
    "train_shape": Z_train.shape,
    "test_shape": Z_test.shape,
    "train_mean": scaler.mean_.tolist(),
    "train_scale": scaler.scale_.tolist(),
}, name="Giá trị đã duyệt").to_frame())
'''),
        new_markdown_cell("## 9. Visualization & Artifacts\n\nNotebook ghi CSV, hình PNG và checkpoint vào thư mục diagnostic riêng của lần chạy. Không ghi vào output official."),
        new_code_cell('''artifact_paths = sorted(path for path in OUTPUT_PATHS.root.rglob("*") if path.is_file())
artifact_manifest = pd.DataFrame([
    {"file": path.name, "path": str(path.relative_to(PROJECT_ROOT)), "bytes": path.stat().st_size}
    for path in artifact_paths
])
display(artifact_manifest)
'''),
        new_markdown_cell("## 10. Step 1 Output & Data Contracts\n\nContract giữ `df`, positional indices, X/Z, scaler và các biến hậu kiểm theo thứ tự dòng gốc. Checkpoint dành cho Step 2 chỉ chứa dữ liệu Train và metadata preprocessing."),
        new_code_cell('''contract = pd.DataFrame([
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
display(pd.Series(ctx["b1_artifacts"]["checkpoint"], name="Checkpoint files"))
'''),
        new_markdown_cell("## 11. Testing & Validation\n\nCác kiểm tra shape, thứ tự feature, tính hữu hạn, alignment, split disjoint/coverage/reproducibility và scaler-fit trên Train được thực hiện trong source pipeline trước khi trả kết quả. Bảng dưới hiển thị trạng thái của split hiện tại."),
        new_code_cell('''display(split_summary[["train_test_disjoint", "coverage_complete", "reproducible"]].T.rename(columns={0: "Kết quả"}))
'''),
        new_markdown_cell("## 12. Step 1 Summary\n\nStep 1 đã load/validate dữ liệu, chia Train/Test, mô tả Train, so sánh các thang đo và áp dụng StandardScaler đã duyệt. Bảng dưới tổng hợp kích thước và kết quả thực tế."),
        new_code_cell('''summary = pd.Series({
    "n_total": len(df), "n_train": len(idx_train), "n_test": len(idx_test),
    "test_size": config.TEST_SIZE, "seed": config.SEED,
    "stratify": config.STRATIFY, "scaler": type(scaler).__name__,
    "features": list(config.FEATURES), "runtime_seconds": round(STEP1_RUNTIME, 3),
    "output_dir": str(OUTPUT_PATHS.root),
}, name="Giá trị")
display(summary.to_frame())
'''),
        new_markdown_cell("### Handover cho Step 2\n\nDùng checkpoint Train hiện tại cùng `PROJECT_ROOT`; fit lại StandardScaler trong từng fold CV theo quy trình Step 2. Test, churn và `Credit_Limit` không nằm trong checkpoint.")
    ])
    return cells


def _step2_cells(*, colab=False, include_setup=True, run_label="step2_notebook", combined=False):
    cells = []
    if include_setup:
        cells.extend([new_markdown_cell("## Setup và đường dẫn project\n\nNotebook Step 2 độc lập: cần checkpoint Train được tạo bởi Step 1. Đặt `GMM_EM_CHECKPOINT_DIR` nếu muốn chỉ rõ checkpoint; mặc định lấy checkpoint gần nhất trong `outputs/.staging/` và xác minh metadata."), new_code_cell(_setup(colab=colab))])
    cells.extend([
        new_markdown_cell("# Step 2 · GMM Model Selection\n\n**Mục tiêu:** đánh giá mọi cặp K×covariance đã cấu hình trên Train, kết hợp BIC/AIC, ICL-MAP, certainty diagnostics và 5-fold CV. Test và churn không được đọc để chọn mô hình."),
        new_markdown_cell("## 1. Input Train và cấu hình live\n\nB2 مستقل đọc X_train/Z_train từ checkpoint Step 1. Mỗi CV fold fit lại StandardScaler riêng trên fold-train; validation chỉ được transform."),
        new_code_cell('''import os
import json
import pandas as pd
from src.step1_preprocessing.checkpoint import read_train_checkpoint

if __COMBINED__:
    X_train, Z_train = ctx["X_train"], ctx["Z_train"]
else:
    env_checkpoint = os.getenv("GMM_EM_CHECKPOINT_DIR")
    if env_checkpoint:
        CHECKPOINT_DIR = Path(env_checkpoint).expanduser().resolve()
    else:
        metadata_files = list((PROJECT_ROOT / "outputs" / ".staging").glob("*/diagnostic/checkpoint/metadata.json"))
        if not metadata_files:
            raise FileNotFoundError("Chạy Step 1 trước hoặc đặt GMM_EM_CHECKPOINT_DIR tới thư mục checkpoint.")
        CHECKPOINT_DIR = max(metadata_files, key=lambda p: p.stat().st_mtime).parent
    X_train, Z_train, checkpoint_metadata = read_train_checkpoint(CHECKPOINT_DIR)
    if checkpoint_metadata["features"] != config.FEATURES:
        raise ValueError("Checkpoint feature order không khớp config.FEATURES")
    print("Checkpoint:", CHECKPOINT_DIR)
    print("Metadata:", checkpoint_metadata)

print({"K_RANGE": list(config.K_RANGE), "COV_TYPES": config.COV_TYPES,
       "n_init": config.N_INIT, "init": config.INIT_PARAMS,
       "scaler": config.SCALER_CHOSEN, "seed": config.SEED,
       "CV_FOLDS": config.CV_FOLDS, "K_approved": config.K_CHOSEN,
       "covariance_approved": config.COV_CHOSEN})
assert X_train.shape == Z_train.shape and X_train.shape[1] == len(config.FEATURES)
'''.replace("__COMBINED__", "True" if combined else "False")),
        new_markdown_cell("## 2. Grid K×covariance và tiêu chí\n\nVới D=2, số tham số gồm weights `K−1`, means `KD` và covariance theo loại: full `KD(D+1)/2`, tied `D(D+1)/2`, diag `KD`, spherical `K`. `BIC=−2ℓ+p ln(N)` và `AIC=−2ℓ+2p`; `ℓ=N×model.score(Z)` là log-likelihood tổng. ICL-MAP=`BIC−2Σ log(max γ)`; đây không phải entropy-ICL."),
        new_markdown_cell("## 3. CV và certainty\n\nKFold(5, shuffle=True, seed=42) dùng cùng fold indices cho mọi candidate. Điểm fold là mean validation log-likelihood; báo cáo mean và sample SD (ddof=1), SD không phải SE. Mean uncertainty=`mean(1−max γ)`, P10=`q0.1(max γ)`, border ratio=`mean(max γ<0.8)`, min cluster size tính theo MAP và có tính cụm rỗng. Với K=1, các diagnostic phân khúc là NA (mean uncertainty=0 theo định nghĩa, không coi là bằng chứng phân khúc)."),
        new_code_cell(("" if combined else _output_setup(run_label)) + '''\nfrom src.step2_model_selection import pipeline as b2
B2_CTX = dict(globals().get("ctx", {}))
B2_CTX.update({"X_train": X_train, "Z_train": Z_train, "n_init": config.N_INIT,
               "run_mode": RUN_MODE, "output_paths": OUTPUT_PATHS,
               "include_fitted_visualizations": True})
with threadpool_limits(limits=1):
    ctx = b2.run(B2_CTX, store)
store.save(OUTPUT_PATHS.numbers_json)
'''),
        new_markdown_cell("## 4. Kết quả thực nghiệm từ run hiện tại\n\nCác bảng dưới đây giữ số liệu candidate, CV từng fold, trạng thái hội tụ, warning và lỗi. Candidate lỗi/không hội tụ không được xếp hạng hợp lệ."),
        new_code_cell('''grid_table = pd.read_csv(OUTPUT_PATHS.tables / "grid_bic.csv")
criteria_table = pd.read_csv(OUTPUT_PATHS.tables / "criteria_table.csv")
cv_folds = pd.read_csv(OUTPUT_PATHS.tables / "cv_folds.csv")
display(ctx["b2_selection"]["criteria_winners"])
display(pd.DataFrame([ctx["k_choice"]["proposal"]]))
display(criteria_table)
print("Grid candidates:", len(grid_table), "valid:", int(grid_table["valid"].sum()))
print("CV folds:", len(cv_folds), "valid:", int(cv_folds["valid"].sum()))
'''),
        new_markdown_cell("### Actual fitted GMM views\n\nHai hình sau dùng model cache từ grid B2, cùng dữ liệu Train đã chuẩn hóa. Hình K-grid minh họa covariance `full` qua các K; hình covariance giữ cùng K đã cấu hình và so các dạng covariance. Ellipse là contour 2σ, không phải biên phân lớp hay quy tắc chọn mô hình."),
        new_code_cell('''for figure_key in ("fitted_k_grid", "fitted_covariance"):
    display(Image(filename=ctx["b2_artifacts"]["figures"][figure_key]))
'''),
        new_markdown_cell("## 5. Đối chiếu scope CV lịch sử\n\nNotebook diagnostic cũ chỉ CV covariance `full`: 10 K × 5 fold = 50 fold. Run hiện tại CV cả bốn covariance: 10 K × 4 × 5 = 200 fold. BIC/AIC/ICL vẫn dựa trên cùng 40 candidate của grid; số fold không nhân số model in-sample. Nếu artifacts cũ có trong project, cell sau so sánh 50 fold `full` và các metric tương ứng của run hiện tại. Từ K≥2, certainty metrics cần khớp; với K=1, bản hiện tại chủ động ghi P10/border/min-cluster là NA vì không có phân khúc để chẩn đoán. Đây là đối chiếu artifacts đã lưu, không fit lại mô hình cũ."),
        new_code_cell('''historical_dir = PROJECT_ROOT / "outputs" / "diagnostic" / "notebook_step2" / "898800884f21"
historical_cv_path = historical_dir / "tables" / "cv_folds.csv"
historical_criteria_path = historical_dir / "tables" / "criteria_table.csv"

if not historical_cv_path.is_file() or not historical_criteria_path.is_file():
    print("Không tìm thấy artifacts lịch sử; bỏ qua đối chiếu. Run hiện tại vẫn là 200 fold.")
else:
    old_cv = pd.read_csv(historical_cv_path)
    current_full_cv = cv_folds.loc[cv_folds["covariance_type"].eq("full")].copy()
    join_keys = ["fold", "K", "covariance_type"]
    cv_fields = ["mean_log_likelihood", "n_train", "n_validation", "converged", "n_iter", "valid"]
    cv_joined = old_cv[join_keys + cv_fields].merge(
        current_full_cv[join_keys + cv_fields], on=join_keys, suffixes=("_old", "_current"),
        validate="one_to_one",
    )
    cv_matches = len(old_cv) == len(current_full_cv) == len(cv_joined) == 50
    for field in cv_fields:
        left, right = cv_joined[f"{field}_old"], cv_joined[f"{field}_current"]
        if pd.api.types.is_numeric_dtype(left) and field == "mean_log_likelihood":
            same = np.allclose(left, right, rtol=0.0, atol=1e-12, equal_nan=True)
        else:
            same = left.equals(right)
        cv_matches = cv_matches and bool(same)

    old_criteria = pd.read_csv(historical_criteria_path).sort_values("K").reset_index(drop=True)
    current_full_criteria = (
        criteria_table.loc[criteria_table["covariance_type"].eq("full")]
        .sort_values("K").reset_index(drop=True)
    )
    base_fields = ["bic", "aic", "icl_map", "cv_mean_ll", "cv_std_ll", "mean_uncertainty"]
    base_matches = len(old_criteria) == len(current_full_criteria) == 10
    for field in base_fields:
        base_matches = base_matches and bool(np.allclose(
            old_criteria[field], current_full_criteria[field],
            rtol=0.0, atol=1e-10, equal_nan=True,
        ))

    old_segmented = old_criteria.loc[old_criteria["K"].ge(2)].reset_index(drop=True)
    current_segmented = current_full_criteria.loc[current_full_criteria["K"].ge(2)].reset_index(drop=True)
    certainty_fields = ["p10_max_gamma", "border_ratio", "min_cluster_count"]
    certainty_matches = len(old_segmented) == len(current_segmented) == 9
    for field in certainty_fields:
        certainty_matches = certainty_matches and bool(np.allclose(
            old_segmented[field], current_segmented[field],
            rtol=0.0, atol=1e-10, equal_nan=True,
        ))

    old_k1 = old_criteria.loc[old_criteria["K"].eq(1)].iloc[0]
    current_k1 = current_full_criteria.loc[current_full_criteria["K"].eq(1)].iloc[0]
    k1_convention = all(pd.notna(old_k1[field]) for field in certainty_fields) and all(
        pd.isna(current_k1[field]) for field in certainty_fields
    )
    display(pd.DataFrame([
        {"comparison": "CV full-only: historical vs current full slice",
         "historical_rows": len(old_cv), "current_rows": len(current_full_cv),
         "result": "match" if cv_matches else "different"},
        {"comparison": "BIC/AIC/ICL/CV/uncertainty: full candidates",
         "historical_rows": len(old_criteria), "current_rows": len(current_full_criteria),
         "result": "match" if base_matches else "different"},
        {"comparison": "P10/border/min-size: segmented candidates K>=2",
         "historical_rows": len(old_segmented), "current_rows": len(current_segmented),
         "result": "match" if certainty_matches else "different"},
        {"comparison": "K=1 P10/border/min-size convention",
         "historical_rows": 1, "current_rows": 1,
         "result": "current NA convention" if k1_convention else "review needed"},
    ]))
'''),
        new_markdown_cell("## 6. Diễn giải đề xuất và trạng thái duyệt\n\nCác tiêu chí trả lời các câu hỏi khác nhau: BIC/AIC fit density có phạt độ phức tạp; ICL-MAP và certainty diagnostics hỗ trợ độ rõ gán cụm; CV kiểm tra mean log-likelihood ngoài fold. Không cộng điểm có trọng số, không dùng silhouette hoặc 1-SE. Nếu BIC minimum ở K lớn nhất, đây chỉ là biên trên của grid. Proposal từ run không thay config/decision đã duyệt."),
    ])
    return cells


def _combined_cells(*, colab=False):
    cells = _step1_cells(include_setup=False, run_label="combined")
    cells.extend(_step2_cells(include_setup=False, run_label="combined", combined=True))
    cells[0] = new_markdown_cell("# GMM–EM BankChurners · Step 1 → Step 2\n\nNotebook nối tiếp dùng chung source `src/`, context và checkpoint. Run diagnostic tạo output riêng; không triển khai Step 3–5 và không publish official.")
    cells.extend([
        new_markdown_cell("## Provenance, reports và handoff\n\nTạo HTML Step 1/2, Step-specific NumberStore projections và metadata từ cùng run diagnostic này."),
        new_code_cell('''import hashlib, importlib.metadata, json, platform
import time

grid_table = ctx["grid"]["table"]
cv_folds = ctx["cv_folds"]
source_paths = ["config.py", "src/step1_preprocessing/pipeline.py", "src/step1_preprocessing/load.py",
                "src/step1_preprocessing/split.py", "src/step1_preprocessing/eda.py",
                "src/step1_preprocessing/scale.py", "src/step2_model_selection/pipeline.py",
                "src/step2_model_selection/grid.py", "src/step2_model_selection/criteria.py",
                "src/step2_model_selection/pick_k.py"]
metadata = {
    "run_id": RUN_ID, "run_mode": RUN_MODE,
    "result_status": "diagnostic; proposal requires review; approved config unchanged",
    "dataset": {"path": str(config.DATA_CSV.relative_to(PROJECT_ROOT)),
                "sha256": hashlib.sha256(config.DATA_CSV.read_bytes()).hexdigest(),
                "n_rows": len(ctx["df"]), "n_columns": ctx["df"].shape[1]},
    "config": {"features": config.FEATURES, "test_size": config.TEST_SIZE,
               "shuffle": True, "stratify": config.STRATIFY, "seed": config.SEED,
               "scaler_chosen": config.SCALER_CHOSEN, "k_range": list(config.K_RANGE),
               "covariance_types": config.COV_TYPES, "n_init": config.N_INIT,
               "reg_covar": config.REG_COVAR, "tol": config.TOL, "max_iter": config.MAX_ITER,
               "cv_folds": config.CV_FOLDS, "border_threshold": config.BORDER_THRESHOLD,
               "approved_decision": {"K": config.K_CHOSEN, "covariance": config.COV_CHOSEN,
                                     "status": "kept unchanged"}},
    "split": {"n_train": len(ctx["idx_train"]), "n_test": len(ctx["idx_test"]),
              "train_indices_sha256": hashlib.sha256(np.asarray(ctx["idx_train"], dtype="<i8").tobytes()).hexdigest()},
    "step2_proposal": ctx["k_choice"]["proposal"],
    "grid": {"candidates": len(grid_table), "valid": int(grid_table["valid"].sum()),
             "converged": int(grid_table["converged"].sum()),
             "with_warnings": int(grid_table["warnings"].fillna("").ne("").sum())},
    "cross_validation": {"candidates": int(cv_folds[["K", "covariance_type"]].drop_duplicates().shape[0]),
                         "fold_rows": len(cv_folds), "valid_folds": int(cv_folds["valid"].sum()),
                         "folds_per_candidate": config.CV_FOLDS,
                         "with_warnings": int(cv_folds["warnings"].fillna("").ne("").sum())},
    "runtime_seconds": {"step1": STEP1_RUNTIME,
                        "step2": max(0.0, time.perf_counter() - RUN_STARTED - STEP1_RUNTIME),
                        "total": time.perf_counter() - RUN_STARTED},
    "python": platform.python_version(),
    "packages": {name: importlib.metadata.version(name) for name in
                 ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "threadpoolctl")},
    "source_files": {name: hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest() for name in source_paths},
    "artifacts_root": str(OUTPUT_PATHS.root.relative_to(PROJECT_ROOT)),
}
OUTPUT_PATHS.metadata_json.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
from tools.build_step_reports import build as build_reports
build_reports(OUTPUT_PATHS.root, ctx, metadata)
display({"reports": [str(OUTPUT_PATHS.root / "report_step1.html"),
                     str(OUTPUT_PATHS.root / "report_step2.html")],
         "metadata": str(OUTPUT_PATHS.metadata_json), "runtime": metadata["runtime_seconds"]})
'''),
    ])
    cells.insert(1, new_markdown_cell("## Setup\n\nChạy từ thư mục project. Colab mount Drive mặc định; nếu repo hoặc CSV ở vị trí khác, đặt `PROJECT_ROOT_OVERRIDE` và `DATASET_PATH_OVERRIDE` trong cell setup."))
    cells.insert(2, new_code_cell(_setup(colab=colab)))
    return cells


def _build(path, cells, colab=False):
    notebook = new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
        "colab": {"name": path.name, "provenance": []} if colab else {},
    })
    nbformat.write(notebook, path)


def build():
    """Back up current requested notebooks, then build source-driven versions."""
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    existing = [path for path in REQUESTED[:4] if path.is_file()]
    if existing:
        backup = ROOT / "outputs" / ".staging" / f"notebook_backup_before_b1b2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        backup.mkdir(parents=True, exist_ok=False)
        for path in existing:
            (backup / path.name).write_bytes(path.read_bytes())
        print("Existing notebooks preserved in:", backup)
    _build(REQUESTED[0], _step1_cells(colab=False, run_label="step1_local"))
    _build(REQUESTED[1], _step1_cells(colab=True, run_label="step1_colab"), colab=True)
    _build(REQUESTED[2], _step2_cells(colab=False, run_label="step2_local"))
    _build(REQUESTED[3], _step2_cells(colab=True, run_label="step2_colab"), colab=True)
    _build(REQUESTED[4], _combined_cells())
    _build(REQUESTED[5], _combined_cells(colab=True), colab=True)
    for path in REQUESTED:
        print(f"Built {path} ({len(nbformat.read(path, as_version=4).cells)} cells)")


def build_step1():
    """Regenerate only the two Step 1 notebooks; leave B2 and combined notebooks untouched."""
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    _build(REQUESTED[0], _step1_cells(colab=False, run_label="step1_local"))
    _build(REQUESTED[1], _step1_cells(colab=True, run_label="step1_colab"), colab=True)
    for path in REQUESTED[:2]:
        print(f"Built {path} ({len(nbformat.read(path, as_version=4).cells)} cells)")


def build_step2():
    """Regenerate only the two Step 2 notebooks; leave B1 and combined notebooks untouched."""
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    _build(REQUESTED[2], _step2_cells(colab=False, run_label="step2_local"))
    _build(REQUESTED[3], _step2_cells(colab=True, run_label="step2_colab"), colab=True)
    for path in REQUESTED[2:4]:
        print(f"Built {path} ({len(nbformat.read(path, as_version=4).cells)} cells)")


def build_updated_colab():
    """Build only the source-driven Colab notebook aligned to the current project."""
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    _build(REQUESTED[5], _combined_cells(colab=True), colab=True)
    print(f"Built {REQUESTED[5]} ({len(nbformat.read(REQUESTED[5], as_version=4).cells)} cells)")


if __name__ == "__main__":
    build()

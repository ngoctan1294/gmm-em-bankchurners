"""Cấu hình chung của toàn bộ code. Mọi tham số chỉ khai báo ở đây.

Các giá trị đánh dấu "CHỜ CHỐT" là đề xuất trong PLAN_CODE_VA_SLIDE.md (mục 1),
nhóm cần thống nhất trước khi chạy ra số liệu chính thức.
"""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "data" / "BankChurners.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
NUMBERS_JSON = OUT_DIR / "numbers.json"

OUTPUT_MODES = ("official", "fast", "diagnostic", "partial")
OFFICIAL_GATES = {"split": True, "scaler": True, "model": True}  # Ghi nhận quyết định đã duyệt ở Step 1 và Step 2


@dataclass(frozen=True)
class OutputPaths:
    """Các đích artifact của run: figures, tables, numbers và metadata."""

    root: Path
    figures: Path
    tables: Path
    numbers_json: Path
    metadata_json: Path


_ACTIVE_OUTPUT_PATHS = OutputPaths(OUT_DIR, FIG_DIR, TABLE_DIR, NUMBERS_JSON, OUT_DIR / "run_metadata.json")


def output_paths(mode=None):
    """Trả các đường dẫn output cho mode đã chọn hoặc mode active.

    Parameters
    ----------
    mode : str | None
        Một trong ``official``, ``fast``, ``diagnostic``, ``partial``; None dùng
        mode được kích hoạt trong tiến trình hiện tại.

    Returns
    -------
    OutputPaths
        Đường dẫn root, figures, tables, numbers JSON và metadata.

    Raises
    ------
    ValueError
        Nếu mode không thuộc OUTPUT_MODES.
    """
    if mode is None:
        return _ACTIVE_OUTPUT_PATHS
    selected = mode
    if selected not in OUTPUT_MODES:
        raise ValueError(f"mode phải thuộc {OUTPUT_MODES}; nhận {selected!r}")
    if selected == "official":
        return OutputPaths(OUT_DIR, FIG_DIR, TABLE_DIR, NUMBERS_JSON, OUT_DIR / "run_metadata.json")
    root = OUT_DIR / selected
    return OutputPaths(root, root / "figures", root / "tables", root / "numbers.json", root / "run_metadata.json")


def activate_output_mode(mode, *, staging=False, run_id=None):
    """Chọn mode output active cho các helper ghi artifact trong tiến trình.

    run_all gọi hàm này một lần trước pipeline; các hàm vẽ dùng output_paths().
    """
    global _ACTIVE_OUTPUT_PATHS
    if mode not in OUTPUT_MODES:
        raise ValueError(f"mode phải thuộc {OUTPUT_MODES}; nhận {mode!r}")
    if staging:
        if mode != "official":
            raise ValueError("Chỉ mode official dùng staging")
        if not isinstance(run_id, str) or not run_id or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in run_id):
            raise ValueError("run_id staging phải là chuỗi chữ/số, gạch dưới hoặc gạch ngang")
        root = OUT_DIR / ".staging" / run_id
        _ACTIVE_OUTPUT_PATHS = OutputPaths(
            root, root / "figures", root / "tables", root / "numbers.json", root / "run_metadata.json"
        )
    else:
        _ACTIVE_OUTPUT_PATHS = output_paths(mode)
    return _ACTIVE_OUTPUT_PATHS


def require_official_gates():
    """Chặn chạy/publish official đến khi split, scaler và model được duyệt."""
    pending = [name for name, approved in OFFICIAL_GATES.items() if approved is not True]
    if pending:
        raise RuntimeError(
            "Official run bị chặn; chưa duyệt các gate: " + ", ".join(pending)
        )

# ---- Dữ liệu ----
FEATURES = ["Total_Trans_Ct", "Total_Trans_Amt"]
TARGET_COL = "Attrition_Flag"            # chỉ dùng ở bước hậu kiểm (B5) -> Nhãn
CHURN_VALUE = "Attrited Customer"       # giá trị trong cột
POSTHOC_COLS = ["Credit_Limit"]          # biến hậu kiểm, không đưa vào mô hình -> credit limit
TEST_SIZE = 0.2                         # 20% Tập test
STRATIFY = False                         # Đã chốt Step 1: chia ngẫu nhiên không phân tầng theo churn
SCALER_CHOSEN = "standard"               # Đã chốt Step 1: StandardScaler fit trên Train -> Theo chuẩn Z-score -> Trung bình 0, độ lệch chuẩn 1
SEED = 42                                # chỉ để tái lập, không phải tham số tối ưu

# ---- GMM / EM ----
K_RANGE = range(1, 11)                   # K=1..10 theo Master Prompt
COV_TYPES = ("full", "tied", "diag", "spherical")
K_CHOSEN = 4                             # User đã chốt sau so sánh 40 tổ hợp trên Train
COV_CHOSEN = "full"                       # ICL-MAP thấp nhất, độ bất định thấp trong nhóm full
N_INIT = 20                              # Số lần khởi tạo thống nhất cho mọi mode
INIT_PARAMS = "kmeans"
REG_COVAR = 1e-5                         # CHỜ CHỐT
TOL = 1e-3
MAX_ITER = 300                           # CHỜ CHỐT

# ---- Đánh giá ----
CV_FOLDS = 5
BORDER_THRESHOLD = 0.8                   # max γ < 0.8 → khách hàng vùng biên
N_SEEDS_STABILITY = 10
FAST_N_INIT = N_INIT                    # alias tương thích; fast mode cũng dùng N_INIT thống nhất

# ---- Quy ước ----
DBIC_SIGN = "prev_minus_curr"            # ΔBIC(k) = BIC(k−1) − BIC(k); dương = cải thiện

# ---- EDA / KDE ----
KDE_GRID_SIZE = 512                       # số điểm lưới đánh giá mật độ KDE
KDE_BW_FACTORS = (0.75, 1.0, 1.25)       # nhân bandwidth Scott để kiểm tra độ nhạy
KDE_PROMINENCE_FRACTIONS = (0.025, 0.05, 0.10)  # prominence / mật độ đỉnh lớn nhất
KDE_GRID_BANDWIDTHS = 3.0                 # mở lưới thêm ±3 bandwidth quanh miền dữ liệu

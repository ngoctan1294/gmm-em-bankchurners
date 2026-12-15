"""Cấu hình chung của toàn bộ code. Mọi tham số chỉ khai báo ở đây.

Các giá trị đánh dấu "CHỜ CHỐT" là đề xuất trong PLAN_CODE_VA_SLIDE.md (mục 1),
nhóm cần thống nhất trước khi chạy ra số liệu chính thức.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "data" / "BankChurners.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
NUMBERS_JSON = OUT_DIR / "numbers.json"
STEP_DIR = OUT_DIR / "steps"          # numbers + ctx của từng bước khi chạy --step N

# ---- Dữ liệu ----
FEATURES = ["Total_Trans_Ct", "Total_Trans_Amt"]
TARGET_COL = "Attrition_Flag"            # chỉ dùng ở bước hậu kiểm (B5)
CHURN_VALUE = "Attrited Customer"
POSTHOC_COLS = ["Credit_Limit"]          # biến hậu kiểm, không đưa vào mô hình
TEST_SIZE = 0.2
STRATIFY = False                         # CHỜ CHỐT (Hiếu dùng stratify theo churn)
SEED = 42                                # chỉ để tái lập, không phải tham số tối ưu

# ---- GMM / EM ----
K_RANGE = range(1, 9)
COV_TYPES = ("full", "tied", "diag", "spherical")
K_CHOSEN = 4                             # lý do: LY_DO_CHON_K4.md
COV_CHOSEN = "full"
N_INIT = 50                              # CHỜ CHỐT; n_init=10 đã kẹt nghiệm ở 3 chỗ
INIT_PARAMS = "kmeans"
REG_COVAR = 1e-5                         # CHỜ CHỐT
TOL = 1e-3
MAX_ITER = 300                           # CHỜ CHỐT

# ---- Đánh giá ----
CV_FOLDS = 5
BORDER_THRESHOLD = 0.8                   # max γ < 0.8 → khách hàng vùng biên
N_SEEDS_STABILITY = 10
FAST_N_INIT = 10                         # chỉ dùng với cờ --fast để thử nhanh, không cho số chính thức

# ---- Quy ước ----
DBIC_SIGN = "prev_minus_curr"            # ΔBIC(k) = BIC(k−1) − BIC(k); dương = cải thiện

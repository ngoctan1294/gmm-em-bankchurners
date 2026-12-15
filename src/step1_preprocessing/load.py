"""Đọc CSV, kiểm tra trùng, tách đặc trưng, nhãn churn và biến hậu kiểm."""
import pandas as pd

import config

# Cột không dùng trong mọi phân tích: định danh và hai cột dự đoán của Naive Bayes (rò rỉ nhãn)
DROP_COLS = ["CLIENTNUM"]
LEAKY_PREFIX = "Naive_Bayes_Classifier"


def load():
    """Đọc config.DATA_CSV, đếm dòng trùng, tách X (config.FEATURES), nhãn churn và biến hậu kiểm.

    Không xóa dòng trùng: chỉ đếm và báo (bộ dữ liệu kỳ vọng có 0 dòng trùng).
    Trả về dict: df, X (N×2, đơn vị gốc), churn (0/1), credit_limit, n_duplicates.
    """
    raw = pd.read_csv(config.DATA_CSV)
    n_duplicates = int(raw.duplicated().sum())
    df = raw.drop(columns=DROP_COLS + [c for c in raw.columns if c.startswith(LEAKY_PREFIX)])
    return {
        "df": df,
        "X": df[config.FEATURES].to_numpy(dtype=float),
        "churn": (df[config.TARGET_COL] == config.CHURN_VALUE).to_numpy(dtype=int),
        "credit_limit": df["Credit_Limit"].to_numpy(dtype=float),
        "n_duplicates": n_duplicates,
    }

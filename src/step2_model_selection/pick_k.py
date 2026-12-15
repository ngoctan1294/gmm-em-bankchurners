"""Mỗi tiêu chí chọn k nào. Không trả về "k tốt nhất": k chốt nằm ở config.K_CHOSEN."""
import warnings

import config

ELBOW_PCT = 5.0     # ngưỡng "giảm mạnh" của điểm gãy cuối: heuristic tự chọn (ESL tr. 519)


def pick_k(table):
    """Mỗi tiêu chí chọn k nào; cảnh báo nếu ICL khác config.K_CHOSEN.

    Args:
        table (DataFrame): kết quả criteria_table.

    Returns:
        dict: {"bic", "aic", "icl", "cv", "uncertainty", "elbow"} → k (int).
        elbow = k lớn nhất có ΔBIC so với k−1 ≥ ELBOW_PCT %.
    """
    t = table.set_index("k")
    picks = {
        "bic": int(t["bic"].idxmin()),
        "aic": int(t["aic"].idxmin()),
        "icl": int(t["icl"].idxmin()),
        "cv": int(t["cv_mean"].idxmax()),
        "uncertainty": int(t.loc[t.index >= 2, "uncertainty"].idxmin()),
        "elbow": int(t.index[t["dbic_prev_pct"] >= ELBOW_PCT].max()),
    }
    if picks["icl"] != config.K_CHOSEN:
        warnings.warn(f"ICL chọn k={picks['icl']} nhưng config.K_CHOSEN={config.K_CHOSEN}: kiểm lại lý do chọn k")
    return picks

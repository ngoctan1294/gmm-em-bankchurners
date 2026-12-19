"""Kiểm tra contract đọc dữ liệu và positional split của Step 1/1A."""

import numpy as np
import pandas as pd
import pytest

import config
from src.step1_preprocessing import load as load_module
from src.step1_preprocessing import split as split_module


def _sample_frame():
    """Tạo CSV nhỏ có schema tối thiểu và churn cân bằng để kiểm tra B1."""
    return pd.DataFrame(
        {
            "CLIENTNUM": [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010],
            "Attrition_Flag": [
                "Existing Customer", "Attrited Customer", "Existing Customer",
                "Attrited Customer", "Existing Customer", "Attrited Customer",
                "Existing Customer", "Attrited Customer", "Existing Customer",
                "Attrited Customer",
            ],
            "Total_Trans_Ct": np.arange(10, dtype=float) + 20,
            "Total_Trans_Amt": np.arange(10, dtype=float) * 100 + 1000,
            "Credit_Limit": np.arange(10, dtype=float) * 500 + 2000,
        }
    )


def test_load_preserves_row_alignment_and_returns_only_selected_variables(tmp_path, monkeypatch):
    """Dataframe giữ dòng gốc; X theo FEATURES và biến hậu kiểm tách riêng."""
    frame = _sample_frame()
    frame.index = pd.Index(np.arange(50, 60), name="source_row")
    csv_path = tmp_path / "sample.csv"
    frame.to_csv(csv_path, index=False)
    monkeypatch.setattr(config, "DATA_CSV", csv_path)

    # STEP 1: Đọc fixture và xác nhận số dòng cùng thứ tự không đổi.
    df, X, churn, credit_limit = load_module.load()
    pd.testing.assert_frame_equal(df, frame.reset_index(drop=True))

    # STEP 2: X phải có đúng hai cột cấu hình; nhãn/hạn mức giữ cùng positional order.
    np.testing.assert_array_equal(X[:, 0], frame[config.FEATURES[0]].to_numpy())
    np.testing.assert_array_equal(X[:, 1], frame[config.FEATURES[1]].to_numpy())
    np.testing.assert_array_equal(churn, frame[config.TARGET_COL].eq(config.CHURN_VALUE).to_numpy())
    np.testing.assert_array_equal(credit_limit, frame[config.POSTHOC_COLS[0]].to_numpy())
    assert X.shape == (len(frame), 2)
    assert churn.shape == credit_limit.shape == (len(frame),)
    assert churn.dtype == bool


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("missing_column", "thiếu cột"),
        ("missing_value", "giá trị thiếu"),
        ("duplicate_row", "dòng trùng hoàn toàn"),
        ("duplicate_id", "CLIENTNUM bị trùng"),
        ("bad_numeric", "dữ liệu số hợp lệ"),
        ("infinite", "không hữu hạn"),
    ],
)
def test_load_rejects_invalid_schema_or_records(tmp_path, monkeypatch, mutation, message):
    """Loader báo lỗi thay vì âm thầm bỏ dòng hoặc sửa dữ liệu nguồn."""
    frame = _sample_frame()
    if mutation == "missing_column":
        frame = frame.drop(columns=[config.FEATURES[0]])
    elif mutation == "missing_value":
        frame.loc[0, config.FEATURES[0]] = np.nan
    elif mutation == "duplicate_row":
        frame.loc[len(frame)] = frame.iloc[0]
    elif mutation == "duplicate_id":
        frame.loc[1, "CLIENTNUM"] = frame.loc[0, "CLIENTNUM"]
    elif mutation == "bad_numeric":
        frame[config.FEATURES[0]] = frame[config.FEATURES[0]].astype(object)
        frame.loc[0, config.FEATURES[0]] = "không-phải-số"
    elif mutation == "infinite":
        frame.loc[0, config.FEATURES[0]] = np.inf

    csv_path = tmp_path / "invalid.csv"
    frame.to_csv(csv_path, index=False)
    monkeypatch.setattr(config, "DATA_CSV", csv_path)

    # STEP 1: Mỗi fixture sai phải bị dừng với thông báo xác định.
    with pytest.raises(ValueError, match=message):
        load_module.load()


def test_unstratified_split_is_reproducible_disjoint_and_covers_every_position():
    """Chế độ đã duyệt tạo partition tái lập, 80/20 và không giao nhau."""
    X = np.column_stack((np.arange(100), np.arange(100) * 3.0))
    y = np.tile([False, True], 50)

    # STEP 1: Chạy hai lần cùng seed để xác nhận kết quả split ổn định.
    train_a, test_a = split_module.split(X, y, stratify=False)
    train_b, test_b = split_module.split(X, y, stratify=False)
    np.testing.assert_array_equal(train_a, train_b)
    np.testing.assert_array_equal(test_a, test_b)

    # STEP 2: Kích thước 80/20 và partition đủ/chỉ số không lặp là contract B1.
    assert train_a.shape == (80,)
    assert test_a.shape == (20,)
    assert np.intersect1d(train_a, test_a).size == 0
    np.testing.assert_array_equal(np.sort(np.concatenate((train_a, test_a))), np.arange(100))


@pytest.mark.parametrize(
    ("X", "y", "stratify", "error", "message"),
    [
        (np.empty((0, 2)), np.empty(0), False, ValueError, "X phải có shape"),
        (np.ones((4, 2)), np.ones((3,)), False, ValueError, "y phải có shape"),
        (np.array([[1.0, np.inf], [2, 3]]), np.array([0, 1]), False, ValueError, "X phải chỉ chứa"),
        (np.ones((4, 2)), np.array([0, None, 1, 0], dtype=object), False, ValueError, "y không được chứa"),
        (np.ones((4, 2)), np.array([0, 1, 0, 1]), "yes", TypeError, "stratify phải là bool"),
    ],
)
def test_split_rejects_invalid_inputs(X, y, stratify, error, message):
    """Shape, giá trị thiếu và stratify không hợp lệ được báo ngay ở biên hàm."""
    with pytest.raises(error, match=message):
        split_module.split(X, y, stratify=stratify)

"""Kho số liệu cho slide với giá trị máy đọc và chuỗi hiển thị theo quy ước Việt."""
import json
import math
from pathlib import Path

import numpy as np


def _python_number(value):
    """Chuyển scalar số NumPy/Python thành int hoặc float thuần Python."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("Giá trị number store không nhận bool")
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value
    raise TypeError("Giá trị number store phải là int, float hoặc None")


def fmt_vn(x, dec=1):
    """Định dạng số hữu hạn theo kiểu Việt: 19956.93 → ``'19.956,9'``.

    Parameters
    ----------
    x : int | float | numpy scalar
        Số hữu hạn cần hiển thị.
    dec : int, mặc định 1
        Số chữ số sau dấu phẩy, là số nguyên không âm.

    Returns
    -------
    str
        Số đã định dạng; dấu âm là ``−``, dấu chấm phân tách hàng nghìn,
        dấu phẩy phân tách phần thập phân.

    Raises
    ------
    TypeError, ValueError
        Nếu x không phải số hữu hạn hoặc dec không phải số nguyên không âm.
    """
    value = _python_number(x)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("fmt_vn chỉ nhận số hữu hạn")
    if isinstance(dec, (bool, np.bool_)) or not isinstance(dec, (int, np.integer)) or dec < 0:
        raise ValueError("dec phải là số nguyên không âm")
    dec = int(dec)

    # STEP 1: Dùng format số chuẩn rồi đổi dấu phân cách; không đổi value lưu trữ.
    rendered = f"{abs(value):,.{dec}f}".replace(",", " ").replace(".", ",").replace(" ", ".")
    return ("−" if value < 0 else "") + rendered


class NumberStore:
    """Tập hợp số slide, giữ giá trị numeric riêng khỏi chuỗi hiển thị."""

    def __init__(self, official=True):
        """Khởi tạo kho số.

        Parameters
        ----------
        official : bool
            Cờ nhận diện bộ số official; việc định tuyến file do caller quyết định.
        """
        if not isinstance(official, bool):
            raise TypeError("official phải là bool")
        self.official = official
        self._items = {}

    def put(self, key, value, dec=1, slides=(), *, reason=None):
        """Ghi một số hoặc null có lý do vào kho.

        Parameters
        ----------
        key : str
            Khóa ổn định, ví dụ ``'bic.full.k4'``.
        value : int | float | numpy scalar | None
            Giá trị hữu hạn hoặc None khi metric không xác định.
        dec : int, mặc định 1
            Số chữ số hiển thị sau dấu phẩy.
        slides : iterable
            Các slide sử dụng số này.
        reason : str | None, keyword-only
            Lý do bắt buộc khi value là None; không dùng cho số có giá trị.

        Raises
        ------
        TypeError, ValueError
            Nếu key/value/format/slide sai kiểu, value không hữu hạn, null thiếu
            lý do hoặc key đã tồn tại với giá trị khác.
        """
        if not isinstance(key, str) or not key.strip():
            raise ValueError("key phải là chuỗi không rỗng")
        if isinstance(dec, (bool, np.bool_)) or not isinstance(dec, (int, np.integer)) or dec < 0:
            raise ValueError("dec phải là số nguyên không âm")
        if isinstance(slides, (str, bytes)):
            raise TypeError("slides phải là iterable tên slide, không phải chuỗi đơn")
        try:
            slide_list = list(slides)
        except TypeError as exc:
            raise TypeError("slides phải là iterable tên slide") from exc
        if any(not isinstance(slide, (str, int)) or isinstance(slide, bool) for slide in slide_list):
            raise TypeError("Mỗi slide phải là str hoặc int")

        if value is None:
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("value=None phải có reason không rỗng")
            display = "NA"
            stored_value = None
        else:
            if reason is not None:
                raise ValueError("reason chỉ được cung cấp khi value=None")
            stored_value = _python_number(value)
            if isinstance(stored_value, float) and not math.isfinite(stored_value):
                raise ValueError("value phải hữu hạn; dùng None kèm reason nếu metric không xác định")
            display = fmt_vn(stored_value, int(dec))

        # STEP 1: Chặn hai bước ghi các giá trị khác nhau cho cùng một khóa slide.
        if key in self._items and self._items[key]["value"] != stored_value:
            raise ValueError(
                f"Khóa '{key}' đã có giá trị {self._items[key]['value']}, "
                f"không ghi đè bằng {stored_value}"
            )
        item = {"value": stored_value, "display": display, "slides": slide_list}
        if stored_value is None:
            item["reason"] = reason.strip()
        self._items[key] = item

    def get(self, key):
        """Trả value gốc của key; key không tồn tại sẽ phát sinh KeyError."""
        return self._items[key]["value"]

    def save(self, path):
        """Ghi JSON nghiêm ngặt theo schema ``official`` + ``numbers``.

        Parameters
        ----------
        path : str | pathlib.Path
            Đường dẫn đích do caller chọn.

        Raises
        ------
        TypeError, ValueError
            Nếu payload không thể mã hóa thành JSON chuẩn (NaN/Infinity bị cấm).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"official": self.official, "numbers": self._items}

        # STEP 1: allow_nan=False ngăn NaN/Infinity lọt vào JSON không chuẩn.
        serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
        path.write_text(serialized, encoding="utf-8")

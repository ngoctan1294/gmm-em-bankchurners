"""Kho số liệu dùng chung cho slide: mỗi số có khóa, giá trị, chuỗi hiển thị kiểu Việt và danh sách slide dùng nó."""
import json

import numpy as np


def fmt_vn(x, dec=1):
    """Định dạng số kiểu Việt: 19956.93 → '19.956,9' (chấm hàng nghìn, phẩy thập phân, dấu trừ '−').

    Args:
        x (float | int): số cần định dạng.
        dec (int): số chữ số thập phân.

    Returns:
        str: chuỗi hiển thị.
    """
    s = f"{abs(x):,.{dec}f}".replace(",", " ").replace(".", ",").replace(" ", ".")
    return ("−" if x < 0 else "") + s


class NumberStore:
    """Kho số cho slide: key → {value, display (kiểu Việt), slides}; lưu ra outputs/numbers.json."""

    def __init__(self, official=True):
        """Tạo kho số rỗng.

        Args:
            official (bool): True nếu số chạy với cấu hình chính thức (không --fast).
        """
        self.official = official
        self._items = {}

    def put(self, key, value, dec=1, slides=()):
        """Ghi một số cho slide. Báo lỗi nếu khóa đã có với giá trị khác (tránh hai bước ghi đè nhau).

        Args:
            key (str): khóa dạng 'bic.full.k4'.
            value (int | float | str | numpy scalar): giá trị; numpy scalar được đổi sang kiểu Python.
            dec (int): số chữ số thập phân khi hiển thị (số nguyên luôn hiển thị 0).
            slides (iterable): các slide dùng số này, ví dụ [24, "B4"].

        Returns:
            None.
        """
        if isinstance(value, (np.integer, np.floating)):
            value = value.item()
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            display = str(value)
        elif isinstance(value, int):
            display = fmt_vn(value, 0)
        else:
            display = fmt_vn(value, dec)
        if key in self._items and self._items[key]["value"] != value:
            raise ValueError(f"Khóa '{key}' đã có giá trị {self._items[key]['value']}, không ghi đè bằng {value}")
        self._items[key] = {"value": value, "display": display, "slides": list(slides)}

    def get(self, key):
        """Lấy giá trị của một khóa.

        Args:
            key (str): khóa đã ghi.

        Returns:
            giá trị gốc (chưa định dạng) của khóa.
        """
        return self._items[key]["value"]

    def items(self):
        """Duyệt mọi số đã ghi.

        Returns:
            dict_items: các cặp (key, {"value", "display", "slides"}).
        """
        return self._items.items()

    @classmethod
    def load(cls, path):
        """Đọc NumberStore từ file JSON đã lưu.

        Args:
            path (Path): đường dẫn file numbers.json.

        Returns:
            NumberStore: kho số đã nạp.
        """
        payload = json.loads(path.read_text(encoding="utf-8"))
        store = cls(official=payload["official"])
        store._items = payload["numbers"]
        return store

    def save(self, path):
        """Ghi kho số ra JSON {"official", "numbers"} (tạo thư mục nếu chưa có).

        Args:
            path (Path): đường dẫn file đích.

        Returns:
            None.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"official": self.official, "numbers": self._items}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

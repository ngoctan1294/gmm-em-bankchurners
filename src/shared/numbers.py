"""Kho số liệu dùng chung cho slide: mỗi số có khóa, giá trị, chuỗi hiển thị kiểu Việt và danh sách slide dùng nó."""
import json

import numpy as np


def fmt_vn(x, dec=1):
    """19956.93 -> '19.956,9' (dấu chấm hàng nghìn, dấu phẩy thập phân, dấu trừ '−')."""
    s = f"{abs(x):,.{dec}f}".replace(",", " ").replace(".", ",").replace(" ", ".")
    return ("−" if x < 0 else "") + s


class NumberStore:
    def __init__(self, official=True):
        self.official = official
        self._items = {}

    def put(self, key, value, dec=1, slides=()):
        """Ghi một số. key dạng 'bic.full.k4'; slides là danh sách slide dùng số này.

        Báo lỗi nếu khóa đã có với giá trị khác (tránh hai bước ghi đè nhau)."""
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
        return self._items[key]["value"]

    def items(self):
        return self._items.items()

    @classmethod
    def load(cls, path):
        payload = json.loads(path.read_text(encoding="utf-8"))
        store = cls(official=payload["official"])
        store._items = payload["numbers"]
        return store

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"official": self.official, "numbers": self._items}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

"""Kho số liệu dùng chung cho slide: mỗi số có khóa, giá trị, chuỗi hiển thị kiểu Việt và danh sách slide dùng nó."""
import json


def fmt_vn(x, dec=1):
    """19956.93 -> '19.956,9' (dấu chấm hàng nghìn, dấu phẩy thập phân, dấu trừ '−')."""
    s = f"{abs(x):,.{dec}f}".replace(",", " ").replace(".", ",").replace(" ", ".")
    return ("−" if x < 0 else "") + s


class NumberStore:
    def __init__(self, official=True):
        self.official = official
        self._items = {}

    def put(self, key, value, dec=1, slides=()):
        """Ghi một số. key dạng 'bic.full.k4'; slides là danh sách slide dùng số này."""
        self._items[key] = {"value": value, "display": fmt_vn(value, dec) if isinstance(value, (int, float)) else str(value),
                            "slides": list(slides)}

    def save(self, path):
        payload = {"official": self.official, "numbers": self._items}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

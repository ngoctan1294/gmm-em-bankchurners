"""So các con số trong file .pptx (chữ + speaker notes) với outputs/numbers.json.

Cách chạy: python tools/check_slide_numbers.py slides.pptx"""
import json


def extract_numbers(pptx_path):
    """Đọc mọi chuỗi số trong slide và speaker notes (python-pptx)."""
    raise NotImplementedError


def compare(found, numbers_json):
    """Báo số không có trong numbers.json hoặc lệch giá trị, kèm số slide."""
    raise NotImplementedError

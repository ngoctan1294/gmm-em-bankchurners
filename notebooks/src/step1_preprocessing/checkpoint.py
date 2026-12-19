"""Lưu và đọc checkpoint Train của B1 để dùng trong kernel độc lập."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.preprocessing import StandardScaler


def save_train_checkpoint(directory, X_train, Z_train, scaler, metadata):
    """Lưu dữ liệu Train và metadata của StandardScaler đã fit.

    Parameters
    ----------
    directory : pathlib.Path | str
        Thư mục đích cho train.npz và metadata.json.
    X_train, Z_train : numpy.ndarray, shape (N, D)
        Dữ liệu gốc và dữ liệu (X - mean) / scale theo cùng thứ tự dòng.
    scaler : sklearn.preprocessing.StandardScaler
        Scaler đã fit trên X_train.
    metadata : dict
        features, seed, test_size, stratify, dataset_sha256 và
        train_indices_sha256 mô tả nguồn và cách chia dữ liệu.

    Returns
    -------
    dict
        Đường dẫn hai file đã lưu, dưới dạng pathlib.Path.
    """
    if not isinstance(scaler, StandardScaler):
        raise TypeError("Checkpoint phiên bản 1 yêu cầu StandardScaler đã fit")
    raw = np.asarray(X_train, dtype=np.float64)
    transformed = np.asarray(Z_train, dtype=np.float64)
    required = ("features", "seed", "test_size", "stratify", "dataset_sha256", "train_indices_sha256")
    if not isinstance(metadata, dict) or any(key not in metadata for key in required):
        raise ValueError("metadata thiếu thông tin nguồn hoặc cấu hình Train")
    if raw.ndim != 2 or raw.shape != transformed.shape or not raw.size:
        raise ValueError("X_train và Z_train phải là ma trận cùng shape không rỗng")
    if raw.shape[1] != len(metadata["features"]) or len(set(metadata["features"])) != raw.shape[1]:
        raise ValueError("Thứ tự feature phải khớp số cột Train")
    if not np.isfinite(raw).all() or not np.isfinite(transformed).all():
        raise ValueError("Checkpoint chỉ nhận dữ liệu hữu hạn")
    if int(scaler.n_samples_seen_) != len(raw) or not np.allclose(scaler.transform(raw), transformed):
        raise ValueError("Scaler hoặc Z_train không khớp Train")

    # STEP 1: Chỉ giữ các trường metadata đã định nghĩa cho checkpoint.
    info = {key: metadata[key] for key in required}
    info.update({
        "schema_version": 1, "scaler": "StandardScaler", "scaler_method": "standard",
        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
        "scaler_var": scaler.var_.tolist(), "n_samples_seen": int(scaler.n_samples_seen_),
        "train_shape": list(raw.shape), "dtype": str(raw.dtype),
    })
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # STEP 2: Chuẩn bị cả hai file trước khi thay thế; checksum phát hiện cặp file lệch.
    with TemporaryDirectory(dir=directory) as tmp:
        temporary = Path(tmp)
        data_file = temporary / "train.npz"
        np.savez_compressed(data_file, X_train=raw, Z_train=transformed)
        info["train_npz_sha256"] = hashlib.sha256(data_file.read_bytes()).hexdigest()
        info_file = temporary / "metadata.json"
        info_file.write_text(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        data_file.replace(directory / "train.npz")
        info_file.replace(directory / "metadata.json")
    return {"train": directory / "train.npz", "metadata": directory / "metadata.json"}


def read_train_checkpoint(directory):
    """Đọc checkpoint Train và xác minh checksum, shape, feature và phép scale.

    Parameters
    ----------
    directory : pathlib.Path | str
        Thư mục chứa train.npz và metadata.json.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, dict]
        X_train, Z_train có shape (N, D) và metadata. Không đọc pickle.
    """
    directory = Path(directory)
    info = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if info.get("schema_version") != 1 or info.get("scaler_method") != "standard":
        raise ValueError("Phiên bản hoặc scaler của checkpoint chưa được hỗ trợ")
    data_file = directory / "train.npz"
    if hashlib.sha256(data_file.read_bytes()).hexdigest() != info["train_npz_sha256"]:
        raise ValueError("Checksum checkpoint không khớp")
    with np.load(data_file, allow_pickle=False) as data:
        if set(data.files) != {"X_train", "Z_train"}:
            raise ValueError("Checkpoint phải chứa đúng X_train và Z_train")
        raw, transformed = data["X_train"].copy(), data["Z_train"].copy()
    if (raw.ndim != 2 or not raw.size or raw.shape != transformed.shape
            or list(raw.shape) != info["train_shape"] or raw.shape[1] != len(info["features"])
            or len(set(info["features"])) != raw.shape[1] or info["n_samples_seen"] != len(raw)):
        raise ValueError("Shape hoặc feature checkpoint không khớp metadata")
    if str(raw.dtype) != info["dtype"] or transformed.dtype != raw.dtype:
        raise ValueError("Dtype checkpoint không khớp metadata")
    if not np.isfinite(raw).all() or not np.isfinite(transformed).all():
        raise ValueError("Checkpoint có giá trị không hữu hạn")
    mean = np.asarray(info["scaler_mean"], dtype=np.float64)
    scale = np.asarray(info["scaler_scale"], dtype=np.float64)
    if (mean.shape != (raw.shape[1],) or scale.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError("Tham số scaler không hợp lệ")
    if not np.allclose((raw - mean) / scale, transformed):
        raise ValueError("Z_train không khớp phép biến đổi theo metadata")
    return raw, transformed, info

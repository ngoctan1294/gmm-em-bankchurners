"""Chạy pipeline; nonofficial tách thư mục, official qua gate và staging trước publish.

Mỗi bước là một "component" trong src/ (như components/ của frontend): thư mục riêng,
__init__.py chỉ export run(ctx, store). ctx là dict truyền qua các bước (giống props/state);
danh sách khóa xem src/shared/context.py.

Cách chạy:
    python run_all.py           # số liệu chính thức (n_init theo config)
    python run_all.py --fast    # output fast riêng; cấu hình GMM vẫn dùng N_INIT
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import uuid
from pathlib import Path

import numpy as np

import config
from src import appendix, step1_preprocessing, step2_model_selection, step3_training, step4_evaluation, step5_posthoc
from src.shared.numbers import NumberStore

PIPELINE = [
    step1_preprocessing,      # B1 · Train/Test, Z-score, EDA
    step2_model_selection,    # B2 · lưới Σ × k, bảng tiêu chí → k
    step3_training,           # B3 · refit k=4, chẩn đoán, minh họa EM
    step4_evaluation,         # B4 · mở Test, baseline K-Means
    step5_posthoc,            # B5 · churn, Wilson, tên cụm
    appendix,                 # phụ lục
]


def _resolve_mode(fast, mode):
    """Chuẩn hóa --fast tương thích cũ và --mode thành một mode duy nhất."""
    if fast and mode is not None:
        raise ValueError("Không dùng đồng thời --fast và --mode")
    selected = "fast" if fast else ("official" if mode is None else mode)
    if selected not in config.OUTPUT_MODES:
        raise ValueError(f"mode phải thuộc {config.OUTPUT_MODES}; nhận {selected!r}")
    return selected


def _jsonable(value):
    """Chuyển metadata sang kiểu JSON chuẩn, không để NaN/Infinity lọt ra."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, range):
        return list(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        if value.size <= 512:
            return _jsonable(value.tolist())
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest(),
        }
    if hasattr(value, "get_params"):
        return _jsonable(value.get_params(deep=False))
    return str(value)


def _config_snapshot():
    """Chụp các cấu hình ảnh hưởng dữ liệu/mô hình mà không ghi path máy local."""
    names = (
        "FEATURES", "TARGET_COL", "CHURN_VALUE", "POSTHOC_COLS", "TEST_SIZE", "STRATIFY",
        "SCALER_CHOSEN", "KDE_GRID_SIZE", "KDE_BW_FACTORS", "KDE_PROMINENCE_FRACTIONS",
        "KDE_GRID_BANDWIDTHS",
        "SEED", "K_RANGE", "COV_TYPES", "K_CHOSEN", "COV_CHOSEN", "N_INIT", "FAST_N_INIT",
        "INIT_PARAMS", "REG_COVAR", "TOL", "MAX_ITER", "CV_FOLDS", "BORDER_THRESHOLD",
        "N_SEEDS_STABILITY", "DBIC_SIGN", "OFFICIAL_GATES",
    )
    return {name: _jsonable(getattr(config, name)) for name in names if hasattr(config, name)}


def _package_version(distribution):
    """Trả version package đã cài; thiếu package được ghi rõ là null."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return {"value": None, "reason": "distribution not installed"}


def _index_fingerprint(indices):
    """Hash vector vị trí theo int64 little-endian, không lưu index từng hàng."""
    if indices is None:
        return {"count": None, "sha256": None, "reason": "ctx chưa có index"}
    array = np.asarray(indices)
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
        return {"count": None, "sha256": None, "reason": "index phải là vector số nguyên"}
    canonical = np.ascontiguousarray(array.astype("<i8", copy=False))
    return {
        "count": int(canonical.size),
        "sha256": hashlib.sha256(canonical.tobytes()).hexdigest(),
    }


def _artifact_manifest(root, metadata_path):
    """Liệt kê hash các artifact đã ghi, không đưa metadata tự tham chiếu vào list."""
    artifacts = []
    if not root.exists():
        return artifacts
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.resolve() != metadata_path.resolve():
            relative = path.relative_to(root).as_posix()
            artifacts.append({
                "path": relative,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "bytes": path.stat().st_size,
            })
    return artifacts


def build_run_metadata(ctx, mode):
    """Tạo metadata provenance ổn định cho một run đã hoàn tất.

    Không chứa timestamp hoặc index/giá trị từng khách hàng; chỉ lưu dataset hash,
    hash index split và cấu hình đủ để định danh lần chạy.
    """
    dataset_path = config.DATA_CSV
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy dataset để lập provenance: {dataset_path}")
    dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    config_snapshot = _config_snapshot()
    split = {
        "train": _index_fingerprint(ctx.get("idx_train")),
        "test": _index_fingerprint(ctx.get("idx_test")),
        "test_size": config.TEST_SIZE,
        "stratify": config.STRATIFY,
        "seed": config.SEED,
    }
    versions = {
        "python": platform.python_version(),
        "numpy": _package_version("numpy"),
        "pandas": _package_version("pandas"),
        "scipy": _package_version("scipy"),
        "scikit_learn": _package_version("scikit-learn"),
        "matplotlib": _package_version("matplotlib"),
    }
    scaler = ctx.get("scaler")
    preprocessing = None if scaler is None else {
        "class": f"{type(scaler).__module__}.{type(scaler).__name__}",
        "parameters": _jsonable(scaler.get_params(deep=False)) if hasattr(scaler, "get_params") else {},
    }
    model = ctx.get("model")
    model_convergence = None
    if model is not None:
        model_convergence = {
            "converged": _jsonable(getattr(model, "converged_", None)),
            "n_iter": _jsonable(getattr(model, "n_iter_", None)),
            "lower_bound": _jsonable(getattr(model, "lower_bound_", None)),
        }
    convergence = ctx.get("diagnostics")
    if convergence is None and model_convergence is None:
        convergence = {"reason": "ctx chưa có diagnostics hoặc model đã fit"}

    identity = {
        "dataset_sha256": dataset_hash,
        "config": config_snapshot,
        "split": split,
        "versions": versions,
        "mode": mode,
        "n_init": _jsonable(ctx.get("n_init")),
        "preprocessing": preprocessing,
    }
    canonical_identity = json.dumps(identity, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False)
    run_id = hashlib.sha256(canonical_identity.encode("utf-8")).hexdigest()
    return {
        "schema_version": 1,
        "status": "complete",
        "run_id": run_id,
        "mode": mode,
        "dataset": {"name": dataset_path.name, "sha256": dataset_hash},
        "config": config_snapshot,
        "split": split,
        "versions": versions,
        "seed": config.SEED,
        "n_init": _jsonable(ctx.get("n_init")),
        "preprocessing": preprocessing,
        "convergence": _jsonable(convergence),
        "model_convergence": model_convergence,
    }


def write_run_metadata(ctx, paths, mode):
    """Ghi manifest atomically; metadata được đặt sau artifacts để làm commit marker."""
    metadata = build_run_metadata(ctx, mode)
    metadata["artifacts"] = _artifact_manifest(paths.root, paths.metadata_json)
    serialized = json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False)
    paths.root.mkdir(parents=True, exist_ok=True)
    temporary = paths.metadata_json.with_name(f"{paths.metadata_json.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(serialized, encoding="utf-8")
        os.replace(temporary, paths.metadata_json)
    finally:
        temporary.unlink(missing_ok=True)
    return metadata


def _atomic_write_bytes(path, content):
    """Thay một artifact nguyên tử trong cùng thư mục đích."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def publish_staged_outputs(staging_paths, official_paths):
    """Publish staged artifacts sau run thành công; rollback file đã thay nếu lỗi.

    Metadata được publish cuối cùng để official manifest chỉ xuất hiện sau cùng.
    Staging được giữ lại như bản lưu của run đã publish.
    """
    staging_root = staging_paths.root.resolve()
    staging_parent = (config.OUT_DIR / ".staging").resolve()
    if not staging_root.is_relative_to(staging_parent):
        raise ValueError("Staging path phải nằm trong outputs/.staging")
    source_files = [path for path in staging_root.rglob("*") if path.is_file()]
    if not any(path == staging_paths.metadata_json for path in source_files):
        raise FileNotFoundError("Không publish official khi run_metadata.json staging chưa có")

    def destination(relative):
        parts = relative.parts
        if parts[0] == "figures" and len(parts) > 1:
            return official_paths.figures.joinpath(*parts[1:])
        if parts[0] == "tables" and len(parts) > 1:
            return official_paths.tables.joinpath(*parts[1:])
        if relative in (Path("checkpoint/train.npz"), Path("checkpoint/metadata.json")):
            return official_paths.root / relative
        if relative == Path("numbers.json"):
            return official_paths.numbers_json
        if relative == Path("run_metadata.json"):
            return official_paths.metadata_json
        raise ValueError(f"Artifact staging không được hỗ trợ: {relative.as_posix()}")

    ordered_sources = sorted(
        source_files,
        key=lambda path: (path.name == "run_metadata.json", path.relative_to(staging_root).as_posix()),
    )
    committed = []
    try:
        for source in ordered_sources:
            target = destination(source.relative_to(staging_root))
            previous = target.read_bytes() if target.exists() else None
            _atomic_write_bytes(target, source.read_bytes())
            committed.append((target, previous))
    except Exception:
        # STEP 1: Khôi phục các file đích đã thay để tránh official bundle nửa cũ/nửa mới.
        for target, previous in reversed(committed):
            if previous is None:
                target.unlink(missing_ok=True)
            else:
                _atomic_write_bytes(target, previous)
        raise


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fast", action="store_true", help="alias tương thích cho --mode fast")
    group.add_argument("--mode", choices=config.OUTPUT_MODES, help="chế độ và thư mục output của run")
    args = parser.parse_args()
    mode = _resolve_mode(args.fast, args.mode)
    if mode == "official":
        try:
            config.require_official_gates()
        except RuntimeError as exc:
            parser.error(str(exc))

    staging_id = uuid.uuid4().hex
    paths = config.activate_output_mode(mode, staging=(mode == "official"), run_id=staging_id)
    store = NumberStore(official=(mode == "official"))
    ctx = {
        "n_init": config.N_INIT,
        "run_mode": mode,
        "output_paths": paths,
    }
    try:
        for step in PIPELINE:
            ctx = step.run(ctx, store)
        store.save(paths.numbers_json)
        write_run_metadata(ctx, paths, mode)
        if mode == "official":
            publish_staged_outputs(paths, config.output_paths("official"))
    except Exception:
        if mode == "official":
            print(f"Official run chưa publish; artifacts được giữ trong staging: {paths.root}")
        raise
    finally:
        config.activate_output_mode("official")


if __name__ == "__main__":
    main()

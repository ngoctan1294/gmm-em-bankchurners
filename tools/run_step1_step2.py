"""Run only B1+B2 into a fresh diagnostic folder, then build reports/provenance."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
import config
from src.shared.numbers import NumberStore
from src.step1_preprocessing import pipeline as b1
from src.step2_model_selection import pipeline as b2
from tools import build_step_reports


def _versions():
    packages = ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "threadpoolctl", "nbformat", "nbclient")
    result = {}
    for package in packages:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def run(run_id=None):
    """Execute the current full grid and 5-fold CV without touching old runs."""
    run_id = run_id or f"step1_step2_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    if any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in run_id):
        raise ValueError("run_id chỉ nhận chữ, số, gạch dưới và gạch ngang")
    config.OUT_DIR = config.ROOT / "outputs" / ".staging" / run_id
    paths = config.activate_output_mode("diagnostic")
    paths.root.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    b1_store = NumberStore(official=False)
    b2_store = NumberStore(official=False)
    ctx = {"n_init": config.N_INIT, "run_mode": "diagnostic", "output_paths": paths}
    with threadpool_limits(limits=1):
        ctx = b1.run(ctx, b1_store)
        b1_elapsed = time.perf_counter() - t0
        t1 = time.perf_counter()
        ctx = b2.run(ctx, b2_store)
        b2_elapsed = time.perf_counter() - t1
    elapsed = time.perf_counter() - t0

    grid_table = ctx["grid"]["table"]
    criteria_table = ctx["criteria"]
    cv_folds = ctx["cv_folds"]
    dataset_hash = hashlib.sha256(Path(config.DATA_CSV).read_bytes()).hexdigest()
    metadata = {
        "run_id": run_id,
        "run_mode": "diagnostic",
        "result_status": "diagnostic; proposal requires review; approved config was not changed",
        "dataset": {"path": str(config.DATA_CSV.relative_to(config.ROOT)), "sha256": dataset_hash,
                    "n_rows": int(len(ctx["df"])), "n_columns": int(ctx["df"].shape[1])},
        "config": {
            "features": list(config.FEATURES), "target_excluded_from_X": config.TARGET_COL,
            "posthoc_excluded_from_X": list(config.POSTHOC_COLS), "test_size": config.TEST_SIZE,
            "shuffle": True, "stratify": config.STRATIFY, "seed": config.SEED,
            "scaler_chosen": config.SCALER_CHOSEN, "scaler_cv": config.SCALER_CHOSEN,
            "k_range": list(config.K_RANGE), "covariance_types": list(config.COV_TYPES),
            "n_init": config.N_INIT, "init_params": config.INIT_PARAMS,
            "reg_covar": config.REG_COVAR, "tol": config.TOL, "max_iter": config.MAX_ITER,
            "cv_folds": config.CV_FOLDS, "cv_shuffle": True,
            "cv_seed": config.SEED, "border_threshold": config.BORDER_THRESHOLD,
            "approved_decision": {"K": config.K_CHOSEN, "covariance": config.COV_CHOSEN,
                                  "status": "kept unchanged"},
        },
        "split": {
            "n_train": int(len(ctx["idx_train"])), "n_test": int(len(ctx["idx_test"])),
            "train_indices_sha256": hashlib.sha256(np.asarray(ctx["idx_train"], dtype="<i8").tobytes()).hexdigest(),
            "test_indices_sha256": hashlib.sha256(np.asarray(ctx["idx_test"], dtype="<i8").tobytes()).hexdigest(),
        },
        "step2_proposal": ctx["k_choice"]["proposal"],
        "grid": {"candidates": int(len(grid_table)), "valid": int(grid_table["valid"].sum()),
                 "converged": int(grid_table["converged"].sum()),
                 "with_warnings": int(grid_table["warnings"].fillna("").ne("").sum()),
                 "invalid_reasons": grid_table.loc[~grid_table["valid"], ["K", "covariance_type", "reason"]].to_dict("records")},
        "cross_validation": {
            "candidates": int(cv_folds[["K", "covariance_type"]].drop_duplicates().shape[0]),
            "fold_rows": int(len(cv_folds)), "valid_folds": int(cv_folds["valid"].sum()),
            "folds_per_candidate": int(config.CV_FOLDS),
            "with_warnings": int(cv_folds["warnings"].fillna("").ne("").sum()),
            "invalid_folds": cv_folds.loc[~cv_folds["valid"],
                ["K", "covariance_type", "fold", "reason", "warnings"]].to_dict("records"),
        },
        "runtime_seconds": {"step1": b1_elapsed, "step2": b2_elapsed, "total": elapsed},
        "python": platform.python_version(), "packages": _versions(),
        "artifacts_root": str(paths.root.relative_to(config.ROOT)),
        "source_files": {name: hashlib.sha256((config.ROOT / name).read_bytes()).hexdigest()
                         for name in (
                             "config.py", "src/step1_preprocessing/pipeline.py",
                             "src/step1_preprocessing/load.py", "src/step1_preprocessing/split.py",
                             "src/step1_preprocessing/eda.py", "src/step1_preprocessing/scale.py",
                             "src/step2_model_selection/pipeline.py", "src/step2_model_selection/grid.py",
                             "src/step2_model_selection/criteria.py", "src/step2_model_selection/pick_k.py",
                         )},
    }
    paths.metadata_json.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    build_step_reports.build(paths.root, ctx, metadata)
    print(json.dumps({
        "run_id": run_id, "root": str(paths.root), "runtime_seconds": metadata["runtime_seconds"],
        "train": [len(ctx["X_train"]), ctx["X_train"].shape[1]],
        "grid": metadata["grid"], "cross_validation": metadata["cross_validation"],
        "proposal": metadata["step2_proposal"],
        "reports": [str(paths.root / "report_step1.html"), str(paths.root / "report_step2.html")],
    }, ensure_ascii=False, indent=2))
    return ctx, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id")
    args = parser.parse_args()
    run(args.run_id)

"""2B · Tính tiêu chí và đánh giá trên các fold của Train."""
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.utils.validation import check_is_fitted

import config
from src.shared import models
from src.step1_preprocessing.scale import standardize


def cv_loglik(X_train_raw, k, cov_type, n_init):
    """Đánh giá mean log-likelihood trên validation của từng fold.

    Parameters
    ----------
    X_train_raw : array-like, shape (N, D)
        Feature Train ở đơn vị gốc, đúng thứ tự config.FEATURES.
    k, cov_type, n_init
        Số thành phần, kiểu covariance và số lần khởi tạo của GMM.

    Returns
    -------
    dict
        folds là bảng từng fold. mean_log_likelihood và std_log_likelihood
        là trung bình và SD mẫu của score các fold, hoặc None nếu có fold lỗi.
        valid chỉ True khi mọi fold hội tụ và có score hữu hạn.
    """
    X = np.asarray(X_train_raw, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < config.CV_FOLDS or X.shape[1] != len(config.FEATURES):
        raise ValueError("X_train_raw phải có shape (N,D) với N >= CV_FOLDS và D khớp FEATURES")
    if not np.isfinite(X).all():
        raise ValueError("X_train_raw phải chứa toàn giá trị hữu hạn")
    # STEP 1: Kiểm tra tham số trước CV để lỗi cấu hình không bị xem như lỗi một fold.
    models.make_gmm(k, cov_type=cov_type, n_init=n_init)
    splitter = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    rows = []
    for fold, (train_idx, validation_idx) in enumerate(splitter.split(X), start=1):
        row = {"fold": fold, "K": k, "covariance_type": cov_type,
               "n_train": len(train_idx), "n_validation": len(validation_idx),
               "mean_log_likelihood": None, "converged": False, "n_iter": None,
               "valid": False, "warnings": "", "reason": ""}
        caught = []
        try:
            # STEP 2: Fit scaler riêng trên fold-train; validation dùng thống kê của fold-train.
            Z_train, scaler = standardize(X[train_idx], method=config.SCALER_CHOSEN)
            X_validation = X[validation_idx]
            Z_validation = X_validation.copy() if scaler is None else scaler.transform(X_validation)
            model = models.make_gmm(k, cov_type=cov_type, n_init=n_init)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(Z_train)
            row["converged"] = bool(model.converged_)
            row["n_iter"] = int(model.n_iter_)
            # STEP 3: score trả mean LL trên mẫu validation trong hệ đo của fold.
            score = float(model.score(Z_validation))
            if not np.isfinite(score):
                raise ValueError("Mean log-likelihood của validation không hữu hạn")
            row["mean_log_likelihood"] = score
            if row["converged"]:
                row["valid"] = True
            else:
                row["reason"] = "Model chưa hội tụ"
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            row["reason"] = f"{type(exc).__name__}: {exc}"
        finally:
            row["warnings"] = " | ".join(f"{item.category.__name__}: {item.message}" for item in caught)
        rows.append(row)

    folds = pd.DataFrame(rows)
    # STEP 4: Chỉ tổng hợp khi đủ fold hợp lệ, mỗi fold có trọng số bằng nhau.
    valid = bool(folds["valid"].all())
    scores = folds["mean_log_likelihood"] if valid else None
    return {"folds": folds, "mean_log_likelihood": float(scores.mean()) if valid else None,
            "std_log_likelihood": float(scores.std(ddof=1)) if valid else None, "valid": valid}


def icl_map(model, Z):
    """Trả ICL-MAP của model đã fit trên Z shape (N,D).

    Dùng BIC − 2 Σ log(max γ), với γ là xác suất posterior. Hàm dùng chung
    của Step 0 kiểm tra model và dữ liệu, đồng thời chặn log(0).
    """
    return models.icl_map(model, Z)


def assignment_certainty(model, Z):
    """Tính độ chắc chắn gán MAP của GMM trên Z shape (N,D).

    Returns
    -------
    dict
        mean_uncertainty, p10_max_gamma, border_ratio, min_cluster_count,
        min_cluster_ratio và cluster_counts shape (K,) theo thứ tự model.
    """
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim != 2 or 0 in Z.shape or not np.isfinite(Z).all():
        raise ValueError("Z phải là ma trận (N,D) không rỗng và hữu hạn")
    check_is_fitted(model, attributes=["weights_"])
    gamma = np.asarray(model.predict_proba(Z), dtype=np.float64)
    if (gamma.ndim != 2 or gamma.shape[0] != len(Z) or gamma.shape[1] < 1
            or not np.isfinite(gamma).all() or (gamma < 0).any()
            or not np.allclose(gamma.sum(axis=1), 1.0)):
        raise ValueError("predict_proba phải trả xác suất hợp lệ shape (N,K)")
    # STEP 1: Mỗi hàng chọn xác suất lớn nhất để đo độ bất định và vùng biên.
    max_gamma = gamma.max(axis=1)
    # STEP 2: argmax chọn component đầu khi hòa, minlength giữ cả cụm rỗng.
    counts = np.bincount(gamma.argmax(axis=1), minlength=gamma.shape[1])
    min_count = int(counts.min())
    return {"mean_uncertainty": float(np.mean(1.0 - max_gamma)),
            "p10_max_gamma": float(np.quantile(max_gamma, 0.1)),
            "border_ratio": float(np.mean(max_gamma < config.BORDER_THRESHOLD)),
            "min_cluster_count": min_count, "min_cluster_ratio": float(min_count / len(Z)),
            "cluster_counts": counts}


def criteria_table(X_train, Z_train, n_init, *, grid):
    """Kết hợp grid 2A với CV 5-fold cho toàn bộ lưới K × covariance.

    Parameters
    ----------
    X_train, Z_train : array-like, shape (N,D)
        Train gốc và Train đã scale theo config, cùng thứ tự hàng.
    n_init : int
        Số khởi tạo dùng cho grid và các fold.
    grid : dict
        Kết quả grid_bic của cùng run, gồm table và models.

    Returns
    -------
    dict
        table có một dòng cho mỗi cặp K/covariance; cv_folds chứa từng fold.
        Delta BIC và phần trăm chỉ so sánh trong cùng covariance. Không tự chọn K.
    """
    X = np.asarray(X_train, dtype=np.float64)
    Z = np.asarray(Z_train, dtype=np.float64)
    if (X.ndim != 2 or X.shape != Z.shape or 0 in X.shape
            or not np.isfinite(X).all() or not np.isfinite(Z).all()):
        raise ValueError("X_train và Z_train phải cùng shape (N,D), không rỗng và hữu hạn")
    # STEP 1: Kiểm tra hệ đo trước khi dùng lại model đã fit của grid.
    expected_Z, _ = standardize(X, method=config.SCALER_CHOSEN)
    if not np.allclose(Z, expected_Z, rtol=1e-9, atol=1e-10):
        raise ValueError("Z_train không khớp preprocessing của X_train")
    if not isinstance(grid, dict) or "table" not in grid or "models" not in grid:
        raise ValueError("grid phải là kết quả grid_bic của cùng run")
    source = grid["table"]
    if source.duplicated(["K", "covariance_type"]).any():
        raise ValueError("grid có cặp K/covariance trùng")
    expected = {(int(k), cov) for cov in config.COV_TYPES for k in config.K_RANGE}
    observed = set(zip(source["K"].astype(int), source["covariance_type"].astype(str)))
    if observed != expected or not (source["N"].eq(len(Z)) & source["D"].eq(Z.shape[1])).all():
        raise ValueError("grid không khớp toàn bộ K × covariance hoặc kích thước Train")
    rows, fold_tables = [], []
    for candidate in source.sort_values(["covariance_type", "K"]).to_dict("records"):
        k = int(candidate["K"])
        cov = str(candidate["covariance_type"])
        certainty = {"mean_uncertainty": None, "p10_max_gamma": None, "border_ratio": None,
                     "min_cluster_count": None, "min_cluster_ratio": None, "cluster_counts": None}
        if candidate["valid"]:
            model = grid["models"].get((cov, k))
            if (model is None or model.n_components != k or model.covariance_type != cov
                    or model.n_init != n_init
                    or not np.isclose(model.score(Z) * len(Z), candidate["log_likelihood"], rtol=1e-9, atol=1e-7)):
                raise ValueError(f"Model cache K={k}/{cov} không khớp grid hoặc Train")
            certainty = assignment_certainty(model, Z)
            if k == 1:
                # K=1 có U=0 theo định nghĩa nhưng không phải nghiệm phân khúc.
                certainty.update({"mean_uncertainty": 0.0, "p10_max_gamma": None,
                                  "border_ratio": None, "min_cluster_count": None,
                                  "min_cluster_ratio": None, "cluster_counts": None})
        # STEP 2: Cùng KFold cho mọi candidate; scaler fit lại trên từng fold-train.
        cv = cv_loglik(X, k, cov, n_init)
        fold_tables.append(cv["folds"])
        reasons = [str(candidate["reason"])] if candidate["reason"] else []
        if not cv["valid"]:
            reasons.append("Có fold CV không hợp lệ")
        rows.append({"K": k, "D": candidate["D"], "N": candidate["N"],
                     "covariance_type": cov, "p_weights": candidate["p_weights"],
                     "p_means": candidate["p_means"], "p_covariances": candidate["p_covariances"],
                     "p_total": candidate["p_total"], "log_likelihood": candidate["log_likelihood"],
                     "mean_log_likelihood": candidate["mean_log_likelihood"],
                     "bic": candidate["bic_manual"], "aic": candidate["aic_manual"],
                     "icl_map": candidate["icl_map"],
                     "cv_mean_ll": cv["mean_log_likelihood"], "cv_std_ll": cv["std_log_likelihood"],
                     "cv_valid": cv["valid"], **{key: value for key, value in certainty.items()
                                                  if key != "cluster_counts"},
                     "cluster_counts": (None if certainty["cluster_counts"] is None
                                        else ";".join(map(str, certainty["cluster_counts"]))),
                     "grid_valid": candidate["valid"], "converged": candidate["converged"],
                     "n_iter": candidate["n_iter"], "lower_bound": candidate["lower_bound"],
                     "grid_warnings": candidate["warnings"],
                     "valid": bool(candidate["valid"] and cv["valid"]), "reason": " | ".join(reasons)})
    table = pd.DataFrame(rows)
    # STEP 3: ΔBIC, %, và gap-to-min được tính riêng trong từng covariance.
    table["delta_bic_prev"] = np.nan
    table["delta_bic_percent"] = np.nan
    table["bic_gap"] = np.nan
    for _, indices in table.groupby("covariance_type").groups.items():
        valid_bic = table.loc[indices].loc[
            table.loc[indices, "converged"] & table.loc[indices, "bic"].notna()
        ].set_index("K")["bic"]
        for idx in indices:
            k = int(table.at[idx, "K"])
            if k in valid_bic:
                table.at[idx, "bic_gap"] = float(valid_bic.loc[k] - valid_bic.min())
            if k in valid_bic and (k - 1) in valid_bic:
                delta = float(valid_bic.loc[k - 1] - valid_bic.loc[k])
                table.at[idx, "delta_bic_prev"] = delta
                previous = float(valid_bic.loc[k - 1])
                if previous != 0 and np.isfinite(previous):
                    table.at[idx, "delta_bic_percent"] = 100.0 * delta / previous
    table["bic_minus_min"] = table["bic_gap"]
    return {"table": table, "cv_folds": pd.concat(fold_tables, ignore_index=True)}

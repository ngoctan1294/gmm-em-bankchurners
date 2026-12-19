"""2A · Đếm tham số và đánh giá lưới GMM trên Train."""
import warnings

import numpy as np
import pandas as pd

import config
from src.shared.models import _positive_integer, icl_map, make_gmm


def grid_bic(Z_train, n_init):
    """Fit mỗi cặp K và covariance một lần, trả bảng và model để tái sử dụng.

    Parameters
    ----------
    Z_train : array-like, shape (N, D)
        Train đã qua preprocessing được duyệt, chỉ chứa feature của mô hình.
    n_init : int
        Số lần khởi tạo cho mỗi candidate trong mode hiện tại.

    Returns
    -------
    dict
        `table` là DataFrame một dòng mỗi cặp K/covariance; `models` là dict
        khóa (covariance_type, K) chứa estimator đã fit hợp lệ. Candidate lỗi
        hoặc chưa hội tụ có trạng thái và lý do trong bảng, không có rank.

    Raises
    ------
    ValueError
        Nếu dữ liệu đầu vào, số khởi tạo hoặc cấu hình lưới không hợp lệ.
    """
    observations = np.asarray(Z_train, dtype=np.float64)
    if observations.ndim != 2 or observations.shape[0] < 2 or observations.shape[1] < 1:
        raise ValueError("Z_train phải có shape (N,D), N >= 2 và D >= 1")
    if not np.isfinite(observations).all():
        raise ValueError("Z_train phải chứa toàn giá trị hữu hạn")
    n_init = _positive_integer(n_init, "n_init")
    k_values = tuple(_positive_integer(k, "k") for k in config.K_RANGE)
    cov_types = tuple(config.COV_TYPES)
    if not k_values or not cov_types or len(set(k_values)) != len(k_values) or len(set(cov_types)) != len(cov_types):
        raise ValueError("Lưới K và covariance phải khác rỗng, không trùng")
    if any(cov not in ("full", "tied", "diag", "spherical") for cov in cov_types):
        raise ValueError("Covariance trong config không hợp lệ")

    n, d = observations.shape
    rows, models = [], {}
    for cov_type in cov_types:
        for k in k_values:
            # STEP 1: Số tham số quyết định penalty trên cùng N, D của Train.
            p_weights = k - 1
            p_means = k * d
            p_total = count_params(k, d, cov_type)
            row = {
                "K": k, "D": d, "N": n, "covariance_type": cov_type,
                "p_weights": p_weights, "p_means": p_means,
                "p_covariances": p_total - p_weights - p_means, "p_total": p_total,
                "penalty": float(p_total * np.log(n)),
                "log_likelihood": None, "mean_log_likelihood": None, "negative_2ll": None,
                "bic_manual": None, "bic_sklearn": None, "bic_difference": None,
                "aic_manual": None, "aic_sklearn": None, "aic_difference": None,
                "icl_map": None, "uncertainty": None, "converged": False,
                "n_iter": None, "lower_bound": None, "valid": False,
                "warnings": "", "reason": "",
            }
            caught = []
            try:
                if k > n:
                    raise ValueError("K không được lớn hơn số mẫu Train")
                model = make_gmm(k, cov_type=cov_type, n_init=n_init)
                # STEP 2: Giữ cảnh báo từng candidate để biết mô hình nào cần xem lại.
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model.fit(observations)
                row["converged"] = bool(model.converged_)
                row["n_iter"] = int(model.n_iter_)
                row["lower_bound"] = float(model.lower_bound_)

                # STEP 3: score là mean LL tại tham số cuối; nhân N để tính BIC/AIC.
                mean_ll = float(model.score(observations))
                ll = mean_ll * n
                bic = -2.0 * ll + row["penalty"]
                aic = -2.0 * ll + 2.0 * p_total
                bic_sk = float(model.bic(observations))
                aic_sk = float(model.aic(observations))
                probabilities = model.predict_proba(observations)
                uncertainty = float(np.mean(1.0 - probabilities.max(axis=1)))
                icl = icl_map(model, observations)
                metrics = (mean_ll, ll, bic, aic, bic_sk, aic_sk, uncertainty, icl, row["lower_bound"])
                if not np.isfinite(metrics).all():
                    raise ValueError("Metric hoặc lower_bound không hữu hạn")
                row.update({
                    "log_likelihood": ll, "mean_log_likelihood": mean_ll, "negative_2ll": -2.0 * ll,
                    "bic_manual": bic, "bic_sklearn": bic_sk, "bic_difference": bic - bic_sk,
                    "aic_manual": aic, "aic_sklearn": aic_sk, "aic_difference": aic - aic_sk,
                    "icl_map": icl, "uncertainty": uncertainty,
                })
                # STEP 4: Sai khác vượt tolerance làm candidate không đủ điều kiện xếp hạng.
                agrees = np.isclose(bic, bic_sk, rtol=1e-9, atol=1e-7) and np.isclose(
                    aic, aic_sk, rtol=1e-9, atol=1e-7
                )
                if not row["converged"]:
                    row["reason"] = "Model chưa hội tụ"
                elif not agrees:
                    row["reason"] = "BIC/AIC thủ công lệch sklearn ngoài tolerance"
                else:
                    row["valid"] = True
                    models[(cov_type, k)] = model
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                row["reason"] = f"{type(exc).__name__}: {exc}"
            finally:
                row["warnings"] = " | ".join(f"{item.category.__name__}: {item.message}" for item in caught)
            rows.append(row)

    table = pd.DataFrame(rows)
    # STEP 5: Rank toàn lưới theo số chưa làm tròn; candidate không hợp lệ giữ NA.
    for metric, rank_name in (("bic_manual", "bic_rank"), ("aic_manual", "aic_rank"), ("icl_map", "icl_rank")):
        table[rank_name] = pd.Series(pd.NA, index=table.index, dtype="Int64")
        valid = table["valid"]
        table.loc[valid, rank_name] = table.loc[valid, metric].rank(method="min").astype("Int64")
    return {"table": table, "models": models}


def count_params(k, d, cov_type):
    """Đếm số tham số tự do của GMM theo kiểu covariance.

    Parameters
    ----------
    k : int
        Số thành phần dương.
    d : int
        Số feature dương.
    cov_type : str
        Một trong full, tied, diag, spherical.

    Returns
    -------
    int
        Tổng số tham số của weights, means và covariance.

    Raises
    ------
    ValueError
        Nếu K, D hoặc loại covariance không hợp lệ.
    """
    k = _positive_integer(k, "k")
    d = _positive_integer(d, "d")
    # STEP 1: Tổng weights bằng 1 nên chỉ có K-1 trọng số độc lập.
    p_weights = k - 1
    p_means = k * d
    # STEP 2: Covariance đối xứng chỉ cần D(D+1)/2 phần tử khi dùng ma trận đầy đủ.
    if cov_type == "full":
        p_covariances = k * d * (d + 1) // 2
    elif cov_type == "tied":
        p_covariances = d * (d + 1) // 2
    elif cov_type == "diag":
        p_covariances = k * d
    elif cov_type == "spherical":
        p_covariances = k
    else:
        raise ValueError("cov_type phải là full, tied, diag hoặc spherical")
    return int(p_weights + p_means + p_covariances)

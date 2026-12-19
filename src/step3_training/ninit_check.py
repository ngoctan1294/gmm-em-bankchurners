"""Đo độ nhạy số restart và hyperparameter trên Train, không thay config chính."""
from itertools import combinations
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from sklearn.exceptions import ConvergenceWarning

import config
from src.shared.models import _positive_integer, make_gmm


STUCK_N_INITS = (1, 5, 10, 20, 40)
STUCK_SEEDS = (42, 43, 44, 45, 46)
INIT_STRATEGIES = ("kmeans", "random")
SENSITIVITY_SEED = 42
SENSITIVITY_N_INIT = 20
SENSITIVITY_REG_VALUES = (1e-6, 1e-5, 1e-4)
SENSITIVITY_TOL_VALUES = (1e-3, 1e-6)
SENSITIVITY_MAX_ITER_VALUES = (100, 300, 500)
LL_MEAN_TOL = 1e-6
PARAMETER_RTOL = 1e-7
PARAMETER_ATOL = 1e-9


def double_check(Z_train, n_init):
    """So Train fit với n_init chính thức và gấp đôi, báo tiêu chí nhất quán.

    Parameters
    ----------
    Z_train : array-like, shape (N,D)
        Toàn bộ Train đã preprocessing, không chứa Test.
    n_init : int
        Phải bằng ``config.N_INIT`` (20 theo quyết định hiện tại); fit đối chứng
        dùng 2*n_init với cùng seed/init/K/covariance/hyperparameters.

    Returns
    -------
    dict
        ``runs`` là hai dòng metrics; ``comparison`` ghi chênh lệch LL/ARI/
        parameters và status ``consistent`` hoặc ``not_supported``.
        Status chỉ áp dụng tiêu chí đã định, không kết luận tối ưu toàn cục.

    Raises
    ------
    TypeError, ValueError
        Nếu Train hoặc n_init sai contract.
    """
    # STEP 1: Xác thực dữ liệu và khóa phép so sánh vào n_init chính thức.
    observations = _validate_train(Z_train)
    actual_n_init = _positive_integer(n_init, "n_init")
    if actual_n_init != config.N_INIT:
        raise ValueError(f"double_check yêu cầu n_init=config.N_INIT={config.N_INIT}")

    # STEP 2: Fit hai model cùng seed và cấu hình; chỉ thay đổi số lần khởi tạo.
    baseline, baseline_metrics = _fit_and_summarize(
        observations, n_init=actual_n_init, seed=config.SEED, init_params=config.INIT_PARAMS
    )
    expanded, expanded_metrics = _fit_and_summarize(
        observations, n_init=2 * actual_n_init, seed=config.SEED, init_params=config.INIT_PARAMS
    )

    # STEP 3: Matching component để so ARI và parameters không phụ thuộc nhãn hoán vị.
    ari = float(adjusted_rand_score(baseline.predict(observations), expanded.predict(observations)))
    parameter_result = _compare_parameters(baseline, expanded)
    mean_ll_delta = float(expanded_metrics["actual_mean_ll"] - baseline_metrics["actual_mean_ll"])
    comparison = _consistency_gate(
        baseline_converged=baseline_metrics["converged"],
        expanded_converged=expanded_metrics["converged"],
        mean_ll_delta=mean_ll_delta,
        ari=ari,
        parameters_close=parameter_result["parameters_close"],
    )
    comparison.update({
        "mean_ll_delta_40_minus_20": mean_ll_delta,
        "total_ll_delta_40_minus_20": float(
            expanded_metrics["actual_total_ll"] - baseline_metrics["actual_total_ll"]
        ),
        "ari_20_vs_40": ari,
        "max_abs_weight_difference": parameter_result["max_abs_weight_difference"],
        "max_abs_mean_difference": parameter_result["max_abs_mean_difference"],
        "max_abs_covariance_difference": parameter_result["max_abs_covariance_difference"],
        "criterion_thresholds": {
            "absolute_mean_ll_delta": LL_MEAN_TOL,
            "ari": 1.0,
            "parameter_rtol": PARAMETER_RTOL,
            "parameter_atol": PARAMETER_ATOL,
        },
    })
    runs = pd.DataFrame([
        {
            "n_init": actual_n_init,
            "seed": int(config.SEED),
            "init_params": config.INIT_PARAMS,
            "k": int(config.K_CHOSEN),
            "covariance_type": config.COV_CHOSEN,
            **baseline_metrics,
        },
        {
            "n_init": 2 * actual_n_init,
            "seed": int(config.SEED),
            "init_params": config.INIT_PARAMS,
            "k": int(config.K_CHOSEN),
            "covariance_type": config.COV_CHOSEN,
            **expanded_metrics,
        },
    ])
    return {"runs": runs, "comparison": comparison}


def stuck_evidence(Z_train):
    """Đo best-of-restarts, local-optimum/stability evidence và one-factor effects.

    Parameters
    ----------
    Z_train : array-like, shape (N,D)
        Toàn bộ Train đã preprocessing; không dùng Test hoặc churn.

    Returns
    -------
    dict[str, object]
        ``runs`` (50 dòng), ``pairwise_ari`` (ARI giữa các seed cùng init/n_init),
        ``hyperparameter_sensitivity`` (các mức từng tham số) và metadata cấu hình.
        Không đưa model estimator lớn vào return.

    Raises
    ------
    TypeError, ValueError
        Nếu input sai hoặc cấu hình thực nghiệm có giá trị trùng/không hợp lệ.
    """
    # STEP 1: Chỉ sử dụng ma trận Train; cấu hình lưới được cố định để tái lập.
    observations = _validate_train(Z_train)
    n_inits = tuple(_positive_integer(value, "n_init") for value in STUCK_N_INITS)
    seeds = tuple(_positive_integer(value, "seed") for value in STUCK_SEEDS)
    strategies = tuple(INIT_STRATEGIES)
    if len(set(n_inits)) != len(n_inits) or len(set(seeds)) != len(seeds):
        raise ValueError("STUCK_N_INITS và STUCK_SEEDS không được trùng")
    if not strategies or any(value not in ("kmeans", "random") for value in strategies):
        raise ValueError("INIT_STRATEGIES chỉ nhận kmeans hoặc random")

    # STEP 2: Fit đầy đủ product 5 n_init × 5 seed × 2 init; giữ model tạm để tính ARI.
    model_cache, run_rows = {}, []
    for strategy in strategies:
        for seed in seeds:
            for count in n_inits:
                model, metrics = _fit_and_summarize(
                    observations, n_init=count, seed=seed, init_params=strategy
                )
                model_cache[(strategy, seed, count)] = model
                run_rows.append({
                    "init_params": strategy,
                    "seed": int(seed),
                    "n_init": int(count),
                    **metrics,
                })

    # STEP 3: Mỗi seed/init so với n_init lớn nhất cùng strategy để xem best-of-restarts.
    reference_n_init = max(n_inits)
    for row in run_rows:
        model = model_cache[(row["init_params"], row["seed"], row["n_init"])]
        reference = model_cache[(row["init_params"], row["seed"], reference_n_init)]
        row["delta_mean_ll_vs_n_init_max"] = float(
            row["actual_mean_ll"] - _actual_mean_ll(reference, observations)
        )
        row["ari_vs_n_init_max_same_seed"] = float(
            adjusted_rand_score(model.predict(observations), reference.predict(observations))
        )

    # STEP 4: Pairwise ARI qua seed cùng cấu hình làm bằng chứng ổn định nhãn.
    pairwise_rows = []
    for strategy in strategies:
        for count in n_inits:
            for seed_a, seed_b in combinations(seeds, 2):
                model_a = model_cache[(strategy, seed_a, count)]
                model_b = model_cache[(strategy, seed_b, count)]
                pairwise_rows.append({
                    "init_params": strategy,
                    "n_init": int(count),
                    "seed_a": int(seed_a),
                    "seed_b": int(seed_b),
                    "ari": float(adjusted_rand_score(
                        model_a.predict(observations), model_b.predict(observations)
                    )),
                    "mean_ll_a": _actual_mean_ll(model_a, observations),
                    "mean_ll_b": _actual_mean_ll(model_b, observations),
                })

    # STEP 5: One-factor grid giữ baseline và tái dùng run kmeans/seed42/n_init20.
    sensitivity_rows = _hyperparameter_sensitivity(observations, model_cache)
    return {
        "runs": pd.DataFrame(run_rows),
        "pairwise_ari": pd.DataFrame(pairwise_rows),
        "hyperparameter_sensitivity": pd.DataFrame(sensitivity_rows),
        "metadata": {
            "k": int(config.K_CHOSEN),
            "covariance_type": config.COV_CHOSEN,
            "seed_list": list(seeds),
            "n_init_values": list(n_inits),
            "init_strategies": list(strategies),
            "hyperparameter_n_init": int(SENSITIVITY_N_INIT),
            "hyperparameter_seed": int(SENSITIVITY_SEED),
            "train_shape": list(observations.shape),
            "criterion_thresholds": {
                "absolute_mean_ll_delta": LL_MEAN_TOL,
                "ari": 1.0,
                "parameter_rtol": PARAMETER_RTOL,
                "parameter_atol": PARAMETER_ATOL,
            },
        },
    }


def _validate_train(Z_train):
    """Kiểm tra Train 2D/hữu hạn đủ mẫu cho GMM chính.

    Parameters
    ----------
    Z_train : array-like, shape (N,D)
        Ma trận Train sau preprocessing.

    Returns
    -------
    numpy.ndarray, shape (N,D)
        Bản float64 dùng thống nhất ở mọi fit.

    Raises
    ------
    TypeError, ValueError
        Nếu shape, số dòng, số feature hoặc finite không hợp lệ.
    """
    # STEP 1: Giữ thứ tự hai feature gốc và loại dữ liệu Test khỏi contract bằng input shape.
    observations = np.asarray(Z_train, dtype=np.float64)
    if observations.ndim != 2 or observations.shape[1] != len(config.FEATURES):
        raise ValueError(f"Z_train phải có shape (N,{len(config.FEATURES)})")
    if observations.shape[0] < config.K_CHOSEN:
        raise ValueError("Số dòng Train phải >= K_CHOSEN")
    if not np.isfinite(observations).all():
        raise ValueError("Z_train phải chứa toàn giá trị hữu hạn")
    return observations


def _fit_and_summarize(observations, *, n_init, seed, init_params, **overrides):
    """Fit một estimator và gom metrics thực mà không làm tròn số.

    Parameters
    ----------
    observations : numpy.ndarray, shape (N,D)
        Full Train.
    n_init, seed : int
        Restart count và seed của estimator.
    init_params : str
        kmeans hoặc random.
    **overrides
        Chỉ tham số hyperparameter đang được đối chứng one-factor.

    Returns
    -------
    tuple[GaussianMixture, dict]
        Estimator cùng metrics runtime/likelihood/convergence/MAP/covariance.
    """
    # STEP 1: Factory giữ K/cov và mọi thiết lập chuẩn; overrides chỉ đổi một yếu tố.
    model = make_gmm(
        config.K_CHOSEN, cov_type=config.COV_CHOSEN,
        n_init=n_init, seed=seed, init_params=init_params, **overrides,
    )

    # STEP 2: Đo runtime quanh fit riêng; cảnh báo convergence được lưu thay vì bị bỏ.
    caught = []
    started = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(observations)
    elapsed = float(perf_counter() - started)

    # STEP 3: Tính actual LL trên N dòng; lower_bound_ giữ cột khác và không thay score.
    mean_ll = _actual_mean_ll(model, observations)
    labels = np.asarray(model.predict(observations), dtype=np.int64)
    map_counts = np.bincount(labels, minlength=model.n_components)
    covariance = _full_covariances(model)
    min_eigenvalue = min(float(np.linalg.eigvalsh(item).min()) for item in covariance)
    warning_text = " | ".join(str(item.message) for item in caught)
    metrics = {
        "converged": bool(model.converged_),
        "n_iter": int(model.n_iter_),
        "lower_bound": float(model.lower_bound_),
        "actual_mean_ll": mean_ll,
        "actual_total_ll": float(mean_ll * observations.shape[0]),
        "minimum_map_cluster_size": int(map_counts.min()),
        "minimum_covariance_eigenvalue": min_eigenvalue,
        "runtime_seconds": elapsed,
        "warnings": warning_text,
    }
    return model, metrics


def _actual_mean_ll(model, observations):
    """Trả actual mean LL score, kiểm tra hữu hạn trên cùng Train."""
    # STEP 1: Dùng score, không lower_bound_, vì score đánh giá tham số estimator cuối.
    value = float(model.score(observations))
    if not np.isfinite(value):
        raise FloatingPointError("Actual mean LL của estimator phải hữu hạn")
    return value


def _consistency_gate(*, baseline_converged, expanded_converged,
                      mean_ll_delta, ari, parameters_close):
    """Áp tiêu chí n_init đủ nghiêm ngặt nhưng không giả định kết quả phải đạt.

    Parameters
    ----------
    baseline_converged, expanded_converged : bool
        Trạng thái fit của n_init và 2*n_init.
    mean_ll_delta : float
        Actual mean LL expanded trừ baseline.
    ari : float
        ARI giữa labels trên cùng Train.
    parameters_close : bool
        Learned parameters khớp sau matching trong tolerance đã định.

    Returns
    -------
    dict
        Bốn tiêu chí riêng, tổng hợp status consistent/not_supported.
    """
    # STEP 1: Mỗi điều kiện được báo độc lập để người đọc thấy nguyên nhân gate fail.
    conditions = {
        "both_converged": bool(baseline_converged and expanded_converged),
        "mean_ll_within_tolerance": bool(abs(mean_ll_delta) <= LL_MEAN_TOL),
        "ari_identical": bool(ari == 1.0),
        "parameters_close": bool(parameters_close),
    }
    # STEP 2: Chỉ mô tả nhất quán theo ngưỡng, không tuyên bố tối ưu toàn cục.
    passed = all(conditions.values())
    return {
        "criteria": conditions,
        "criteria_met": passed,
        "status": "consistent" if passed else "not_supported",
    }


def _compare_parameters(reference, candidate):
    """So mixture parameters sau component matching theo mean Euclidean.

    Parameters
    ----------
    reference, candidate : GaussianMixture đã fit
        Hai model có cùng K, D, covariance type nhưng label component có thể đổi.

    Returns
    -------
    dict
        Max absolute deltas cho weights/means/covariances và cờ allclose.
    """
    # STEP 1: Assignment Hungarian xử lý hoán vị nhãn trước khi so từng tensor.
    ref_means = np.asarray(reference.means_, dtype=np.float64)
    cand_means = np.asarray(candidate.means_, dtype=np.float64)
    if ref_means.shape != cand_means.shape or reference.covariance_type != candidate.covariance_type:
        raise ValueError("Hai estimator phải có cùng K, D và covariance_type")
    costs = np.linalg.norm(ref_means[:, None, :] - cand_means[None, :, :], axis=2)
    ref_indices, cand_indices = linear_sum_assignment(costs)
    if not np.array_equal(ref_indices, np.arange(ref_means.shape[0])):
        raise ValueError("Không ghép đủ component khi so parameters")

    # STEP 2: So weights, means và covariance đã đưa về representation full.
    expected = (
        np.asarray(reference.weights_, dtype=np.float64), ref_means,
        _full_covariances(reference),
    )
    actual = (
        np.asarray(candidate.weights_, dtype=np.float64)[cand_indices], cand_means[cand_indices],
        _full_covariances(candidate)[cand_indices],
    )
    differences = [float(np.max(np.abs(left - right))) for left, right in zip(expected, actual)]
    close = all(np.allclose(right, left, rtol=PARAMETER_RTOL, atol=PARAMETER_ATOL)
                for left, right in zip(expected, actual))
    return {
        "max_abs_weight_difference": differences[0],
        "max_abs_mean_difference": differences[1],
        "max_abs_covariance_difference": differences[2],
        "parameters_close": bool(close),
    }


def _full_covariances(model):
    """Đổi covariance sklearn về shape (K,D,D) cho eigenvalue/matching.

    Parameters
    ----------
    model : GaussianMixture đã fit
        Estimator với covariance type sklearn hợp lệ.

    Returns
    -------
    numpy.ndarray, shape (K,D,D)
        Biểu diễn full chỉ để phân tích; estimator không bị sửa.

    Raises
    ------
    ValueError
        Nếu shape covariance không khớp covariance_type.
    """
    covariance = np.asarray(model.covariances_, dtype=np.float64)
    k, d = model.means_.shape
    # STEP 1: Giữ full; tied dùng cùng ma trận cho mọi component.
    if model.covariance_type == "full" and covariance.shape == (k, d, d):
        return covariance
    if model.covariance_type == "tied" and covariance.shape == (d, d):
        return np.broadcast_to(covariance, (k, d, d))
    # STEP 2: Diag/spherical được matrix hóa chỉ để so sánh thống nhất.
    if model.covariance_type == "diag" and covariance.shape == (k, d):
        full = np.zeros((k, d, d), dtype=np.float64)
        indices = np.arange(d)
        full[:, indices, indices] = covariance
        return full
    if model.covariance_type == "spherical" and covariance.shape == (k,):
        return covariance[:, None, None] * np.eye(d, dtype=np.float64)[None, :, :]
    raise ValueError("covariances_ không đúng shape với covariance_type")


def _hyperparameter_sensitivity(observations, model_cache):
    """Chạy one-factor contrasts, tái dùng baseline cùng seed/n_init/init.

    Parameters
    ----------
    observations : numpy.ndarray, shape (N,D)
        Full Train.
    model_cache : dict
        Model fit trong ma trận seed × n_init × init.

    Returns
    -------
    list[dict]
        Tám dòng (reg/tol/max_iter), mỗi dòng so actual LL, ARI và parameters
        với baseline 20 init, seed 42, kmeans, config hyperparameters.
    """
    baseline_key = ("kmeans", SENSITIVITY_SEED, SENSITIVITY_N_INIT)
    baseline = model_cache.get(baseline_key)
    if baseline is None:
        raise ValueError("Ma trận stuck_evidence thiếu baseline kmeans/seed42/n_init20")
    baseline_ll = _actual_mean_ll(baseline, observations)
    baseline_labels = np.asarray(baseline.predict(observations), dtype=np.int64)
    rows = []

    # STEP 1: Thiết lập mỗi factor values; mọi tham số ngoài factor đang xét giữ baseline.
    factors = (
        ("reg_covar", SENSITIVITY_REG_VALUES, config.REG_COVAR),
        ("tol", SENSITIVITY_TOL_VALUES, config.TOL),
        ("max_iter", SENSITIVITY_MAX_ITER_VALUES, config.MAX_ITER),
    )
    for factor, values, baseline_value in factors:
        for value in values:
            if value == baseline_value:
                model = baseline
                elapsed = 0.0
                warning_text = ""
                reused = True
            else:
                model, metrics = _fit_and_summarize(
                    observations,
                    n_init=SENSITIVITY_N_INIT,
                    seed=SENSITIVITY_SEED,
                    init_params="kmeans",
                    **{factor: value},
                )
                elapsed = metrics["runtime_seconds"]
                warning_text = metrics["warnings"]
                reused = False

            # STEP 2: So actual score và labels trên đúng cùng tập Train.
            mean_ll = _actual_mean_ll(model, observations)
            labels = np.asarray(model.predict(observations), dtype=np.int64)
            parameter_result = _compare_parameters(baseline, model)
            row = {
                "factor": factor,
                "value": value,
                "n_init": int(SENSITIVITY_N_INIT),
                "seed": int(SENSITIVITY_SEED),
                "init_params": "kmeans",
                "actual_mean_ll": mean_ll,
                "actual_total_ll": float(mean_ll * observations.shape[0]),
                "delta_mean_ll_vs_baseline": float(mean_ll - baseline_ll),
                "lower_bound": float(model.lower_bound_),
                "converged": bool(model.converged_),
                "n_iter": int(model.n_iter_),
                "ari_vs_baseline": float(adjusted_rand_score(baseline_labels, labels)),
                **parameter_result,
                "runtime_seconds": float(elapsed),
                "baseline_reused": reused,
                "warnings": warning_text,
            }
            # STEP 3: Lưu cả tham số không thay đổi để run được giải thích/reproduced.
            row.update({
                "reg_covar": float(value if factor == "reg_covar" else config.REG_COVAR),
                "tol": float(value if factor == "tol" else config.TOL),
                "max_iter": int(value if factor == "max_iter" else config.MAX_ITER),
            })
            rows.append(row)
    return rows

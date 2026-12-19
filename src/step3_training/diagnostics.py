"""Chẩn đoán model chính và kiểm tra history EM sklearn trên Train."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from sklearn.utils.validation import check_is_fitted

import config
from src.shared.models import make_gmm


def diagnostics(model, Z_train, *, trace_result=None):
    """Tính diagnostics model và đối chứng tolerance, chỉ với Train.

    Parameters
    ----------
    model : sklearn.mixture.GaussianMixture đã fit
        Model chính B3; covariance giữ representation sklearn theo loại.
    Z_train : array-like, shape (N,D)
        Toàn bộ Train đã scale, cùng row order dùng fit model.
    trace_result : dict | None
        Trace winning restart đã được fit helper xác minh; None nếu gọi riêng.

    Returns
    -------
    dict
        Summary LL/convergence/weights/covariance/MAP counts, cảnh báo,
        đối chứng tol=1e-3/1e-6 và trace nếu được truyền.

    Raises
    ------
    TypeError, ValueError
        Nếu model chưa fit, input sai shape hoặc chứa giá trị không hữu hạn.
    RuntimeError
        Nếu trace không có winning verification hoặc không khớp model cuối.
    """
    # STEP 1: Kiểm tra dữ liệu đúng không gian model và learned estimator đã fit.
    observations = np.asarray(Z_train, dtype=np.float64)
    if observations.ndim != 2 or 0 in observations.shape:
        raise ValueError("Z_train phải là ma trận không rỗng shape (N,D)")
    if not np.isfinite(observations).all():
        raise ValueError("Z_train phải chứa toàn giá trị hữu hạn")
    check_is_fitted(model, attributes=["weights_", "means_", "covariances_"])
    if observations.shape[1] != model.means_.shape[1]:
        raise ValueError("Số feature của Z_train không khớp means_ của model")

    # STEP 2: Tính eigenvalues theo covariance type, bao gồm tied/diag/spherical đúng shape.
    covariances = _full_covariances(model)
    min_eigenvalues = [float(np.linalg.eigvalsh(cov).min()) for cov in covariances]
    weights = np.asarray(model.weights_, dtype=np.float64)
    if not np.isfinite(weights).all() or not np.isfinite(covariances).all():
        raise ValueError("weights/covariances của model phải hữu hạn")

    # STEP 3: LL thực lấy từ score trên N dòng; lower_bound_ được báo riêng, không thay thế.
    sample_scores = np.asarray(model.score_samples(observations), dtype=np.float64)
    mean_ll = float(model.score(observations))
    total_ll = float(sample_scores.sum())
    if not np.isclose(mean_ll, total_ll / observations.shape[0], rtol=1e-10, atol=1e-10):
        raise RuntimeError("model.score và trung bình score_samples không nhất quán")

    # STEP 4: MAP counts tính trên toàn Train, kể cả component có số lượng bằng 0.
    labels = np.asarray(model.predict(observations), dtype=np.int64)
    counts = np.bincount(labels, minlength=model.n_components)
    summary = {
        "n_samples": int(observations.shape[0]),
        "n_features": int(observations.shape[1]),
        "k": int(model.n_components),
        "covariance_type": str(model.covariance_type),
        "n_init": int(model.n_init),
        "init_params": str(model.init_params),
        "seed": int(model.random_state),
        "reg_covar": float(model.reg_covar),
        "tol": float(model.tol),
        "max_iter": int(model.max_iter),
        "converged": bool(model.converged_),
        "n_iter": int(model.n_iter_),
        "lower_bound": float(model.lower_bound_),
        "actual_mean_ll": mean_ll,
        "actual_total_ll": total_ll,
        "minimum_weight": float(weights.min()),
        "weight_sum": float(weights.sum()),
        "minimum_eigenvalue_by_component": min_eigenvalues,
        "map_count_by_component": counts.astype(int).tolist(),
        "minimum_map_cluster_size": int(counts.min()),
    }

    # STEP 5: Ghi warning có thể hành động; không tự chỉnh model nếu phát hiện vấn đề.
    warnings = []
    if not summary["converged"]:
        warnings.append("Model chính chưa hội tụ theo tol đã cấu hình")
    if summary["minimum_weight"] <= 0.0 or not np.isclose(summary["weight_sum"], 1.0, atol=1e-10):
        warnings.append("Mixture weights không dương hoặc tổng không bằng 1")
    if any(value <= 0.0 for value in min_eigenvalues):
        warnings.append("Ít nhất một covariance không xác định dương")
    if summary["minimum_map_cluster_size"] == 0:
        warnings.append("Có component không nhận điểm MAP trên Train")

    # STEP 6: So tol=1e-3 official với tol=1e-6; chỉ thay tol, giữ nguyên các yếu tố khác.
    tol_comparison = _compare_tolerance(model, observations, mean_ll, labels)

    # STEP 7: Chỉ nhận history có winner đã xác minh và LL cuối khớp actual model.
    if trace_result is not None:
        _validate_trace(trace_result, model, observations, mean_ll)

    return {
        "summary": summary,
        "warnings": warnings,
        "tol_comparison": tol_comparison,
        "trace": trace_result,
    }


def _compare_tolerance(model, observations, official_mean_ll, official_labels):
    """Refit Train với tol nhỏ hơn, báo chênh lệch nhưng không tự chọn model.

    Parameters
    ----------
    model : GaussianMixture đã fit với tol=1e-3
        Cấu hình nền cần giữ nguyên ngoài tolerance.
    observations : numpy.ndarray, shape (N,D)
        Toàn bộ Train.
    official_mean_ll : float
        Actual score của model chính.
    official_labels : numpy.ndarray, shape (N,)
        MAP labels model chính trên cùng Train.

    Returns
    -------
    list[dict]
        Hai dòng (tol=1e-3 chính thức, tol=1e-6 đối chứng), gồm LL, convergence,
        ARI và khác biệt tham số sau matching.
    """
    # STEP 1: Báo cấu hình chính làm baseline mà không fit lại lần thứ hai.
    rows = [{
        "tol": float(model.tol),
        "role": "official",
        "n_iter": int(model.n_iter_),
        "converged": bool(model.converged_),
        "mean_ll": float(official_mean_ll),
        "delta_mean_ll_vs_official": 0.0,
        "ari_vs_official": 1.0,
        "parameters_close": True,
        "max_abs_weight_difference": 0.0,
        "max_abs_mean_difference": 0.0,
        "max_abs_covariance_difference": 0.0,
    }]
    if not np.isclose(float(model.tol), 1e-3, rtol=0.0, atol=1e-15):
        raise ValueError("Model chính phải dùng tol=1e-3 cho đối chứng Step 3B")

    # STEP 2: Factory nhận cùng cấu hình và random state; duy nhất tol chuyển thành 1e-6.
    params = model.get_params(deep=False).copy()
    for key in ("n_components", "covariance_type", "n_init", "random_state", "tol"):
        params.pop(key, None)
    stricter_model = make_gmm(
        model.n_components,
        cov_type=model.covariance_type,
        n_init=model.n_init,
        seed=model.random_state,
        tol=1e-6,
        **params,
    )
    stricter_model.fit(observations)

    # STEP 3: Matching means cho phép so parameters bất kể estimator label permutation.
    final_mean_ll = float(stricter_model.score(observations))
    final_labels = np.asarray(stricter_model.predict(observations), dtype=np.int64)
    weight_diff, mean_diff, covariance_diff, parameters_close = _parameter_differences(
        model, stricter_model
    )
    rows.append({
        "tol": 1e-6,
        "role": "sensitivity",
        "n_iter": int(stricter_model.n_iter_),
        "converged": bool(stricter_model.converged_),
        "mean_ll": final_mean_ll,
        "delta_mean_ll_vs_official": final_mean_ll - official_mean_ll,
        "ari_vs_official": float(adjusted_rand_score(official_labels, final_labels)),
        "parameters_close": bool(parameters_close),
        "max_abs_weight_difference": weight_diff,
        "max_abs_mean_difference": mean_diff,
        "max_abs_covariance_difference": covariance_diff,
    })
    return rows


def _parameter_differences(reference, candidate):
    """Tính chênh lệch max sau matching component của hai GaussianMixture.

    Parameters
    ----------
    reference, candidate : GaussianMixture đã fit
        Cùng K,D,covariance type nhưng có thể khác thứ tự component.

    Returns
    -------
    tuple[float, float, float, bool]
        Max absolute delta cho weights/means/covariances và cờ allclose
        (rtol=1e-7, atol=1e-9).
    """
    # STEP 1: Ghép component bằng khoảng cách Euclidean tâm trên cùng Z space.
    ref_means = np.asarray(reference.means_, dtype=np.float64)
    cand_means = np.asarray(candidate.means_, dtype=np.float64)
    if ref_means.shape != cand_means.shape:
        raise ValueError("Hai model tolerance phải có cùng shape means_")
    cost = np.linalg.norm(ref_means[:, None, :] - cand_means[None, :, :], axis=2)
    ref_idx, cand_idx = linear_sum_assignment(cost)
    if not np.array_equal(ref_idx, np.arange(ref_means.shape[0])):
        raise ValueError("Không ghép đủ component cho so sánh tolerance")

    # STEP 2: Dùng cùng permutation để đo max delta trên mọi learned parameters.
    expected = (
        np.asarray(reference.weights_, dtype=np.float64),
        ref_means,
        _full_covariances(reference),
    )
    actual = (
        np.asarray(candidate.weights_, dtype=np.float64)[cand_idx],
        cand_means[cand_idx],
        _full_covariances(candidate)[cand_idx],
    )
    differences = [float(np.max(np.abs(left - right))) for left, right in zip(expected, actual)]
    close = all(np.allclose(right, left, rtol=1e-7, atol=1e-9)
                for left, right in zip(expected, actual))
    return differences[0], differences[1], differences[2], bool(close)


def _validate_trace(trace_result, model, observations, mean_ll):
    """Chặn history chưa xác minh hoặc không khớp model cuối.

    Parameters
    ----------
    trace_result : dict
        Result từ ``fit_final_with_trace``.
    model : GaussianMixture
        Estimator winning restart đã fit.
    observations : numpy.ndarray, shape (N,D)
        Train đã dùng fit.
    mean_ll : float
        Actual mean LL model cuối.

    Returns
    -------
    None
        Nếu history có iteration liên tục và final LL nhất quán.

    Raises
    ------
    RuntimeError
        Nếu winner chưa xác minh hoặc trace/LL cuối không khớp.
    """
    # STEP 1: Kiểm tra cờ xác minh và số snapshot gồm Init cộng từng M-step thực.
    if not isinstance(trace_result, dict):
        raise RuntimeError("Trace phải là dict do fit_final_with_trace tạo")
    snapshots = trace_result.get("snapshots")
    if trace_result.get("winning_restart_verified") is not True or not isinstance(snapshots, list):
        raise RuntimeError("Trace chưa xác minh winning restart")
    if len(snapshots) != int(model.n_iter_) + 1:
        raise RuntimeError("Số snapshot phải bằng n_iter_ + 1 (Init cộng M-step)")
    if snapshots[0].get("phase") != "init" or snapshots[0].get("iteration") != 0:
        raise RuntimeError("Snapshot đầu phải là Init tại iteration 0")

    # STEP 2: LL cuối phải là actual score; lower bound không được dùng làm số thay thế.
    final = snapshots[-1]
    if final.get("phase") != "post_m_step" or final.get("iteration") != int(model.n_iter_):
        raise RuntimeError("Snapshot cuối không khớp iteration cuối của estimator")
    if not np.isclose(float(final["mean_ll"]), mean_ll, rtol=1e-8, atol=1e-10):
        raise RuntimeError("Actual LL cuối trace không khớp model.score(Z_train)")
    # STEP 3: Mọi sample gamma phải hữu hạn, có shape nhất quán và mỗi hàng tổng bằng một.
    for snapshot in snapshots:
        gamma = np.asarray(snapshot["sample_gamma"], dtype=np.float64)
        labels = np.asarray(snapshot["sample_labels"], dtype=np.int64)
        if (gamma.shape != (len(trace_result["selected_sample_ids"]), model.n_components)
                or labels.shape != (gamma.shape[0],) or not np.isfinite(gamma).all()
                or np.any(gamma < 0.0)
                or not np.allclose(gamma.sum(axis=1), 1.0, rtol=1e-10, atol=1e-12)):
            raise RuntimeError("Gamma/label của sample cố định không thỏa shape hoặc row-sum")
    if int(trace_result.get("restart_id", -1)) < 0 or not np.array_equal(
        np.asarray(trace_result["selected_sample_ids"]),
        np.asarray(snapshots[0]["selected_sample_ids"]),
    ):
        raise RuntimeError("Sample id hoặc restart id của trace không hợp lệ")
    if observations.shape[0] < len(trace_result["selected_sample_ids"]):
        raise RuntimeError("Trace có nhiều sample id hơn số dòng Train")


def _full_covariances(model):
    """Trả covariance model shape (K,D,D) đúng theo covariance type.

    Parameters
    ----------
    model : GaussianMixture đã fit
        Covariance sklearn giữ shape gốc.

    Returns
    -------
    numpy.ndarray, shape (K,D,D)
        Biểu diễn full phục vụ eigenvalue và matching.

    Raises
    ------
    ValueError
        Nếu covariance shape sai với loại estimator.
    """
    covariance = np.asarray(model.covariances_, dtype=np.float64)
    k, d = model.means_.shape
    # STEP 1: Giữ full; tied áp dụng cùng matrix cho từng component.
    if model.covariance_type == "full" and covariance.shape == (k, d, d):
        return covariance
    if model.covariance_type == "tied" and covariance.shape == (d, d):
        return np.broadcast_to(covariance, (k, d, d))
    # STEP 2: Matrix hóa diag/spherical để công thức eigenvalue được dùng thống nhất.
    if model.covariance_type == "diag" and covariance.shape == (k, d):
        full = np.zeros((k, d, d), dtype=np.float64)
        diagonal = np.arange(d)
        full[:, diagonal, diagonal] = covariance
        return full
    if model.covariance_type == "spherical" and covariance.shape == (k,):
        return covariance[:, None, None] * np.eye(d, dtype=np.float64)[None, :, :]
    raise ValueError("covariances_ không đúng shape với covariance_type")

"""Fit GMM đã duyệt và trace winning restart theo scikit-learn đã pin."""
import numpy as np
import sklearn
from scipy.optimize import linear_sum_assignment

import config
from src.shared.models import _positive_integer, make_gmm

SUPPORTED_TRACE_SKLEARN = "1.10.0"


def fit_final(Z_train, n_init):
    """Fit GMM theo config đã duyệt, trả model và order tăng theo mean Amt.

    Parameters
    ----------
    Z_train : array-like, shape (N,D)
        Toàn bộ Train đã scale, D theo config.FEATURES; không chứa Test.
    n_init : int
        Số restart của run mode; official là config.N_INIT.

    Returns
    -------
    tuple[GaussianMixture, numpy.ndarray]
        Estimator fit và permutation order shape (K,), không mutate model.

    Raises
    ------
    TypeError, ValueError, FloatingPointError
        Nếu input hoặc learned parameters không hợp lệ.
    """
    # STEP 1: Dùng implementation chung nhưng tắt hook để giữ nguyên API nhóm 3A.
    model, order, _ = _fit_final_impl(Z_train, n_init, capture_trace=False)
    return model, order


def fit_final_with_trace(Z_train, n_init):
    """Fit đúng một lần và trả trace winning restart cùng model cuối.

    Parameters
    ----------
    Z_train : array-like, shape (N,D)
        Toàn bộ Train; likelihood tính trên mọi N dòng.
    n_init : int
        Số restart của run mode, 20 ở official.

    Returns
    -------
    tuple[GaussianMixture, numpy.ndarray, dict]
        Model, order và bản trace Init/post-M-step của restart được sklearn chọn.

    Raises
    ------
    RuntimeError
        Nếu version/private hooks không khớp hoặc trajectory không khớp model cuối.
    TypeError, ValueError, FloatingPointError
        Nếu input hoặc learned parameters không hợp lệ.
    """
    # STEP 1: Giữ return contract riêng; hàm fit_final công khai của nhóm 3A không đổi.
    return _fit_final_impl(Z_train, n_init, capture_trace=True)


def _fit_final_impl(Z_train, n_init, *, capture_trace):
    """Fit nội bộ dùng chung cho model thường và model có trace.

    Parameters
    ----------
    Z_train : array-like, shape (N,D)
        Ma trận Train hữu hạn.
    n_init : int
        Số restart GMM.
    capture_trace : bool
        Chỉ bọc private hooks đã pin nếu True.

    Returns
    -------
    tuple[GaussianMixture, numpy.ndarray, dict | None]
        Model, order, trace tùy chế độ.
    """
    # STEP 1: Chuẩn hóa và validate Train trước khi khởi tạo estimator.
    observations = np.asarray(Z_train, dtype=np.float64)
    if observations.ndim != 2:
        raise ValueError("Z_train phải là ma trận hai chiều shape (N,D)")
    if observations.shape[1] != len(config.FEATURES):
        raise ValueError(f"Z_train phải có D={len(config.FEATURES)}; nhận D={observations.shape[1]}")
    if observations.shape[0] < config.K_CHOSEN:
        raise ValueError("Số mẫu Train phải lớn hơn hoặc bằng K_CHOSEN")
    if not np.isfinite(observations).all():
        raise ValueError("Z_train phải chứa toàn giá trị hữu hạn")
    actual_n_init = _positive_integer(n_init, "n_init")

    # STEP 2: Factory dùng đúng K/cov và hyperparameter hiện hành, không tự tuning.
    model = make_gmm(config.K_CHOSEN, cov_type=config.COV_CHOSEN,
                     n_init=actual_n_init, seed=config.SEED)

    # STEP 3: Capture chạy trên đúng lần fit; fit thường không cài wrapper nào.
    trace = _capture_fit_trace(model, observations) if capture_trace else None
    if not capture_trace:
        model.fit(observations)

    # STEP 4: Kiểm tra cấu trúc, hữu hạn và positive definiteness của covariance.
    _validate_fitted_model(model, observations)

    # STEP 5: Stable sort cho tie-break theo index sklearn; model vẫn giữ component gốc.
    order = np.argsort(np.asarray(model.means_, dtype=np.float64)[:, 1], kind="stable")
    if order.shape != (model.n_components,) or not np.array_equal(np.sort(order), np.arange(model.n_components)):
        raise FloatingPointError("Không tạo được permutation component hợp lệ")

    # STEP 6: Actual score và lower_bound_ được giữ riêng và phải hữu hạn.
    if not np.isfinite(float(model.score(observations))) or not np.isfinite(float(model.lower_bound_)):
        raise FloatingPointError("score hoặc lower_bound_ của GMM không hữu hạn")
    return model, order, trace


def _validate_fitted_model(model, observations):
    """Kiểm tra shape, finite, weights và covariance của estimator đã fit.

    Parameters
    ----------
    model : GaussianMixture
        Estimator vừa fit.
    observations : numpy.ndarray, shape (N,D)
        Dữ liệu dùng fit.

    Returns
    -------
    None
        Nếu tham số học hợp lệ.

    Raises
    ------
    FloatingPointError
        Nếu shape, hữu hạn, tổng weights, đối xứng hoặc SPD sai.
    """
    k, d = model.n_components, observations.shape[1]
    weights = np.asarray(model.weights_, dtype=np.float64)
    means = np.asarray(model.means_, dtype=np.float64)
    covariances = np.asarray(model.covariances_, dtype=np.float64)
    if weights.shape != (k,) or means.shape != (k, d):
        raise FloatingPointError("weights_ hoặc means_ có shape không khớp K,D")
    if not (np.isfinite(weights).all() and np.isfinite(means).all() and np.isfinite(covariances).all()):
        raise FloatingPointError("Tham số GMM sau fit phải hữu hạn")
    if np.any(weights <= 0.0) or not np.isclose(weights.sum(), 1.0, rtol=1e-10, atol=1e-12):
        raise FloatingPointError("weights_ phải dương và có tổng bằng 1")

    # STEP 1: Chuyển covariance về full chỉ để kiểm tra; không sửa learned parameters.
    for component, covariance in enumerate(_full_covariances(model)):
        if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12):
            raise FloatingPointError(f"Covariance component {component} không đối xứng")
        if float(np.linalg.eigvalsh(covariance).min()) <= 0.0:
            raise FloatingPointError(f"Covariance component {component} không xác định dương")


def _full_covariances(model):
    """Trả covariance shape (K,D,D) theo representation sklearn.

    Parameters
    ----------
    model : GaussianMixture đã fit
        Covariance có thể là full, tied, diag hoặc spherical.

    Returns
    -------
    numpy.ndarray, shape (K,D,D)
        Biểu diễn full để kiểm tra/matching, không mutate estimator.

    Raises
    ------
    FloatingPointError
        Nếu shape không khớp covariance_type.
    """
    k, d = model.means_.shape
    covariance = np.asarray(model.covariances_, dtype=np.float64)
    # STEP 1: Giữ full và broadcast covariance tied dùng chung cho mọi component.
    if model.covariance_type == "full" and covariance.shape == (k, d, d):
        return covariance
    if model.covariance_type == "tied" and covariance.shape == (d, d):
        return np.broadcast_to(covariance, (k, d, d))
    # STEP 2: Chuyển representation diag/spherical thành ma trận cho phép so sánh thống nhất.
    if model.covariance_type == "diag" and covariance.shape == (k, d):
        full = np.zeros((k, d, d), dtype=np.float64)
        diagonal = np.arange(d)
        full[:, diagonal, diagonal] = covariance
        return full
    if model.covariance_type == "spherical" and covariance.shape == (k,):
        return covariance[:, None, None] * np.eye(d, dtype=np.float64)[None, :, :]
    raise FloatingPointError("covariances_ không đúng shape với covariance_type")


def _capture_fit_trace(model, observations):
    """Dùng private hooks sklearn 1.10.0 để trace restart mà sklearn thực sự chọn.

    Mỗi hook chỉ gọi method gốc một lần và lưu bản copy của trạng thái; wrapper
    được xóa trong finally. Trace cuối chỉ trả về khi winner, n_iter và
    convergence khớp estimator đã chọn.
    """
    # STEP 1: Version guard ngăn sử dụng internal API chưa được kiểm tra.
    if sklearn.__version__ != SUPPORTED_TRACE_SKLEARN:
        raise RuntimeError(f"Trace cần scikit-learn=={SUPPORTED_TRACE_SKLEARN}; hiện là {sklearn.__version__}")
    names = ("_initialize_parameters", "_m_step", "_compute_lower_bound")
    originals = {name: getattr(model, name, None) for name in names}
    if any(not callable(method) for method in originals.values()):
        raise RuntimeError("scikit-learn thiếu private hook cần cho trace đã duyệt")

    # STEP 2: Chọn 10 row id Train cố định; gamma chỉ lưu cho mẫu minh họa này.
    sample_ids = np.sort(np.random.default_rng(config.SEED).choice(
        observations.shape[0], size=min(10, observations.shape[0]), replace=False
    )).astype(np.int64)
    restarts = []
    active = None

    def snapshot(phase, iteration):
        """Copy tham số và actual LL tại thời điểm gọi, không giữ view estimator."""
        mean_ll = float(model.score(observations))
        return {
            "restart_id": int(active["restart_id"]),
            "iteration": int(iteration),
            "phase": phase,
            "weights": np.asarray(model.weights_, dtype=np.float64).copy(),
            "means": np.asarray(model.means_, dtype=np.float64).copy(),
            "covariances": np.asarray(model.covariances_, dtype=np.float64).copy(),
            "mean_ll": mean_ll,
            "total_ll": mean_ll * observations.shape[0],
            "sklearn_lower_bound": None,
            "lower_bound_eval_phase": None,
            "lower_bound_delta": None,
            "converged_at_iteration": False,
            "selected_sample_ids": sample_ids.copy(),
            "sample_gamma": np.asarray(
                model.predict_proba(observations[sample_ids]), dtype=np.float64
            ).copy(),
            "sample_labels": np.asarray(
                model.predict(observations[sample_ids]), dtype=np.int64
            ).copy(),
        }

    def observed_initialize(X, random_state, xp=None):
        """Ghi tham số Init sau khi sklearn tạo initialization thực sự."""
        nonlocal active
        result = originals["_initialize_parameters"](X, random_state, xp=xp)
        active = {"restart_id": len(restarts), "snapshots": [], "lower_bounds": []}
        active["snapshots"].append(snapshot("init", 0))
        restarts.append(active)
        return result

    def observed_m_step(X, log_resp, xp=None):
        """Gọi đúng M-step gốc rồi copy trạng thái post-M-step."""
        result = originals["_m_step"](X, log_resp, xp=xp)
        if active is None:
            raise RuntimeError("M-step được gọi trước initialization")
        active["snapshots"].append(snapshot("post_m_step", len(active["snapshots"])))
        return result

    def observed_lower_bound(log_resp, log_prob_norm):
        """Ghi lower bound sklearn tách biệt actual LL snapshot."""
        value = float(originals["_compute_lower_bound"](log_resp, log_prob_norm))
        if active is None or not active["snapshots"]:
            raise RuntimeError("Không tìm thấy snapshot ứng với lower bound")
        previous = active["lower_bounds"][-1] if active["lower_bounds"] else None
        delta = None if previous is None else float(value - previous)
        active["lower_bounds"].append(value)
        row = active["snapshots"][-1]
        row["sklearn_lower_bound"] = value
        row["lower_bound_eval_phase"] = "e_step_before_this_m_step"
        row["lower_bound_delta"] = delta
        row["converged_at_iteration"] = bool(delta is not None and abs(delta) < model.tol)
        return value

    # STEP 3: Cài wrapper tạm; finally khôi phục estimator kể cả fit có lỗi.
    try:
        model._initialize_parameters = observed_initialize
        model._m_step = observed_m_step
        model._compute_lower_bound = observed_lower_bound
        model.fit(observations)
    finally:
        for name in names:
            if name in model.__dict__:
                delattr(model, name)

    # STEP 4: Hook phải ghi đủ một Init và một lower bound cho mỗi EM iteration/restart.
    if len(restarts) != model.n_init or any(
        len(item["snapshots"]) != len(item["lower_bounds"]) + 1 or not item["lower_bounds"]
        for item in restarts
    ):
        raise RuntimeError("History restart/snapshot không khớp semantics fit sklearn")

    # STEP 5: sklearn chọn restart có lower bound cuối lớn nhất; hòa chọn restart đầu tiên.
    final_bounds = np.asarray([item["lower_bounds"][-1] for item in restarts], dtype=np.float64)
    winning_id = int(np.argmax(final_bounds))
    winning = restarts[winning_id]
    if not np.isclose(final_bounds[winning_id], float(model.lower_bound_), rtol=1e-12, atol=1e-14):
        raise RuntimeError("Winning lower bound không khớp lower_bound_ estimator cuối")

    # STEP 6: Không gắn nhãn official nếu snapshot cuối lệch learned parameters của estimator.
    final_snapshot = winning["snapshots"][-1]
    _assert_snapshot_matches_model(final_snapshot, model)
    # STEP 6a: Dãy lower bound winner phải khớp lịch sử sklearn lưu trên estimator.
    trace_bounds = np.asarray(
        [row["sklearn_lower_bound"] for row in winning["snapshots"][1:]], dtype=np.float64
    )
    if not np.allclose(trace_bounds, np.asarray(model.lower_bounds_, dtype=np.float64),
                       rtol=1e-12, atol=1e-14):
        raise RuntimeError("Per-iteration lower bound trong trace lệch model.lower_bounds_")
    n_iter = len(winning["snapshots"]) - 1
    converged = bool(final_snapshot["converged_at_iteration"])
    if n_iter != int(model.n_iter_) or converged != bool(model.converged_):
        raise RuntimeError("n_iter/convergence trong winning trace lệch estimator cuối")

    # STEP 7: Trả trajectory winner; restart còn lại là metadata, không phải EM iterations.
    return {
        "protocol": "sklearn_private_hooks_1.10.0",
        "sklearn_version": sklearn.__version__,
        "base_seed": int(config.SEED),
        "n_init": int(model.n_init),
        "restart_id": winning_id,
        "selected_sample_ids": sample_ids.copy(),
        "n_iter": n_iter,
        "converged": bool(model.converged_),
        "tol": float(model.tol),
        "lower_bound": float(model.lower_bound_),
        "actual_final_mean_ll": float(model.score(observations)),
        "actual_final_total_ll": float(model.score(observations) * observations.shape[0]),
        "winning_restart_verified": True,
        "restart_summaries": [
            {"restart_id": int(item["restart_id"]),
             "n_iter": len(item["snapshots"]) - 1,
             "lower_bound": float(item["lower_bounds"][-1]),
             "converged": bool(item["snapshots"][-1]["converged_at_iteration"])}
            for item in restarts
        ],
        "snapshots": winning["snapshots"],
    }


def _assert_snapshot_matches_model(snapshot, model):
    """So learned parameters của snapshot cuối với estimator sklearn đã chọn.

    Parameters
    ----------
    snapshot : dict
        Snapshot cuối của winning restart.
    model : GaussianMixture
        Estimator sau fit_predict đã hoàn tất.

    Returns
    -------
    None
        Nếu weights, means, covariance khớp sau matching.

    Raises
    ------
    RuntimeError
        Nếu không ghép đủ component hoặc parameters lệch tolerance.
    """
    # STEP 1: Matching Hungarian trên mean để bỏ qua permutation component.
    model_means = np.asarray(model.means_, dtype=np.float64)
    trace_means = np.asarray(snapshot["means"], dtype=np.float64)
    cost = np.linalg.norm(model_means[:, None, :] - trace_means[None, :, :], axis=2)
    model_idx, trace_idx = linear_sum_assignment(cost)
    if not np.array_equal(model_idx, np.arange(model_means.shape[0])):
        raise RuntimeError("Không ghép đủ component giữa trace và estimator cuối")

    # STEP 2: So tham số với tolerance đã duyệt trong DEFINE 3B.
    checks = (
        ("weights", model.weights_, np.asarray(snapshot["weights"])[trace_idx]),
        ("means", model_means, trace_means[trace_idx]),
        ("covariances", _full_covariances(model),
         _snapshot_full_covariances(snapshot, model.covariance_type)[trace_idx]),
    )
    mismatch = [name for name, expected, actual in checks
                if not np.allclose(actual, expected, rtol=1e-7, atol=1e-9)]
    if mismatch:
        raise RuntimeError("Trace cuối lệch estimator ở: " + ", ".join(mismatch))


def _snapshot_full_covariances(snapshot, covariance_type):
    """Chuẩn hóa covariance snapshot thành (K,D,D) theo covariance type.

    Parameters
    ----------
    snapshot : dict
        Snapshot tham số của một iteration.
    covariance_type : str
        Một trong full, tied, diag hoặc spherical.

    Returns
    -------
    numpy.ndarray, shape (K,D,D)
        Representation full chỉ dùng cho so sánh.

    Raises
    ------
    RuntimeError
        Nếu shape không khớp covariance type.
    """
    covariance = np.asarray(snapshot["covariances"], dtype=np.float64)
    k, d = np.asarray(snapshot["means"]).shape
    # STEP 1: Giữ full và broadcast tied đúng quy ước sklearn.
    if covariance_type == "full" and covariance.shape == (k, d, d):
        return covariance
    if covariance_type == "tied" and covariance.shape == (d, d):
        return np.broadcast_to(covariance, (k, d, d))
    # STEP 2: Matrix hóa diag/spherical mà không sửa snapshot gốc.
    if covariance_type == "diag" and covariance.shape == (k, d):
        full = np.zeros((k, d, d), dtype=np.float64)
        diagonal = np.arange(d)
        full[:, diagonal, diagonal] = covariance
        return full
    if covariance_type == "spherical" and covariance.shape == (k,):
        return covariance[:, None, None] * np.eye(d, dtype=np.float64)[None, :, :]
    raise RuntimeError("Covariance snapshot không đúng shape với covariance_type")

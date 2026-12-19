"""Bảng minh họa một trajectory NumPy EM cố định với K=2 trên Train."""
import hashlib

import numpy as np
import pandas as pd
from scipy.special import logsumexp

import config
from src.shared import em_scratch


def trace(Z, n_iter):
    """Chạy EM K=2 với khởi tạo cố định, mọi E/M-step dùng toàn bộ Z.

    Parameters
    ----------
    Z : array-like, shape (N, 2)
        Toàn bộ Train sau preprocessing đã duyệt, hữu hạn và theo thứ tự
        ``config.FEATURES``. Mười mẫu được chọn chỉ dùng cho bảng E-step minh họa.
    n_iter : int
        Số M-step tối đa; số nguyên trong [1, config.MAX_ITER]. Dừng sớm khi
        độ lớn delta mean LL sau cập nhật nhỏ hơn ``config.TOL``.

    Returns
    -------
    dict
        Trace gồm tham số Init và sau từng M-step, LL thật trên toàn N, gamma
        của mười vị trí cố định, bảng tính đủ cho vòng E/M đầu, fingerprint Z,
        số vòng thực hiện và trạng thái hội tụ.

    Raises
    ------
    TypeError, ValueError
        Nếu Z/n_iter sai type, shape, miền giá trị hoặc có giá trị không hữu hạn.
    RuntimeError
        Nếu invariant số học của EM hoặc thống kê M-step không khớp.
    """
    # STEP 1: Kiểm tra ma trận, hai feature và miền cap trước khi tính bất kỳ thống kê nào.
    observations = np.asarray(Z, dtype=np.float64)
    if observations.ndim != 2 or observations.shape[1] != len(config.FEATURES):
        raise ValueError(f"Z phải có shape (N,{len(config.FEATURES)}) theo config.FEATURES")
    if observations.shape[0] < 10:
        raise ValueError("Z cần ít nhất 10 dòng Train để tạo bảng mẫu cố định")
    if not np.isfinite(observations).all():
        raise ValueError("Z phải chứa toàn giá trị hữu hạn")
    if isinstance(n_iter, (bool, np.bool_)) or not isinstance(n_iter, (int, np.integer)):
        raise TypeError("n_iter phải là số nguyên")
    if not 1 <= int(n_iter) <= int(config.MAX_ITER):
        raise ValueError(f"n_iter phải nằm trong [1, config.MAX_ITER={config.MAX_ITER}]")

    # STEP 2: Khởi tạo đúng bộ tham số minh họa đã chốt, không dùng K-Means/random restart.
    n_samples, n_features = observations.shape
    weights = np.array([0.5, 0.5], dtype=np.float64)
    means = np.array([[-1.0, -1.0], [1.0, 1.0]], dtype=np.float64)
    covariances = np.repeat(np.eye(2, dtype=np.float64)[None, :, :], repeats=2, axis=0)
    sample_ids = np.sort(
        np.random.default_rng(config.SEED).choice(n_samples, size=10, replace=False)
    ).astype(np.int64)

    # STEP 3: Init E-step tính gamma và actual mean LL từ toàn bộ N dòng.
    initial_mean_ll, gamma = em_scratch.e_step(observations, weights, means, covariances)
    _validate_responsibilities(gamma, n_samples, k=2, phase="Init")
    snapshots = [
        _snapshot(
            observations, weights, means, covariances, gamma, sample_ids,
            iteration=0, phase="init", mean_ll=initial_mean_ll, delta=None,
            converged=False,
        )
    ]

    # STEP 4: E-step mẫu dùng log-domain để giải thích PDF/density, không ảnh hưởng gamma full.
    e_step_rows = _first_e_step_rows(
        observations, weights, means, covariances, gamma, sample_ids
    )
    previous_mean_ll = float(initial_mean_ll)
    first_m_step_rows = None
    converged = False

    # STEP 5: M-step từng vòng tính trên gamma full; chỉ lưu aggregate riêng cho vòng đầu.
    for iteration in range(1, int(n_iter) + 1):
        weights_new, means_new, covariances_new = em_scratch.m_step(
            observations, gamma, reg_covar=config.REG_COVAR
        )
        if iteration == 1:
            first_m_step_rows = _first_m_step_rows(
                observations, gamma, weights_new, means_new, covariances_new
            )

        # STEP 6: E-step sau cập nhật đánh giá likelihood đúng tại tham số post-M-step.
        current_mean_ll, gamma_new = em_scratch.e_step(
            observations, weights_new, means_new, covariances_new
        )
        _validate_responsibilities(gamma_new, n_samples, k=2, phase=f"iteration {iteration}")
        delta = float(current_mean_ll - previous_mean_ll)
        converged = bool(abs(delta) < config.TOL)
        snapshots.append(
            _snapshot(
                observations, weights_new, means_new, covariances_new, gamma_new, sample_ids,
                iteration=iteration, phase="post_m_step", mean_ll=current_mean_ll,
                delta=delta, converged=converged,
            )
        )

        # STEP 7: Giữ trạng thái mới cho vòng kế; không ép actual LL tăng do regularization.
        weights, means, covariances = weights_new, means_new, covariances_new
        gamma = gamma_new
        previous_mean_ll = float(current_mean_ll)
        if converged:
            break

    # STEP 8: Kiểm tra các tổng giải thích được bằng dữ liệu full N và covariance cuối SPD.
    if first_m_step_rows is None:
        raise RuntimeError("Không tạo được bảng M-step vòng đầu")
    if not np.isclose(sum(row["Nk"] for row in first_m_step_rows), n_samples,
                      rtol=1e-10, atol=1e-8):
        raise RuntimeError("Tổng Nk vòng đầu phải bằng số dòng Train")
    if not np.isclose(float(weights.sum()), 1.0, rtol=1e-10, atol=1e-12):
        raise RuntimeError("Tổng mixture weights cuối phải bằng 1")
    for component_cov in covariances:
        if float(np.linalg.eigvalsh(component_cov).min()) <= 0.0:
            raise RuntimeError("Covariance cuối phải xác định dương")

    # STEP 9: Hash đúng ma trận Train chuẩn hóa để bước tích hợp có thể đối chiếu nguồn dữ liệu.
    canonical = np.ascontiguousarray(observations.astype("<f8", copy=False))
    train_sha256 = hashlib.sha256(canonical.tobytes()).hexdigest()
    return {
        "schema_version": 1,
        "role": "numpy_em_illustration_k2",
        "n_samples": int(n_samples),
        "n_features": int(n_features),
        "k": 2,
        "seed_for_sample_selection": int(config.SEED),
        "selected_sample_ids": sample_ids.copy(),
        "train_sha256": train_sha256,
        "reg_covar": float(config.REG_COVAR),
        "tol": float(config.TOL),
        "max_iter": int(n_iter),
        "n_iter": len(snapshots) - 1,
        "converged": converged,
        "stop_reason": "mean_ll_delta_below_tol" if converged else "max_iter_reached",
        "snapshots": snapshots,
        "e_step_sample_1": e_step_rows,
        "m_step_1": first_m_step_rows,
    }


def export_tables(trace_result):
    """Chuyển trace K=2 thành các bảng numeric có thể xuất CSV hoặc review.

    Parameters
    ----------
    trace_result : dict
        Result từ ``trace`` gồm snapshots và bảng tính E/M vòng đầu.

    Returns
    -------
    dict[str, pandas.DataFrame]
        ``init_parameters``, ``e_step_sample_1``, ``m_step_1``, ``ll_history``
        và ``final_parameters``. Hàm chỉ dựng bảng, không tự ghi file.

    Raises
    ------
    TypeError, ValueError
        Nếu thiếu cấu trúc trace hoặc số snapshot không khớp n_iter.
    """
    # STEP 1: Xác minh trace trước khi tạo bảng để không xuất nhầm history bị thiếu vòng.
    if not isinstance(trace_result, dict):
        raise TypeError("trace_result phải là dict do trace tạo")
    snapshots = trace_result.get("snapshots")
    if not isinstance(snapshots, list) or len(snapshots) != int(trace_result.get("n_iter", -1)) + 1:
        raise ValueError("snapshots phải gồm Init và đúng n_iter trạng thái post-M-step")
    if not snapshots or snapshots[0].get("phase") != "init":
        raise ValueError("Snapshot đầu phải là Init")
    if len(trace_result.get("e_step_sample_1", [])) != 10:
        raise ValueError("Bảng E-step vòng đầu phải có đúng 10 mẫu cố định")
    if len(trace_result.get("m_step_1", [])) != 2:
        raise ValueError("Bảng M-step vòng đầu phải có đúng hai component")

    # STEP 2: Chuyển tham số một snapshot thành hai dòng component với covariance tách cột.
    init_table = _parameter_table(snapshots[0], "init")
    final_table = _parameter_table(snapshots[-1], "final")

    # STEP 3: History chỉ có likelihood thật theo Init/post-M-step; lower bound sklearn không trộn vào.
    ll_rows = [
        {
            "iteration": int(row["iteration"]),
            "phase": row["phase"],
            "mean_ll": float(row["mean_ll"]),
            "total_ll": float(row["total_ll"]),
            "delta_mean_ll": row["delta_mean_ll"],
            "converged_after_step": bool(row["converged"]),
        }
        for row in snapshots
    ]
    return {
        "init_parameters": pd.DataFrame(init_table),
        "e_step_sample_1": pd.DataFrame(trace_result["e_step_sample_1"]),
        "m_step_1": pd.DataFrame(trace_result["m_step_1"]),
        "ll_history": pd.DataFrame(ll_rows),
        "final_parameters": pd.DataFrame(final_table),
    }


def _snapshot(observations, weights, means, covariances, gamma, sample_ids,
              *, iteration, phase, mean_ll, delta, converged):
    """Copy tham số, LL và posterior mẫu tại một trạng thái của EM.

    Parameters
    ----------
    observations : numpy.ndarray, shape (N,D)
        Ma trận Train dùng tính total LL.
    weights, means, covariances : numpy.ndarray
        Tham số mixture có shape (K,), (K,D), (K,D,D).
    gamma : numpy.ndarray, shape (N,K)
        Responsibility E-step tại đúng trạng thái tham số.
    sample_ids : numpy.ndarray, shape (10,)
        Vị trí tương đối của 10 dòng Train minh họa.
    iteration : int
        0 cho Init, hoặc số M-step đã chạy.
    phase : str
        init hoặc post_m_step.
    mean_ll : float
        Actual mean log-likelihood trên toàn N dòng.
    delta : float | None
        LL hiện tại trừ LL snapshot trước đó; Init không có delta.
    converged : bool
        True khi abs(delta) nhỏ hơn tol sau M-step này.

    Returns
    -------
    dict
        Snapshot độc lập với estimator/array nguồn.
    """
    # STEP 1: Lưu copy để các vòng sau không làm thay đổi history đã ghi.
    labels = np.argmax(gamma, axis=1)
    return {
        "iteration": int(iteration),
        "phase": phase,
        "weights": np.asarray(weights, dtype=np.float64).copy(),
        "means": np.asarray(means, dtype=np.float64).copy(),
        "covariances": np.asarray(covariances, dtype=np.float64).copy(),
        "mean_ll": float(mean_ll),
        "total_ll": float(mean_ll * observations.shape[0]),
        "delta_mean_ll": None if delta is None else float(delta),
        "converged": bool(converged),
        "selected_sample_ids": np.asarray(sample_ids, dtype=np.int64).copy(),
        "sample_gamma": np.asarray(gamma[sample_ids], dtype=np.float64).copy(),
        "sample_labels": np.asarray(labels[sample_ids], dtype=np.int64).copy(),
    }


def _validate_responsibilities(gamma, n_samples, *, k, phase):
    """Báo lỗi nếu gamma full không hữu hạn, sai shape hoặc tổng mỗi hàng sai.

    Parameters
    ----------
    gamma : array-like, shape (N,K)
        Posterior responsibility do ``em_scratch.e_step`` trả.
    n_samples : int
        Số dòng Train đã dùng.
    k : int
        Số component, ở minh họa này là 2.
    phase : str
        Nhãn trạng thái để đưa vào thông báo lỗi.

    Returns
    -------
    None
        Nếu gamma thỏa simplex row-wise.
    """
    # STEP 1: Kiểm tra đầy đủ N dòng; sample 10 chỉ phục vụ bảng minh họa.
    values = np.asarray(gamma, dtype=np.float64)
    if values.shape != (n_samples, k) or not np.isfinite(values).all() or np.any(values < 0.0):
        raise RuntimeError(f"gamma tại {phase} phải hữu hạn, không âm và có shape (N,K)")
    if not np.allclose(values.sum(axis=1), 1.0, rtol=1e-10, atol=1e-12):
        raise RuntimeError(f"Tổng gamma từng hàng tại {phase} phải bằng 1")


def _first_e_step_rows(observations, weights, means, covariances, gamma, sample_ids):
    """Tính bảng log/PDF/gamma vòng E đầu cho 10 mẫu, gamma vẫn lấy từ full E-step.

    Parameters
    ----------
    observations : numpy.ndarray, shape (N,2)
        Train đã scale.
    weights, means, covariances : numpy.ndarray
        Tham số Init.
    gamma : numpy.ndarray, shape (N,2)
        Responsibility được tính từ toàn bộ Train.
    sample_ids : numpy.ndarray, shape (10,)
        Vị trí dòng cố định cần trình bày.

    Returns
    -------
    list[dict]
        Mỗi dict là một dòng mẫu, có log densities và posterior hai component.
    """
    rows = []
    # STEP 1: Log-domain quantities là nguồn chính để tránh underflow mật độ.
    for sample_id in sample_ids:
        point = observations[int(sample_id):int(sample_id) + 1]
        log_gaussian = np.array([
            em_scratch.log_gaussian(point, means[k], covariances[k])[0]
            for k in range(2)
        ], dtype=np.float64)
        log_joint = np.log(weights) + log_gaussian
        log_mixture = float(logsumexp(log_joint))
        posterior = np.asarray(gamma[int(sample_id)], dtype=np.float64)

        # STEP 2: Chuyển PDF/density sang số thực chỉ để trình bày; giữ cờ khi không biểu diễn được.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            pdf = np.exp(log_gaussian)
            weighted_density = np.exp(log_joint)
        row = {
            "sample_idx": int(sample_id),
            "z1": float(point[0, 0]),
            "z2": float(point[0, 1]),
            "log_gaussian_1": float(log_gaussian[0]),
            "log_gaussian_2": float(log_gaussian[1]),
            "pdf_1": _finite_or_none(pdf[0]),
            "pdf_2": _finite_or_none(pdf[1]),
            "pdf_1_status": _exp_status(log_gaussian[0], pdf[0]),
            "pdf_2_status": _exp_status(log_gaussian[1], pdf[1]),
            "weighted_density_1": _finite_or_none(weighted_density[0]),
            "weighted_density_2": _finite_or_none(weighted_density[1]),
            "weighted_density_1_status": _exp_status(log_joint[0], weighted_density[0]),
            "weighted_density_2_status": _exp_status(log_joint[1], weighted_density[1]),
            "log_joint_1": float(log_joint[0]),
            "log_joint_2": float(log_joint[1]),
            "log_mixture": log_mixture,
            "gamma_1": float(posterior[0]),
            "gamma_2": float(posterior[1]),
            "sum_gamma": float(posterior.sum()),
        }
        rows.append(row)
    return rows


def _first_m_step_rows(observations, gamma, weights, means, covariances):
    """Tạo sufficient statistics M-step đầu từ toàn bộ N posterior.

    Parameters
    ----------
    observations : numpy.ndarray, shape (N,D)
        Toàn bộ Train.
    gamma : numpy.ndarray, shape (N,K)
        E-step responsibility tại Init.
    weights, means, covariances : numpy.ndarray
        Kết quả đã cập nhật bởi ``em_scratch.m_step``.

    Returns
    -------
    list[dict]
        Một dòng/component với Nk, weighted sums, mean, scatter trước/sau reg
        và hard MAP count sau E-step vòng 1.

    Raises
    ------
    RuntimeError
        Nếu công thức tính tay không khớp output của m_step.
    """
    n, d = observations.shape
    k_count = gamma.shape[1]
    nk = gamma.sum(axis=0)
    weighted_sums = gamma.T @ observations
    manual_means = weighted_sums / nk[:, None]
    pre_regularized = np.empty((k_count, d, d), dtype=np.float64)
    for component in range(k_count):
        differences = observations - manual_means[component]
        pre_regularized[component] = (
            (gamma[:, [component]] * differences).T @ differences / nk[component]
        )
    expected_covariances = pre_regularized + config.REG_COVAR * np.eye(d)[None, :, :]
    if not np.allclose(weights, nk / n, rtol=1e-12, atol=1e-12):
        raise RuntimeError("Mixture weights không khớp Nk/N ở M-step vòng đầu")
    if not np.allclose(means, manual_means, rtol=1e-12, atol=1e-12):
        raise RuntimeError("Means không khớp weighted sum/Nk ở M-step vòng đầu")
    if not np.allclose(covariances, expected_covariances, rtol=1e-10, atol=1e-12):
        raise RuntimeError("Covariance không khớp scatter trước/sau regularization")

    # STEP 1: Hard count là nhãn MAP sau E-step cập nhật, không thay cho soft Nk.
    _, gamma_after = em_scratch.e_step(observations, weights, means, covariances)
    map_counts = np.bincount(np.argmax(gamma_after, axis=1), minlength=k_count)
    rows = []
    # STEP 2: Ghi từng đại lượng đủ để kiểm tra công thức bằng tay theo component.
    for component in range(k_count):
        row = {
            "component": component,
            "N": int(n),
            "Nk": float(nk[component]),
            "sum_gamma_x1": float(weighted_sums[component, 0]),
            "sum_gamma_x2": float(weighted_sums[component, 1]),
            "new_weight": float(weights[component]),
            "new_mean_1": float(means[component, 0]),
            "new_mean_2": float(means[component, 1]),
            "new_cov_11_before_reg": float(pre_regularized[component, 0, 0]),
            "new_cov_12_before_reg": float(pre_regularized[component, 0, 1]),
            "new_cov_21_before_reg": float(pre_regularized[component, 1, 0]),
            "new_cov_22_before_reg": float(pre_regularized[component, 1, 1]),
            "reg_covar": float(config.REG_COVAR),
            "new_cov_11_after_reg": float(covariances[component, 0, 0]),
            "new_cov_12_after_reg": float(covariances[component, 0, 1]),
            "new_cov_21_after_reg": float(covariances[component, 1, 0]),
            "new_cov_22_after_reg": float(covariances[component, 1, 1]),
            "map_count_after_e_step_1": int(map_counts[component]),
        }
        rows.append(row)
    return rows


def _parameter_table(snapshot, phase):
    """Dựng hai dòng component từ snapshot Init hoặc Final.

    Parameters
    ----------
    snapshot : dict
        Snapshot EM với weights/means/covariances.
    phase : str
        Nhãn init hoặc final để người đọc phân biệt hai bộ tham số.

    Returns
    -------
    list[dict]
        Hai hàng numeric, covariance được trải thành bốn entry 2×2.
    """
    # STEP 1: Trải ma trận 2×2 thành cột để bảng giống worksheet và dễ đối chiếu.
    rows = []
    for component in range(2):
        covariance = snapshot["covariances"][component]
        rows.append({
            "phase": phase,
            "component": component,
            "weight": float(snapshot["weights"][component]),
            "mean_1": float(snapshot["means"][component, 0]),
            "mean_2": float(snapshot["means"][component, 1]),
            "cov_11": float(covariance[0, 0]),
            "cov_12": float(covariance[0, 1]),
            "cov_21": float(covariance[1, 0]),
            "cov_22": float(covariance[1, 1]),
            "mean_ll": float(snapshot["mean_ll"]),
            "total_ll": float(snapshot["total_ll"]),
        })
    return rows


def _finite_or_none(value):
    """Trả float hữu hạn hoặc None để bảng không ghi Infinity/NaN."""
    number = float(value)
    return number if np.isfinite(number) else None


def _exp_status(log_value, exp_value):
    """Nêu rõ exp(log-domain) hữu hạn, underflow về 0 hay overflow."""
    if not np.isfinite(exp_value):
        return "overflow_unrepresentable"
    if exp_value == 0.0 and np.isfinite(log_value):
        return "underflow_to_zero"
    return "finite"

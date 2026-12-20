"""B3 · Fit mô hình đã duyệt, trace winning restart và chẩn đoán trên Train.

Nhận từ ctx: Z_train, n_init, B2 model cache
Thêm vào ctx: model, order, diagnostics, em_trace, n_init_diagnostics, b3_artifacts
"""
import json
import hashlib

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

import config
from . import fit
from . import diagnostics
from . import em_trace
from . import figures


def run(ctx, store):
    """Refit mô hình B2 đã duyệt và xác nhận kết quả khớp cache cùng run.

    Parameters
    ----------
    ctx : dict
        Cần ``Z_train`` shape (N,D), ``n_init``, scaler đã fit trên Train,
        ``grid`` có model cache và ``k_choice`` từ B2.
    store : NumberStore
        Giữ trong pipeline contract; nhóm 3A chưa ghi NumberStore vì chưa có
        mapping slide được DEFINE.

    Returns
    -------
    dict
        Bản sao ctx, bổ sung model/order, diagnostics, trace NumPy K=2,
        n_init diagnostics và đường dẫn artifact B3. Các key đầu vào được giữ.

    Raises
    ------
    TypeError, KeyError, ValueError
        Nếu ctx, dữ liệu Train, cache B2 hoặc scaler không thỏa contract.
    RuntimeError
        Nếu lựa chọn B2 không khớp config, estimator cache thiếu, phép sắp xếp
        không tương đương qua scaler hoặc refit lệch model B2 ngoài tolerance.
    """
    required = {"Z_train", "n_init", "scaler", "grid", "k_choice"}
    if not isinstance(ctx, dict):
        raise TypeError("ctx phải là dict")
    missing = required.difference(ctx)
    if missing:
        raise KeyError("ctx B3 thiếu key: " + ", ".join(sorted(missing)))
    paths = ctx.get("output_paths", config.output_paths())
    if paths != config.output_paths():
        raise RuntimeError("ctx['output_paths'] phải khớp output mode đang active để không trộn artifacts")

    # STEP 1: Chặn fit nếu B2 chưa xác nhận đúng lựa chọn đang khóa trong config.
    choice = ctx["k_choice"]
    if not isinstance(choice, dict):
        raise TypeError("ctx['k_choice'] phải là dict từ pipeline B2")
    expected_choice = (config.K_CHOSEN, config.COV_CHOSEN)
    actual_choice = (choice.get("k"), choice.get("covariance_type"))
    if choice.get("status") != "approved" or actual_choice != expected_choice:
        raise RuntimeError(
            f"B2 choice phải approved và bằng {expected_choice}; "
            f"nhận {actual_choice} / status={choice.get('status')!r}"
        )

    # STEP 2: Lấy đúng cache được fit trên cùng Z_train và cùng n_init ở B2.
    grid_result = ctx["grid"]
    if not isinstance(grid_result, dict) or not isinstance(grid_result.get("models"), dict):
        raise TypeError("ctx['grid']['models'] phải là model cache của B2")
    cache_key = (config.COV_CHOSEN, config.K_CHOSEN)
    reference_model = grid_result["models"].get(cache_key)
    if reference_model is None:
        raise RuntimeError(f"B2 không có model hợp lệ trong cache tại {cache_key}")

    # STEP 3: Capture đúng winning restart trong lần fit n_init hiện tại, không fit/replay lần hai.
    model, order, trace = fit.fit_final_with_trace(ctx["Z_train"], ctx["n_init"])

    # STEP 4: Xác nhận thứ tự theo Z tương đương với thứ tự mean inverse-transform.
    scaler = ctx["scaler"]
    if not callable(getattr(scaler, "inverse_transform", None)):
        raise ValueError("ctx['scaler'] phải là transformer đã fit có inverse_transform")
    means_original = np.asarray(scaler.inverse_transform(model.means_), dtype=np.float64)
    if means_original.shape != model.means_.shape or not np.isfinite(means_original).all():
        raise ValueError("scaler.inverse_transform(means_) phải hữu hạn và giữ shape")
    original_order = np.argsort(means_original[:, 1], kind="stable")
    if not np.array_equal(order, original_order):
        raise RuntimeError("Thứ tự cụm trên Z không khớp thứ tự mean Amt ở đơn vị gốc")

    # STEP 5: Đối chiếu hyperparameter đã dùng trước khi so các nghiệm của hai estimator.
    compared_params = (
        "n_components", "covariance_type", "n_init", "init_params", "reg_covar",
        "tol", "max_iter", "random_state",
    )
    final_params = model.get_params(deep=False)
    reference_params = reference_model.get_params(deep=False)
    parameter_mismatches = [
        name for name in compared_params if final_params.get(name) != reference_params.get(name)
    ]
    if parameter_mismatches:
        raise RuntimeError("Model B3 và cache B2 lệch cấu hình: " + ", ".join(parameter_mismatches))

    # STEP 6: Ghép component bằng khoảng cách mean rồi so LL và tham số không phụ thuộc nhãn.
    _assert_matches_b2(reference_model, model, ctx["Z_train"])

    # STEP 7: Gắn identity mode/run để trace không thể bị lẫn với NumPy K=2.
    run_mode = str(ctx.get("run_mode", "unknown"))
    trace["run_id"] = str(paths.root.name)
    trace["mode"] = run_mode
    trace["covariance_type"] = str(model.covariance_type)

    # STEP 8: Chạy diagnostics trên Train và gắn cùng history đã xác minh.
    diagnostic_result = diagnostics.diagnostics(model, ctx["Z_train"], trace_result=trace)
    artifact_paths = _write_diagnostic_artifacts(paths, diagnostic_result, model, run_mode)

    # STEP 9: Tạo bảng NumPy K=2 riêng; toàn bộ bước EM vẫn dùng full Train.
    em_trace_result = em_trace.trace(ctx["Z_train"], n_iter=int(config.MAX_ITER))
    if em_trace_result["train_sha256"] != _train_sha256(ctx["Z_train"]):
        raise RuntimeError("Trace NumPy K=2 không khớp fingerprint Train của B3")
    em_tables = em_trace.export_tables(em_trace_result)

    # STEP 10: Chạy evidence n_init đầy đủ chỉ với run cấu hình chính, không kéo vào fast mode.
    ninit_result = _ninit_diagnostics_status(ctx["n_init"], run_mode)

    # STEP 11: Tọa độ sample/giới hạn trục được bổ sung chỉ cho hình, không vào model/trace JSON.
    plot_trace = build_plot_trace_context(trace, ctx["Z_train"], order)
    figure_paths = {
        "em_snapshots": figures.plot_em_snapshots(plot_trace),
        "em_ll_curve": figures.plot_ll_curve(trace),
        "final_clusters": figures.plot_clusters(model, ctx["Z_train"]),
    }

    # STEP 12: Lưu bảng K=2, n_init và tham chiếu B2 vào output của mode đang chạy.
    integration_paths = _write_step3_integration_artifacts(
        paths, em_tables, em_trace_result, ninit_result, ctx, run_mode, figure_paths
    )
    artifact_paths.update(integration_paths)
    artifact_paths["figures"] = figure_paths
    diagnostic_result["artifact_paths"] = artifact_paths

    # STEP 9: Giữ estimator nguyên bản; downstream dùng order để hiển thị nhất quán.
    updated = dict(ctx)
    updated.update({
        "model": model,
        "order": order,
        "diagnostics": diagnostic_result,
        "em_trace": em_trace_result,
        "n_init_diagnostics": ninit_result,
        "b3_artifacts": {"tables": integration_paths, "figures": figure_paths},
    })
    return updated


def _ninit_diagnostics_status(n_init, run_mode):
    """Ghi quyết định chỉ chạy số khởi tạo chính, không fit đối chứng n_init khác."""
    # STEP 1: Tôn trọng yêu cầu chỉ dùng N_INIT=20; không gọi double_check/stuck_evidence.
    return {
        "status": "not_run",
        "reason": "Theo quyết định người dùng: giữ N_INIT=20 và không đánh giá n_init khác",
        "configured_n_init": int(n_init),
        "run_mode": str(run_mode),
    }


def build_plot_trace_context(trace, Z_train, order):
    """Tạo context hình từ full Train và trace đã xác minh (tái sử dụng ở Lớp 2 mà không refit)."""
    return _plot_trace_context(trace, Z_train, order)


def _plot_trace_context(trace, Z_train, order):
    """Tạo context hình từ full Train, giữ tọa độ mẫu chỉ trong bộ nhớ vẽ."""
    # STEP 1: Xác nhận id trace chỉ là vị trí Train hợp lệ, không phải CLIENTNUM.
    observations = np.asarray(Z_train, dtype=np.float64)
    sample_ids = np.asarray(trace.get("selected_sample_ids"), dtype=np.int64)
    if (observations.ndim != 2 or observations.shape[1] != 2
            or sample_ids.ndim != 1 or np.any(sample_ids < 0)
            or np.any(sample_ids >= len(observations))):
        raise ValueError("Trace sample id phải là vị trí hợp lệ trong Z_train")

    # STEP 2: Giới hạn trục bao gồm toàn Train và ellipse lớn nhất của mọi snapshot.
    snapshots = trace.get("snapshots", [])
    if not snapshots:
        raise ValueError("Không thể định trục khi trace không có snapshot")
    means = [np.asarray(row["means"], dtype=np.float64) for row in snapshots]
    covariances = [
        _snapshot_covariances(row, trace["covariance_type"]) for row in snapshots
    ]
    all_centers = np.concatenate(means, axis=0)
    all_radii = np.concatenate([
        2.0 * np.sqrt(np.maximum(np.linalg.eigvalsh(cov), 0.0))[:, -1:]
        for cov in covariances
    ], axis=0)
    lower = np.minimum(observations.min(axis=0), (all_centers - all_radii).min(axis=0))
    upper = np.maximum(observations.max(axis=0), (all_centers + all_radii).max(axis=0))
    margin = np.maximum((upper - lower) * 0.04, 0.05)

    # STEP 3: Copy dictionary trước khi bổ sung context; estimator history không bị mutate.
    payload = dict(trace)
    payload.update({
        "selected_sample_coordinates": observations[sample_ids].copy(),
        "display_order": np.asarray(order, dtype=np.int64).copy(),
        "axis_limits": np.column_stack((lower - margin, upper + margin)),
    })
    return payload


def _train_sha256(Z_train):
    """Tính fingerprint bytes little-endian của ma trận Train float64."""
    # STEP 1: Chuẩn hóa layout/dtype để cùng Train có hash ổn định giữa các hệ chạy.
    canonical = np.ascontiguousarray(np.asarray(Z_train, dtype="<f8"))
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def _write_step3_integration_artifacts(paths, em_tables, em_trace_result,
                                       ninit_result, ctx, mode, figure_paths):
    """Lưu bảng K=2/n_init và metadata tham chiếu B2 cho đúng output mode."""
    from pathlib import Path

    # STEP 1: Dùng path đã được runner chọn; không tạo thêm root hay chạm official khác mode.
    paths.tables.mkdir(parents=True, exist_ok=True)
    table_paths = {}
    for name, table in em_tables.items():
        target = paths.tables / f"em_k2_{name}.csv"
        table.to_csv(target, index=False, na_rep="", encoding="utf-8")
        table_paths[f"em_k2_{name}"] = str(target)

    # STEP 2: Lưu đúng trạng thái quyết định; không nhận hay xuất bảng so n_init khác.
    ninit_summary = {
        key: ninit_result[key]
        for key in ("status", "reason", "configured_n_init", "run_mode")
        if key in ninit_result
    }

    # STEP 3: Chỉ tham chiếu file B2 hiện có và hash nội dung; không refit/rewrite grid.
    b2_path = None
    b2_artifacts = ctx.get("b2_artifacts")
    b2_files = b2_artifacts.get("tables", {}) if isinstance(b2_artifacts, dict) else {}
    if isinstance(b2_files, dict):
        b2_path = b2_files.get("grid_bic.csv")
    b2_reference = {"status": "not_available", "path": None, "sha256": None}
    if b2_path is not None:
        source = Path(b2_path)
        b2_reference["path"] = str(source)
        if source.is_file():
            b2_reference.update({
                "status": "referenced",
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            })
        else:
            b2_reference["status"] = "path_missing"

    # STEP 4: JSON ghi provenance/summary nhưng không chứa tọa độ hay dữ liệu từng khách hàng.
    metadata_path = paths.root / "step3_integration_metadata.json"
    payload = {
        "run_id": str(paths.root.name),
        "mode": mode,
        "official": mode == "official",
        "train": {
            "shape": [int(em_trace_result["n_samples"]), int(em_trace_result["n_features"])],
            "sha256": em_trace_result["train_sha256"],
        },
        "numpy_em_illustration": {
            key: em_trace_result[key]
            for key in ("role", "schema_version", "k", "n_iter", "converged", "stop_reason",
                        "reg_covar", "tol", "max_iter")
        },
        "n_init_diagnostics": ninit_summary,
        "b2_grid_reference": b2_reference,
        "files": table_paths,
        "figures": figure_paths,
    }
    _write_json(metadata_path, payload)
    table_paths["integration_metadata"] = str(metadata_path)
    if b2_reference["status"] == "referenced":
        table_paths["b2_grid_reference"] = b2_reference["path"]
    return table_paths


def _full_covariances(model):
    """Chuẩn hóa covariance sklearn về (K,D,D) để đối chiếu component.

    Parameters
    ----------
    model : sklearn.mixture.GaussianMixture
        Estimator đã fit; ``covariances_`` giữ shape riêng của covariance type.

    Returns
    -------
    numpy.ndarray, shape (K, D, D)
        View/ma trận full để ghép và so component. Đây chỉ là biểu diễn trong
        bộ nhớ; estimator gốc và loại covariance của nó không bị thay đổi.

    Raises
    ------
    ValueError
        Nếu shape ``covariances_`` không khớp loại covariance của estimator.
    """
    k, d = model.means_.shape
    covariance = np.asarray(model.covariances_, dtype=np.float64)
    # STEP 1: Full đã có đúng contract, còn tied được broadcast cùng ma trận cho mọi component.
    if model.covariance_type == "full" and covariance.shape == (k, d, d):
        return covariance
    if model.covariance_type == "tied" and covariance.shape == (d, d):
        return np.broadcast_to(covariance, (k, d, d))
    # STEP 2: Diagonal và spherical được biểu diễn ma trận hóa chỉ để so sánh thống nhất.
    if model.covariance_type == "diag" and covariance.shape == (k, d):
        full = np.zeros((k, d, d), dtype=np.float64)
        diagonal = np.arange(d)
        full[:, diagonal, diagonal] = covariance
        return full
    if model.covariance_type == "spherical" and covariance.shape == (k,):
        return covariance[:, None, None] * np.eye(d, dtype=np.float64)[None, :, :]
    raise ValueError("covariances_ không đúng shape với covariance_type")


def _assert_matches_b2(reference_model, model, Z_train):
    """Kiểm tra refit có tái hiện estimator cache B2 trên đúng Train hay không.

    Parameters
    ----------
    reference_model, model : sklearn.mixture.GaussianMixture
        Hai estimator cùng cấu hình và đã fit; nhãn component có thể khác thứ tự.
    Z_train : array-like, shape (N, D)
        Chính ma trận Train dùng cho B2 và B3, không phải Test.

    Returns
    -------
    None
        Kết thúc bình thường khi score, tham số ghép và ARI đạt tiêu chí.

    Raises
    ------
    RuntimeError
        Nếu mean LL khác ngoài ``rtol=1e-8, atol=1e-10``, tham số khác ngoài
        ``rtol=1e-7, atol=1e-9`` hoặc ARI nhãn không bằng 1.
    """
    # STEP 1: So actual mean LL (model.score), không dùng lower_bound_ làm thay thế.
    score_reference = float(reference_model.score(Z_train))
    score_final = float(model.score(Z_train))
    if not np.isclose(score_final, score_reference, rtol=1e-8, atol=1e-10):
        raise RuntimeError(
            f"Actual mean LL B3 lệch model B2: {score_final:.16g} so với {score_reference:.16g}"
        )

    # STEP 2: Ghép component bằng Hungarian assignment trên khoảng cách Euclidean giữa means.
    reference_means = np.asarray(reference_model.means_, dtype=np.float64)
    final_means = np.asarray(model.means_, dtype=np.float64)
    if reference_means.shape != final_means.shape:
        raise RuntimeError("Shape means_ của model B2 và B3 không khớp")
    cost = np.linalg.norm(reference_means[:, None, :] - final_means[None, :, :], axis=2)
    reference_indices, final_indices = linear_sum_assignment(cost)
    if not np.array_equal(reference_indices, np.arange(reference_means.shape[0])):
        raise RuntimeError("Không ghép đủ component giữa model B2 và B3")

    # STEP 3: Cùng permutation áp dụng lên weights, means và covariance trước khi so tolerance.
    final_weights = np.asarray(model.weights_, dtype=np.float64)[final_indices]
    final_means = final_means[final_indices]
    final_covariances = _full_covariances(model)[final_indices]
    reference_covariances = _full_covariances(reference_model)
    parameter_checks = (
        ("weights", np.asarray(reference_model.weights_, dtype=np.float64), final_weights),
        ("means", reference_means, final_means),
        ("covariances", reference_covariances, final_covariances),
    )
    failed = [
        name for name, expected, actual in parameter_checks
        if not np.allclose(actual, expected, rtol=1e-7, atol=1e-9)
    ]

    # STEP 4: ARI không phụ thuộc hoán vị label; khác biệt cho thấy hai estimator phân cụm khác.
    ari = float(adjusted_rand_score(reference_model.predict(Z_train), model.predict(Z_train)))
    if ari != 1.0:
        failed.append(f"ARI={ari:.16g}")
    if failed:
        raise RuntimeError("Refit B3 không khớp model cache B2 ở: " + ", ".join(failed))


def _write_diagnostic_artifacts(paths, result, model, mode):
    """Lưu official trace long-form, tol sensitivity và metadata JSON strict.

    Parameters
    ----------
    paths : config.OutputPaths
        Output paths active theo run mode; official path nằm dưới staging.
    result : dict
        Diagnostics và trace đã được kiểm tra trên Train.
    model : GaussianMixture đã fit
        Model chính B3.
    mode : str
        Mode thực tế của run.

    Returns
    -------
    dict[str, str]
        Tên artifact và đường dẫn đã ghi.
    """
    trace = result["trace"]
    paths.tables.mkdir(parents=True, exist_ok=True)
    run_id = trace["run_id"]
    restart_id = int(trace["restart_id"])
    parameter_rows, sample_rows = [], []

    # STEP 1: Mở covariance thành entry dài; mỗi dòng vẫn có phase/iteration/actual LL.
    for snapshot in trace["snapshots"]:
        covariance = _snapshot_covariances(snapshot, model.covariance_type)
        for component in range(model.n_components):
            for row_index in range(model.means_.shape[1]):
                for column_index in range(model.means_.shape[1]):
                    parameter_rows.append({
                        "run_id": run_id, "mode": mode, "restart_id": restart_id,
                        "iteration": snapshot["iteration"], "phase": snapshot["phase"],
                        "component": component, "weight": float(snapshot["weights"][component]),
                        "mean_0": float(snapshot["means"][component, 0]),
                        "mean_1": float(snapshot["means"][component, 1]),
                        "covariance_row": row_index, "covariance_column": column_index,
                        "covariance_value": float(covariance[component, row_index, column_index]),
                        "actual_mean_ll": float(snapshot["mean_ll"]),
                        "actual_total_ll": float(snapshot["total_ll"]),
                        "sklearn_lower_bound": snapshot["sklearn_lower_bound"],
                        "lower_bound_eval_phase": snapshot["lower_bound_eval_phase"],
                        "lower_bound_delta": snapshot["lower_bound_delta"],
                        "converged_at_iteration": bool(snapshot["converged_at_iteration"]),
                    })

        # STEP 2: Lưu gamma trên cùng 10 row id; không dùng chúng để fit hoặc tính LL.
        sample_ids = np.asarray(snapshot["selected_sample_ids"], dtype=int)
        sample_gamma = np.asarray(snapshot["sample_gamma"], dtype=np.float64)
        sample_labels = np.asarray(snapshot["sample_labels"], dtype=int)
        for sample_position, sample_id in enumerate(sample_ids):
            for component in range(model.n_components):
                sample_rows.append({
                    "run_id": run_id, "mode": mode, "restart_id": restart_id,
                    "iteration": snapshot["iteration"], "phase": snapshot["phase"],
                    "train_row_position": int(sample_id), "component": component,
                    "gamma": float(sample_gamma[sample_position, component]),
                    "map_label": int(sample_labels[sample_position]),
                })

    # STEP 3: Giữ số numeric đủ precision; CSV trống cho null lower bound ở Init.
    parameter_path = paths.tables / "em_trace_parameters.csv"
    sample_path = paths.tables / "em_trace_samples.csv"
    tolerance_path = paths.tables / "tol_sensitivity.csv"
    diagnostics_path = paths.root / "em_diagnostics.json"
    metadata_path = paths.root / "em_trace_metadata.json"
    _write_csv(parameter_path, parameter_rows)
    _write_csv(sample_path, sample_rows)
    _write_csv(tolerance_path, result["tol_comparison"])

    # STEP 4: Metadata mô tả lower_bound timing riêng; snapshots đầy đủ nằm ở CSV.
    trace_metadata = {key: value for key, value in trace.items() if key != "snapshots"}
    payload = {
        "run_id": run_id,
        "mode": mode,
        "trace": trace_metadata,
        "model_parameters": {
            "estimator": model.get_params(deep=False),
            "weights": np.asarray(model.weights_, dtype=np.float64).tolist(),
            "means": np.asarray(model.means_, dtype=np.float64).tolist(),
            "covariances": np.asarray(model.covariances_, dtype=np.float64).tolist(),
            "converged": bool(model.converged_),
            "n_iter": int(model.n_iter_),
            "lower_bound": float(model.lower_bound_),
            "actual_mean_ll": float(result["summary"]["actual_mean_ll"]),
        },
        "diagnostics": {key: value for key, value in result.items() if key != "trace"},
        "files": {
            "trace_parameters": str(parameter_path), "trace_samples": str(sample_path),
            "tol_sensitivity": str(tolerance_path),
        },
    }
    _write_json(diagnostics_path, payload["diagnostics"])
    _write_json(metadata_path, payload)
    return {
        "trace_parameters": str(parameter_path), "trace_samples": str(sample_path),
        "tol_sensitivity": str(tolerance_path), "diagnostics": str(diagnostics_path),
        "trace_metadata": str(metadata_path),
    }


def _snapshot_covariances(snapshot, covariance_type):
    """Chuyển covariance snapshot sang (K,D,D) để xuất CSV long.

    Parameters
    ----------
    snapshot : dict
        Bản copy tham số tại một iteration.
    covariance_type : str
        Loại covariance đúng như GaussianMixture.

    Returns
    -------
    numpy.ndarray, shape (K,D,D)
        Covariance trong representation thống nhất, không sửa snapshot.

    Raises
    ------
    ValueError
        Nếu shape không khớp covariance type.
    """
    covariance = np.asarray(snapshot["covariances"], dtype=np.float64)
    k, d = np.asarray(snapshot["means"]).shape
    # STEP 1: Giữ full/tied theo sklearn; tied dùng cùng ma trận cho từng component.
    if covariance_type == "full" and covariance.shape == (k, d, d):
        return covariance
    if covariance_type == "tied" and covariance.shape == (d, d):
        return np.broadcast_to(covariance, (k, d, d))
    # STEP 2: Matrix hóa diag/spherical để schema CSV nhất quán.
    if covariance_type == "diag" and covariance.shape == (k, d):
        full = np.zeros((k, d, d), dtype=np.float64)
        indices = np.arange(d)
        full[:, indices, indices] = covariance
        return full
    if covariance_type == "spherical" and covariance.shape == (k,):
        return covariance[:, None, None] * np.eye(d, dtype=np.float64)[None, :, :]
    raise ValueError("Covariance snapshot không đúng shape với covariance_type")


def _write_csv(path, rows):
    """Ghi row dictionaries thành CSV numeric, không làm tròn và null để trống."""
    import pandas as pd

    # STEP 1: DataFrame giữ cột số dạng numeric để artifact có thể tái sử dụng.
    pd.DataFrame(rows).to_csv(path, index=False, na_rep="", encoding="utf-8")


def _json_safe(value):
    """Chuyển NumPy/path sang JSON primitives và từ chối giá trị không hữu hạn."""
    from pathlib import Path

    # STEP 1: Chuẩn hóa đệ quy trước khi serialize strict JSON.
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("Không ghi NaN/Infinity vào JSON diagnostics")
    return value


def _write_json(path, payload):
    """Ghi JSON UTF-8 với allow_nan=False để metadata không chứa NaN/Infinity."""
    # STEP 1: Tạo payload hoàn chỉnh trong memory rồi mới ghi file đích.
    encoded = json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(encoded + "\n", encoding="utf-8")

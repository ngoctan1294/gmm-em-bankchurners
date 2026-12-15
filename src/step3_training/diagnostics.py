"""Chẩn đoán EM của mô hình chốt."""
import numpy as np

import config
from src.shared import em_scratch
from src.shared.models import make_gmm


def diagnostics(model, Z_train, n_init):
    """Chẩn đoán EM của mô hình chốt.

    Args:
        model (GaussianMixture): mô hình chốt.
        Z_train (ndarray n×d): Train đã chuẩn hóa.
        n_init (int): số lần khởi tạo cho bản fit tol=1e-6 và EM tự cài.

    Returns:
        dict: converged, n_iter, mean_ll, min_eig (λ nhỏ nhất của các Σ), min_pi,
        strict_n_iter / strict_mean_ll (fit lại với tol=1e-6), ll_history (ndarray, EM tự cài),
        ll_monotone (bool), scratch_mean_ll.
    """
    strict = make_gmm(config.K_CHOSEN, config.COV_CHOSEN, n_init, tol=1e-6, max_iter=1000).fit(Z_train)
    scratch = em_scratch.fit(Z_train, config.K_CHOSEN, n_init=n_init, max_iter=config.MAX_ITER,
                             tol=config.TOL, reg_covar=config.REG_COVAR, seed=config.SEED)
    history = np.array(scratch["ll_history"])
    return {
        "converged": bool(model.converged_),
        "n_iter": int(model.n_iter_),
        "mean_ll": float(model.score(Z_train)),
        "min_eig": float(min(np.linalg.eigvalsh(S).min() for S in model.covariances_)),
        "min_pi": float(model.weights_.min()),
        "strict_n_iter": int(strict.n_iter_),
        "strict_mean_ll": float(strict.score(Z_train)),
        "ll_history": history,                                   # EM tự cài, cùng cấu hình
        "ll_monotone": bool(np.all(np.diff(history) >= -1e-10)),
        "scratch_mean_ll": float(scratch["mean_ll"]),
    }

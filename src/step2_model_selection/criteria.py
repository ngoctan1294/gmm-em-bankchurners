"""2B · Các tiêu chí theo k (Σ = full)."""
import config


def cv_loglik(X_train_raw, k, cov_type, n_init):
    """5-fold CV log-likelihood; scaler fit lại trong TỪNG fold."""
    raise NotImplementedError


def icl_map(model, Z):
    """ICL = BIC − 2·Σ ln max γ."""
    raise NotImplementedError


def assignment_certainty(model, Z):
    """Uncertainty, P10 xác suất gán, tỷ lệ gán < 0,8, quy mô nhóm nhỏ nhất."""
    raise NotImplementedError


def criteria_table(X_train, Z_train, n_init):
    """Bảng đủ cột: BIC, ΔBIC (so với k trước và so với min), AIC, ICL, CV, Uncertainty, P10, Silhouette."""
    raise NotImplementedError

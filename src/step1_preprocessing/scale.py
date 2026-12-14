"""Chuẩn hóa Z-score và đối chứng trước/sau."""
import config


def standardize(X_train, X_test):
    """Fit StandardScaler CHỈ trên Train, transform cả hai."""
    raise NotImplementedError


def zscore_contrast(X_train, n_init):
    """ARI(GMM thô, GMM Z) và ARI(K-Means thô, K-Means Z). Slide 22; kỳ vọng ≈ 0,97 và ≈ 0,50."""
    raise NotImplementedError

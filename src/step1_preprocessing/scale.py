"""Chuẩn hóa Z-score (chỉ học trên Train) và đối chứng trước/sau chuẩn hóa."""
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from src.shared.models import make_gmm, make_kmeans


def standardize(X_train, X_test):
    """Fit StandardScaler CHỈ trên Train (z = (x − μ)/σ, σ chia N), transform cả hai.

    Trả về (scaler, Z_train, Z_test). Test sau chuẩn hóa không có mean đúng bằng 0: dấu hiệu không rò rỉ.
    """
    scaler = StandardScaler().fit(X_train)
    return scaler, scaler.transform(X_train), scaler.transform(X_test)


def zscore_contrast(X_train, n_init, k=4):
    """Đối chứng trước/sau Z-score (Checklist #6): ARI giữa nhãn trên dữ liệu thô và trên dữ liệu chuẩn hóa.

    GMM 'full' gần như bất biến với phép co giãn tuyến tính (kỳ vọng ARI ≈ 0,97; chưa bằng 1 vì tol=1e-3
    dừng sớm). K-Means dùng khoảng cách Euclid nên bị biến Amt lấn át (kỳ vọng ARI ≈ 0,50).
    """
    Z = StandardScaler().fit_transform(X_train)
    gmm_raw = make_gmm(k, n_init=n_init).fit(X_train).predict(X_train)
    gmm_z = make_gmm(k, n_init=n_init).fit(Z).predict(Z)
    km_raw = make_kmeans(k).fit_predict(X_train)
    km_z = make_kmeans(k).fit_predict(Z)
    return {"ari_gmm": float(adjusted_rand_score(gmm_raw, gmm_z)),
            "ari_kmeans": float(adjusted_rand_score(km_raw, km_z))}

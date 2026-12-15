"""B1 · Tiền xử lý: đọc dữ liệu, chia Train/Test, Z-score, EDA. Slide 3, 20–22.

Nhận từ ctx: n_init
Thêm vào ctx: df, X, X_train, X_test, idx_train, idx_test, scaler, Z_train, Z_test, churn, credit_limit, eda
"""
import pandas as pd

import config
from src.shared import style
from . import eda, figures, load, scale, split


def run(ctx, store):
    """Chạy B1: load → split → standardize → eda → zscore_contrast → figures.

    Args:
        ctx (dict): cần n_init.
        store (NumberStore): ghi data.*, split.*, scale.*, eda.*, zscore.*.

    Returns:
        dict: ctx thêm df, X, X_train, X_test, idx_train, idx_test, scaler, Z_train, Z_test,
        churn, credit_limit, eda.
    """
    data = load.load()
    X, churn = data["X"], data["churn"]
    store.put("data.n_total", len(X), slides=[3, 20])
    store.put("data.n_duplicates", data["n_duplicates"], slides=[20])
    store.put("data.churn_pct", 100 * churn.mean(), dec=2, slides=[3])

    idx_train, idx_test = split.split(X, churn)
    X_train, X_test = X[idx_train], X[idx_test]
    store.put("split.n_train", len(idx_train), slides=[20])
    store.put("split.n_test", len(idx_test), slides=[20])
    store.put("split.churn_test_pct", 100 * churn[idx_test].mean(), dec=2, slides=[20])

    scaler, Z_train, Z_test = scale.standardize(X_train, X_test)
    for j, name in enumerate(config.FEATURES):
        short = "ct" if j == 0 else "amt"
        store.put(f"scale.mean.{short}", scaler.mean_[j], dec=2, slides=[22])
        store.put(f"scale.std.{short}", scaler.scale_[j], dec=2, slides=[22])
        store.put(f"scale.test_mean.{short}", Z_test[:, j].mean(), dec=4, slides=[22])

    corr = eda.correlation(X_train)
    skews = eda.skewness(X_train)
    peaks = eda.kde_peaks(X_train)
    desc = eda.describe(X_train)
    store.put("eda.pearson", corr["pearson"], dec=4, slides=[21])
    store.put("eda.spearman", corr["spearman"], dec=4, slides=[21])
    store.put("eda.skew.ct", skews[config.FEATURES[0]], dec=2, slides=[21])
    store.put("eda.skew.amt", skews[config.FEATURES[1]], dec=2, slides=[21])
    amt_peaks = peaks[config.FEATURES[1]]["peaks"]
    store.put("eda.kde.n_peaks_amt", len(amt_peaks), slides=[21])
    for i, x in enumerate(amt_peaks, 1):
        store.put(f"eda.kde.peak{i}_amt", x, dec=0, slides=[21])

    contrast = scale.zscore_contrast(X_train, ctx["n_init"])
    store.put("zscore.ari_gmm", contrast["ari_gmm"], dec=3, slides=[22])
    store.put("zscore.ari_kmeans", contrast["ari_kmeans"], dec=3, slides=[22])

    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(desc).T.to_csv(config.TABLE_DIR / "describe_train.csv", encoding="utf-8-sig")

    style.setup()
    figures.plot_eda(X_train, corr, skews)
    figures.plot_kde(peaks)
    figures.plot_zscore(X_train, Z_train)

    ctx.update(df=data["df"], X=X, X_train=X_train, X_test=X_test, idx_train=idx_train, idx_test=idx_test,
               scaler=scaler, Z_train=Z_train, Z_test=Z_test, churn=churn, credit_limit=data["credit_limit"],
               eda={"corr": corr, "skew": skews, "peaks": peaks, "describe": desc, "zscore": contrast})
    return ctx

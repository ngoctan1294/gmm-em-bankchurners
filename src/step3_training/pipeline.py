"""B3 · Refit mô hình chốt (k=4, full) trên toàn bộ Train, chẩn đoán EM. Slide 15, 25, B8.

Nhận từ ctx: X, X_train, Z_train, scaler, n_init
Thêm vào ctx: model, order, labels_train, diagnostics
"""
import config
from src.shared import style
from . import diagnostics, figures, fit, ninit_check


def run(ctx, store):
    """Chạy B3: fit → diagnostics → ninit_check → figures.

    Args:
        ctx (dict): cần X, X_train, Z_train, scaler, n_init.
        store (NumberStore): ghi model.*, diag.*, ninit.*.

    Returns:
        dict: ctx thêm model, order, labels_train, diagnostics.
    """
    X, X_train, Z_train, scaler, n_init = ctx["X"], ctx["X_train"], ctx["Z_train"], ctx["scaler"], ctx["n_init"]
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)

    model, order = fit.fit_final(Z_train, scaler, n_init)
    params = fit.params_table(model, scaler)
    params.to_csv(config.TABLE_DIR / "params_k4.csv", index=False, encoding="utf-8-sig")
    for r in params.itertuples():
        c = r.cluster
        store.put(f"model.pi.c{c}", r.pi, dec=4, slides=[25])
        store.put(f"model.mean_ct.c{c}", r.mu_ct, slides=[25])
        store.put(f"model.mean_amt.c{c}", r.mu_amt, slides=[25])
        store.put(f"model.corr.c{c}", r.corr, dec=3, slides=[25])
    labels = model.predict(Z_train)

    diag = diagnostics.diagnostics(model, Z_train, n_init)
    store.put("diag.converged", str(diag["converged"]), slides=[15])
    store.put("diag.n_iter", diag["n_iter"], slides=[15])
    store.put("diag.mean_ll", diag["mean_ll"], dec=4, slides=[15, 25])
    store.put("diag.min_eig", diag["min_eig"], dec=4, slides=[15])
    store.put("diag.min_pi", diag["min_pi"], dec=4, slides=[15])
    store.put("diag.strict_n_iter", diag["strict_n_iter"], slides=[15])
    store.put("diag.strict_mean_ll", diag["strict_mean_ll"], dec=4, slides=[15])
    store.put("diag.ll_monotone", str(diag["ll_monotone"]), slides=[15])

    dbl = ninit_check.double_check(Z_train, n_init)
    store.put("ninit.double_ll_gap", dbl["ll_gap"], dec=6, slides=["B8"])
    store.put("ninit.double_ari", dbl["ari"], dec=3, slides=["B8"])
    stuck, icl = ninit_check.stuck_evidence(X)
    stuck.to_csv(config.TABLE_DIR / "ninit_evidence.csv", index=False, encoding="utf-8-sig")
    store.put("ninit.stuck_small", int(stuck["stuck_small"].sum()), slides=["B8"])
    store.put("ninit.stuck_big", int(stuck["stuck_big"].sum()), slides=["B8"])
    for n, by_k in icl.items():
        store.put(f"ninit.icl_pick.n{n}", min(by_k, key=by_k.get), slides=["B8"])

    style.setup()
    figures.plot_clusters(model, scaler, X_train, labels)

    ctx.update(model=model, order=order, labels_train=labels, diagnostics=diag)
    return ctx

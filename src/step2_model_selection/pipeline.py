"""B2 · Chọn mô hình: lưới Σ × k (2A) và bảng tiêu chí → k (2B). Chỉ dùng Train. Slide 17, 24, B4.

Nhận từ ctx: X_train, Z_train, n_init
Thêm vào ctx: grid, cv_cov, criteria, k_choice
"""
import config
from src.shared import style
from . import criteria, figures, grid, pick_k


def run(ctx, store):
    """Chạy B2: grid → cv_by_cov → criteria → pick_k → figures.

    Args:
        ctx (dict): cần X_train, Z_train, n_init.
        store (NumberStore): ghi bic.*, grid.*, cv.*, aic.*, icl.*, dbic.*, cert.*, pick.*.

    Returns:
        dict: ctx thêm grid, cv_cov, criteria, k_choice.
    """
    X_train, Z_train, n_init = ctx["X_train"], ctx["Z_train"], ctx["n_init"]
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)

    # 2A · lưới Σ × k
    g = grid.grid_bic(Z_train, n_init)
    g.to_csv(config.TABLE_DIR / "bic_grid_32.csv", index=False, encoding="utf-8-sig")
    for r in g.itertuples():
        store.put(f"bic.{r.cov}.k{r.k}", r.bic, slides=["B4"] + ([24] if r.cov == "full" else []))
    best = g.loc[g["bic"].idxmin()]
    store.put("grid.best_cov", best["cov"], slides=[24])
    store.put("grid.best_k", int(best["k"]), slides=[24])
    store.put("grid.n_not_converged", int((~g["converged"]).sum()), slides=["B4"])

    cv_cov = grid.cv_by_cov(X_train, config.K_CHOSEN, n_init)
    for cov, (mean, _) in cv_cov.items():
        if cov != "full":                                   # full k=K_CHOSEN ghi ở bảng tiêu chí bên dưới
            store.put(f"cv.{cov}.k{config.K_CHOSEN}", mean, dec=4, slides=[24])

    # 2B · bảng tiêu chí theo k (full)
    crit = criteria.criteria_table(X_train, Z_train, n_init)
    crit.to_csv(config.TABLE_DIR / "criteria_k.csv", index=False, encoding="utf-8-sig")
    for r in crit.itertuples():
        k = r.k
        store.put(f"aic.full.k{k}", r.aic, slides=[24])
        store.put(f"icl.full.k{k}", r.icl, slides=[17, 24])
        store.put(f"cv.full.k{k}", r.cv_mean, dec=4, slides=[24])
        store.put(f"cv_std.full.k{k}", r.cv_std, dec=4, slides=[24])
        store.put(f"dbic.min.k{k}", r.dbic_min, slides=[24])
        if k >= 2:
            store.put(f"dbic.prev.k{k}", r.dbic_prev, slides=[24])
            store.put(f"dbic.prev_pct.k{k}", r.dbic_prev_pct, slides=[24])
            store.put(f"cert.uncertainty.k{k}", r.uncertainty, dec=4, slides=[24])
            store.put(f"cert.p10.k{k}", r.p10, dec=4, slides=[24])
            store.put(f"cert.pct_below_08.k{k}", r.pct_below_08, dec=2, slides=[24])
            store.put(f"cert.min_size.k{k}", r.min_cluster_size, slides=[24])

    k_choice = pick_k.pick_k(crit)
    for name, k in k_choice.items():
        store.put(f"pick.{name}", k, slides=[24])

    style.setup()
    figures.plot_bic_grid(g)
    figures.plot_dbic(crit, config.K_CHOSEN)
    figures.plot_bic_vs_icl(crit)

    ctx.update(grid=g, cv_cov=cv_cov, criteria=crit, k_choice=k_choice)
    return ctx

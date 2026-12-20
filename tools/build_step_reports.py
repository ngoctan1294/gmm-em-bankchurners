"""Build self-contained provenance-aware Step 1/2/3 HTML reports and ZIP bundle from a run directory."""

import base64
import html
import inspect
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.shared.numbers import NumberStore
from src.step1_preprocessing import load, pipeline as b1_pipeline, scale
from src.step2_model_selection import criteria, grid, pick_k


CSS = """
body{font:15px/1.55 Arial,sans-serif;color:#18212b;background:#fff;max-width:1180px;margin:32px auto;padding:0 24px}
h1,h2,h3{color:#173c5a;line-height:1.25}h1{border-bottom:3px solid #3576a8;padding-bottom:12px}
p{max-width:1000px}.lead{font-size:17px;color:#34495e}.note{background:#f1f6fa;padding:12px 16px;border-left:4px solid #3576a8}
table{border-collapse:collapse;width:100%;margin:14px 0 24px;font-size:13px;display:block;overflow-x:auto}
th,td{border:1px solid #d7e0e8;padding:7px 9px;text-align:left;vertical-align:top}th{background:#eaf1f6;position:sticky;top:0}
tr:nth-child(even){background:#fafcfd}code,pre{font-family:Consolas,monospace}pre{background:#f6f8fa;padding:14px;overflow:auto;border:1px solid #e1e7ec}
figure{margin:20px 0 28px}figure img{max-width:100%;height:auto;border:1px solid #d7e0e8}figcaption{color:#506170;font-size:13px;margin-top:6px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px}.small{color:#566574;font-size:13px}
"""


def _number(value, decimals=4):
    if pd.isna(value):
        return "NA"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}".replace(",", ".")
    text = f"{float(value):,.{decimals}f}"
    return text.replace(",", "~").replace(".", ",").replace("~", ".")


def _table(frame, columns=None, decimals=4):
    shown = frame if columns is None else frame.loc[:, columns]
    return shown.to_html(index=False, escape=True, border=0, classes="data",
                         na_rep="NA", float_format=lambda value: _number(value, decimals))


def _source(functions):
    return "\n\n".join(inspect.getsource(function) for function in functions)


def _image(path, caption, *, embed=True):
    """Nhúng ảnh dưới dạng base64 data URI (tự chứa hoàn toàn) hoặc đường dẫn tương đối."""
    path = Path(path)
    if not path.is_file():
        return ""
    if embed:
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        src = f"data:image/png;base64,{encoded}"
    else:
        src = html.escape(path.relative_to(config.output_paths().root).as_posix())
    return (
        f'<figure><img src="{src}" alt="{html.escape(caption)}">'
        f'<figcaption>{html.escape(caption)}</figcaption></figure>'
    )


def _write(path, title, body):
    page = ("<!doctype html><html lang='vi'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>"
            f"{body}</body></html>")
    Path(path).write_text(page, encoding="utf-8")


def build_step1(root, ctx, metadata, *, embed_images=True):
    """Build self-contained B1 HTML report and NumberStore projection from current B1 artifacts."""
    root = Path(root)
    tables = root / "tables"
    figures = root / "figures"
    quality = pd.read_csv(tables / "data_quality.csv").set_index("metric")["value"]
    split = pd.read_csv(tables / "split_summary.csv").iloc[0]
    schema = pd.read_csv(tables / "data_schema.csv")
    eda_table = pd.read_csv(tables / "train_eda.csv")
    correlations = pd.read_csv(tables / "correlation.csv")
    scaler_stats = pd.read_csv(tables / "preprocessing_scale_stats.csv")
    interpretation = pd.read_csv(tables / "correlation_interpretation.csv").iloc[0, 0]
    rows = [
        ("Số dòng", int(quality["n_rows"]), "Khách hàng được đọc; không bỏ dòng", "CSV gốc"),
        ("Số cột", int(quality["n_columns"]), "Cột trong CSV", "CSV gốc"),
        ("Missing", int(quality["missing_cells"]), "Tổng ô thiếu", "df.isna().sum()"),
        ("Ô số không hữu hạn", int(quality["nonfinite_numeric_cells"]), "Inf/−Inf ở cột số", "Kiểm tra numeric columns"),
        ("Dòng trùng hoàn toàn", int(quality["duplicate_complete_rows"]), "Phép đếm giữ CLIENTNUM", "df.duplicated()"),
        ("Dòng trùng bỏ CLIENTNUM", int(quality["duplicate_rows_ignoring_CLIENTNUM"]), "Phép đếm sau khi bỏ cột ID khỏi khóa", "df.drop(columns=['CLIENTNUM']).duplicated()"),
        ("CLIENTNUM trùng", int(quality["duplicate_CLIENTNUM_rows"]), "ID trùng ở các dòng sau lần xuất hiện đầu", "CLIENTNUM.duplicated()"),
        ("Train/Test", f"{int(split['n_train'])} / {int(split['n_test'])}", "Chia positional, disjoint và bao phủ đủ dữ liệu", f"test_size={split['test_size']}; seed={int(split['seed'])}; shuffle=True; stratify=None"),
        ("Feature mô hình", ", ".join(config.FEATURES), "Giữ đúng thứ tự trong config", "Chỉ hai cột FEATURES"),
        ("Scaler chuyển B2", config.SCALER_CHOSEN, "Quyết định đã duyệt; các scaler khác là so sánh", "Fit Train; Test chỉ transform"),
        ("Churn rate Train", float(split["train_churn_rate_descriptive"]), "Mô tả, không dùng chọn split/model", "mean(churn[idx_train])"),
    ]
    summary = pd.DataFrame(rows, columns=["Mục", "Giá trị", "Ý nghĩa", "Cách tính"])
    projection = NumberStore(official=False)
    projection.put("b1.n_rows", int(quality["n_rows"]), dec=0)
    projection.put("b1.n_columns", int(quality["n_columns"]), dec=0)
    projection.put("b1.n_train", int(split["n_train"]), dec=0)
    projection.put("b1.n_test", int(split["n_test"]), dec=0)
    projection.put("b1.train_churn_rate_descriptive", float(split["train_churn_rate_descriptive"]), dec=4)
    projection.put("b1.pearson", float(ctx["eda"]["correlation"]["pearson"].iloc[0, 1]), dec=6)
    projection.put("b1.spearman", float(ctx["eda"]["correlation"]["spearman"].iloc[0, 1]), dec=6)
    projection.save(root / "step1_numbers.json")

    methods = pd.DataFrame([
        ("Raw", "x", "Giữ đơn vị gốc; baseline"),
        ("StandardScaler", "(x − μ_train) / σ_train", "σ dùng ddof=0; hữu ích khi feature khác đơn vị, không biến dữ liệu thành Gaussian"),
        ("MinMaxScaler", "(x − min_train) / (max_train − min_train)", "Train vào [0,1]; Test có thể ra ngoài khoảng"),
        ("RobustScaler", "(x − median_train) / IQR_train", "Ít nhạy với cực trị ở bước ước lượng vị trí/độ rộng; không loại outlier"),
    ], columns=["Phép biến đổi", "Công thức", "Ý nghĩa / giới hạn"])

    extra_figs = []
    for fname, cap in (
        ("s22_before_after_equal_scale.png", "Trước & Sau Z-score với cùng tỉ lệ hai trục (aspect='equal')."),
        ("s22_before_after_distributions.png", "Phân phối histogram Freedman–Diaconis và scatter Trước & Sau StandardScaler."),
        ("s21_kde_peaks_raw.png", "Mật độ biên KDE Scott × 1 và peak prominence 5% (đơn vị gốc; chỉ quan sát ở B1, không quyết định K)."),
        ("s22_kde_peaks_standardized.png", "Mật độ biên KDE Scott × 1 và peak prominence 5% (sau Z-score; bảo toàn số peak và hình thái)."),
    ):
        fig_path = figures / fname
        if fig_path.is_file():
            extra_figs.append(_image(fig_path, cap, embed=embed_images))

    body = [
        "<h1>Step 1 · Data Preprocessing &amp; EDA</h1>",
        f"<p class='lead'>Run <code>{html.escape(metadata['run_id'])}</code> · mode diagnostic · dữ liệu BankChurners · báo cáo HTML tự chứa từ lượt chạy hiện tại.</p>",
        "<div class='note'><b>Data contract:</b> X gồm Total_Trans_Ct và Total_Trans_Amt theo thứ tự config. Attrition_Flag và Credit_Limit giữ riêng để hậu kiểm; không vào ma trận feature. Không drop dòng hoặc outlier.</div>",
        "<h2>Tóm tắt kiểm tra và split</h2>", _table(summary, decimals=6),
        "<h2>Schema dữ liệu</h2>", _table(schema),
        "<h2>EDA trên X_train ở đơn vị gốc</h2>",
        _image(figures / "s21_eda.png", "Histogram Freedman–Diaconis từng feature và scatter trên Train, ở đơn vị gốc.", embed=embed_images),
        "<h3>Thống kê mô tả</h3>", _table(eda_table),
        "<h3>Pearson và Spearman</h3>", _table(correlations),
        f"<p class='note'>{html.escape(str(interpretation))}</p>",
        "<h3>Skewness</h3><p>Adjusted Fisher–Pearson skewness dùng scipy.stats.skew(bias=False). Dấu dương biểu thị đuôi phải dài hơn; thống kê này chỉ mô tả bất đối xứng phân phối.</p>",
        "<h2>So sánh thang đo</h2>", _table(methods),
        _image(figures / "s22_preprocessing.png", "Cùng các quan sát Train trong Raw và ba hệ tọa độ sau preprocessing; mỗi panel dùng hệ trục riêng.", embed=embed_images),
        _table(scaler_stats),
        "<p>StandardScaler được giữ làm scaler đã duyệt. Nó giúp khoảng cách Euclid không bị feature có đơn vị lớn hơn lấn át; không làm dữ liệu thành Gaussian. BIC/AIC/log-likelihood giữa các hệ đo khác nhau không được so trực tiếp nếu chưa hiệu chỉnh Jacobian.</p>",
    ]
    if extra_figs:
        body.extend(["<h2>Trực quan hóa Trước/Sau StandardScaler &amp; Mật độ biên KDE</h2>", *extra_figs])
    body.extend([
        "<h2>Sanity check và output chuyển sang Step 2</h2>",
        "<p>Pipeline kiểm tra shape/dtype, thứ tự cột, finite, alignment giữa X/churn/Credit_Limit, split disjoint/coverage/reproducibility. Assertion chỉ bảo vệ contract dữ liệu trước khi fit mô hình.</p>",
        f"<p>Checkpoint Train: <code>{html.escape(str(Path(ctx['b1_artifacts']['checkpoint']['train']).relative_to(root)))}</code>. B2 nhận X_train và Z_train; Test chỉ transform bằng StandardScaler đã fit Train.</p>",
        "<h2>Source code thực thi</h2>", f"<pre><code>{html.escape(_source([load.audit_data, b1_pipeline._sanity_checks, scale.standardize]))}</code></pre>",
        f"<p class='small'>Dataset SHA-256: <code>{html.escape(metadata['dataset']['sha256'])}</code>. Split seed: {config.SEED}; package versions và snapshot đầy đủ trong <a href='run_metadata.json'>run_metadata.json</a>.</p>",
    ])
    out_path = root / "report_step1.html"
    _write(out_path, "Step 1 · Data Preprocessing & EDA", "\n".join(map(str, body)))
    return out_path


def build_step2(root, ctx, metadata, *, embed_images=True):
    """Build self-contained B2 HTML with all 40 candidate rows and 5-fold CV."""
    root = Path(root)
    tables, figures = root / "tables", root / "figures"
    grid_table = pd.read_csv(tables / "grid_bic.csv")
    criteria_table = pd.read_csv(tables / "criteria_table.csv")
    cv_folds = pd.read_csv(tables / "cv_folds.csv")
    winners = pd.read_csv(tables / "criteria_winners.csv")
    number_store = NumberStore(official=False)
    for _, row in criteria_table.iterrows():
        key_prefix = f"b2.{row['covariance_type']}.k{int(row['K'])}"
        for field, decimals in (("bic", 8), ("aic", 8), ("icl_map", 8),
                                ("cv_mean_ll", 10), ("cv_std_ll", 10),
                                ("mean_uncertainty", 10), ("p10_max_gamma", 10),
                                ("border_ratio", 10), ("min_cluster_count", 0)):
            value = row[field]
            if pd.isna(value):
                number_store.put(f"{key_prefix}.{field}", None, dec=decimals,
                                 reason="Metric NA theo định nghĩa hoặc candidate/fold không hợp lệ")
            else:
                number_store.put(f"{key_prefix}.{field}", int(value) if field == "min_cluster_count" else float(value), dec=decimals)
    number_store.save(root / "step2_numbers.json")

    proposal = ctx["k_choice"]["proposal"]
    state = pd.DataFrame([
        ("K đã duyệt trong config", config.K_CHOSEN, "Giữ nguyên quyết định trước run"),
        ("Covariance đã duyệt", config.COV_CHOSEN, "Giữ nguyên quyết định trước run"),
        ("Proposal từ run hiện tại", f"K={proposal['k']}; covariance={proposal['covariance_type']}", proposal["status"]),
        ("Phạm vi CV", f"{len(cv_folds)} folds · {cv_folds[['K','covariance_type']].drop_duplicates().shape[0]} candidates", "KFold 5; cùng folds; scaler fit riêng fold-train"),
        ("N_INIT / seed", f"{config.N_INIT} / {config.SEED}", "Config live; không chọn theo Test"),
    ], columns=["Mục", "Giá trị", "Trạng thái / ý nghĩa"])
    requested_columns = [
        "K", "covariance_type", "p_weights", "p_means", "p_covariances", "p_total",
        "log_likelihood", "mean_log_likelihood", "bic", "delta_bic_prev", "delta_bic_percent",
        "bic_minus_min", "aic", "icl_map", "cv_mean_ll", "cv_std_ll", "mean_uncertainty",
        "p10_max_gamma", "border_ratio", "min_cluster_count", "converged", "n_iter",
        "cv_valid", "valid", "reason",
    ]
    requested_columns = [column for column in requested_columns if column in criteria_table]
    glossary = pd.DataFrame([
        ("p_weights", "Số tham số weights", "K−1", "tham số"),
        ("p_means", "Số tham số means", "K·D", "tham số"),
        ("p_covariances", "Số tham số covariance", "full: K·D(D+1)/2; tied: D(D+1)/2; diag: K·D; spherical: K", "tham số"),
        ("log_likelihood", "Total log-likelihood", "Σᵢ log p(xᵢ); model.score(Z)·N", "log-density tổng"),
        ("mean_log_likelihood", "Mean log-likelihood", "model.score(Z)=ℓ/N", "log-density / mẫu"),
        ("BIC", "Bayesian Information Criterion", "−2ℓ+p ln(N)", "đơn vị tiêu chí; nhỏ hơn tốt hơn"),
        ("ΔBIC", "BIC improvement", "BIC(K−1)−BIC(K), chỉ cùng covariance", "đơn vị BIC; dương là cải thiện"),
        ("ΔBIC%", "Tỷ lệ thay đổi BIC", "100·ΔBIC/BIC(K−1); NA nếu K=1 hoặc mẫu số 0", "%"),
        ("AIC", "Akaike Information Criterion", "−2ℓ+2p", "đơn vị tiêu chí; nhỏ hơn tốt hơn"),
        ("ICL-MAP", "ICL theo gán MAP", "BIC−2Σᵢlog(maxₖ γᵢₖ); không phải entropy-ICL", "đơn vị tiêu chí; nhỏ hơn tốt hơn"),
        ("CV mean / SD", "Mean validation log-likelihood / sample SD", "Trung bình đều 5 fold; SD ddof=1, không phải SE", "log-density / mẫu; mean lớn hơn tốt hơn"),
        ("Mean uncertainty", "Độ bất định trung bình", "mean(1−maxₖ γᵢₖ)", "0–1; nhỏ hơn thường rõ hơn; K=1 quy ước 0, không phải bằng chứng phân khúc"),
        ("P10 max responsibility", "Phân vị thứ 10 của max posterior", "quantile₀.₁(maxₖ γᵢₖ)", "0–1; lớn hơn nghĩa là đuôi assignment chắc hơn"),
        ("Border ratio", "Tỷ lệ vùng biên", f"mean(maxₖ γᵢₖ < {config.BORDER_THRESHOLD})", "tỷ lệ; nhỏ hơn nghĩa là ít điểm biên hơn"),
        ("Min cluster size", "Kích thước cụm MAP nhỏ nhất", "min(counts, minlength=K), có tính cụm rỗng", "mẫu; lớn hơn tránh cụm rất nhỏ"),
    ], columns=["Cột", "Tên đầy đủ", "Công thức/cách tính", "Đơn vị / chiều tốt hơn / giới hạn"])

    body = [
        "<h1>Step 2 · GMM Model Selection</h1>",
        f"<p class='lead'>Run <code>{html.escape(metadata['run_id'])}</code> · mode diagnostic · chỉ dùng Train; báo cáo HTML tự chứa.</p>",
        f"<div class='note'><b>Approved config:</b> K={config.K_CHOSEN} / {config.COV_CHOSEN} đã được duyệt trước run và vẫn giữ nguyên. Proposal hiện tại là kết quả mới cần review, không tự ghi đè config.</div>",
        "<h2>Phạm vi và trạng thái</h2>", _table(state),
        "<h2>Ứng viên tốt nhất theo từng tiêu chí</h2>", _table(winners),
        f"<p>Proposal từ run: <b>{html.escape(str(proposal))}</b>. Các metric được xem riêng, không cộng trọng số; không dùng Test, churn, Silhouette hoặc quy tắc 1-SE.</p>",
        "<h2>Grid BIC/AIC · 40 candidates</h2>",
        _image(figures / "s24_bic_grid.png", "BIC theo K cho từng covariance; đánh dấu minimum quan sát trong grid.", embed=embed_images),
        _table(grid_table),
        "<h2>Bảng tiêu chí hợp nhất</h2>", _table(criteria_table, requested_columns, decimals=8),
        "<h3>Chú giải cột</h3>", _table(glossary),
        "<div class='grid'>"
        + _image(figures / "s24_delta_bic.png", "ΔBIC(K)=BIC(K−1)−BIC(K), so riêng trong từng covariance.", embed=embed_images)
        + _image(figures / "s17_bic_vs_icl.png", "BIC và ICL-MAP, hai panel thang riêng; dấu sao là minimum thực tế.", embed=embed_images)
        + "</div>",
        "<div class='grid'>"
        + _image(figures / "sB4_selection_metrics.png", "AIC, CV mean log-likelihood ± sample SD (ddof=1) và mean uncertainty (K ≥ 2).", embed=embed_images)
        + _image(figures / "s18_cov_types.png", "Schematic covariance geometry; không phải fit trên dữ liệu BankChurners.", embed=embed_images)
        + "</div>",
        "<h2>Cross-validation</h2><p>KFold(n_splits=5, shuffle=True, random_state=42) chỉ trên Train. Cùng fold indices cho 40 candidates. Scaler fit riêng trên fold-train, transform validation. SD là sample SD giữa folds (ddof=1), không phải SE.</p>",
        _table(cv_folds, ["K", "covariance_type", "fold", "n_train", "n_validation", "mean_log_likelihood", "converged", "n_iter", "valid", "warnings", "reason"], decimals=10),
        "<h2>Code cốt lõi trích từ source</h2>",
        f"<pre><code>{html.escape(_source([grid.count_params, criteria.cv_loglik, criteria.assignment_certainty, pick_k.pick_k]))}</code></pre>",
        "<p class='small'>Config snapshot, dataset hash, package versions và runtime nằm trong <a href='run_metadata.json'>run_metadata.json</a>.</p>",
    ]
    fitted_specs = (
        ("s24_fitted_gmm_k_grid_full.png", "GMM covariance full fitted trên Train qua K (Standardized Space, aspect=equal)."),
        ("s24_fitted_gmm_k_grid_full_original.png", "GMM covariance full fitted trên Train qua K (Original Space, S @ cov @ S, ellipse 2σ tham số)."),
        (f"s18_fitted_covariance_k{config.K_CHOSEN}.png", f"Các covariance fitted trên cùng Train tại K={config.K_CHOSEN} (Standardized Space, aspect=equal)."),
        (f"s18_fitted_covariance_k{config.K_CHOSEN}_original.png", f"Các covariance fitted trên cùng Train tại K={config.K_CHOSEN} (Original Space, ellipse 2σ tham số)."),
    )
    fitted_images = [
        _image(figures / fname, cap, embed=embed_images)
        for fname, cap in fitted_specs
        if (figures / fname).is_file()
    ]
    if fitted_images:
        body.extend(["<h2>Fitted GMM · hình minh họa trên Train (tái dùng cache)</h2>", *fitted_images])
    out_path = root / "report_step2.html"
    _write(out_path, "Step 2 · GMM Model Selection", "\n".join(map(str, body)))
    return out_path


def build_step3(root, ctx, metadata, *, embed_images=True):
    """Build self-contained B3 HTML report (4 degeneracy checks, tol sensitivity, trace & NumPy K=2)."""
    root = Path(root)
    tables, figures = root / "tables", root / "figures"
    summary = ctx["diagnostics"]["summary"]
    trace = ctx["diagnostics"]["trace"]
    tol_df = pd.read_csv(tables / "tol_sensitivity.csv")
    em_k2_ll = pd.read_csv(tables / "em_k2_ll_history.csv")
    em_k2_final = pd.read_csv(tables / "em_k2_final_parameters.csv")

    summary_df = pd.DataFrame([
        ("Số mẫu Train", summary["n_samples"]),
        ("K / Covariance", f"{summary['k']} / {summary['covariance_type']}"),
        ("N_INIT / Seed / Init", f"{summary['n_init']} / {summary['seed']} / {summary['init_params']}"),
        ("Converged / n_iter", f"{summary['converged']} / {summary['n_iter']} (max={summary['max_iter']})"),
        ("Actual mean LL (model.score)", summary["actual_mean_ll"]),
        ("sklearn lower_bound_ (tách riêng)", summary["lower_bound"]),
        ("Min weight / Weight sum", f"{summary['minimum_weight']:.6f} / {summary['weight_sum']:.10f}"),
        ("Min eigenvalue (SPD)", min(summary["minimum_eigenvalue_by_component"])),
        ("Min MAP cluster size", summary["minimum_map_cluster_size"]),
        ("Winning restart ID", f"{trace['restart_id']} (verified={trace['winning_restart_verified']})"),
        ("Warnings", "; ".join(ctx["diagnostics"]["warnings"]) or "None"),
    ], columns=["Hạng mục chẩn đoán B3", "Giá trị"])

    body = [
        "<h1>Step 3 · GMM–EM Training, Degeneracy Diagnostics &amp; Trace</h1>",
        f"<p class='lead'>Run <code>{html.escape(metadata['run_id'])}</code> · mode diagnostic · Train-only · báo cáo HTML tự chứa.</p>",
        "<div class='note'><b>Kỷ luật B3:</b> Không chạm tập Test, Attrition_Flag hay Credit_Limit; giữ N_INIT=20; tách bạch actual_mean_ll với sklearn lower_bound_; minh họa NumPy K=2 tách khỏi mô hình chính K=4.</div>",
        "<h2>Tổng hợp chẩn đoán mô hình chốt &amp; 4 tiêu chí chống suy biến</h2>",
        _table(summary_df, decimals=6),
        "<h2>Đối chứng độ nhạy tol (1e-3 vs 1e-6)</h2>",
        _table(tol_df, decimals=8),
        "<h2>Winning-Restart Trajectory (scikit-learn 1.10.0)</h2>",
        _image(figures / "s14_em_snapshots.png", "Snapshots Init/mốc EM/Final trên cùng trục và cùng 10 mẫu Train cố định.", embed=embed_images),
        "<div class='grid'>"
        + _image(figures / "s14_em_mean_trajectory.png", "Đường đi tâm thành phần từ Init đến Final theo thứ tự hiển thị cuối.", embed=embed_images)
        + _image(figures / "s14_em_ll_curve.png", "Actual mean LL (model.score) tách riêng khỏi sklearn lower_bound_.", embed=embed_images)
        + "</div>",
        "<h2>Biểu đồ phân cụm cuối trên Train</h2>",
        _image(figures / "s25_final_clusters.png", "Phân cụm cuối trên toàn Z_train (aspect='equal', ellipse 2σ, nhãn C1..CK theo order).", embed=embed_images),
        "<h2>Minh họa NumPy EM (K = 2) độc lập</h2>",
        _table(em_k2_ll, decimals=6),
        _table(em_k2_final, decimals=6),
    ]
    out_path = root / "report_step3.html"
    _write(out_path, "Step 3 · GMM–EM Training & Diagnostics", "\n".join(map(str, body)))
    return out_path


def bundle_outputs_zip(root, *, zip_name="gmm_em_artifacts_bundle.zip"):
    """Nén toàn bộ CSV, JSON, PNG và HTML trong thư mục output của run thành một tệp .zip."""
    root = Path(root)
    zip_path = root / zip_name
    allowed_suffixes = {".csv", ".json", ".png", ".html"}
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file() and path != zip_path and path.suffix.lower() in allowed_suffixes:
                archive.write(path, arcname=path.relative_to(root).as_posix())
    return zip_path


def build(root, ctx, metadata):
    """Generate self-contained Step-specific HTML reports from one run's outputs."""
    root = Path(root)
    reports = []
    if (root / "tables" / "data_quality.csv").is_file() and "b1_artifacts" in ctx:
        reports.append(build_step1(root, ctx, metadata))
    if (root / "tables" / "criteria_table.csv").is_file() and "b2_artifacts" in ctx:
        reports.append(build_step2(root, ctx, metadata))
    if (root / "tables" / "tol_sensitivity.csv").is_file() and "b3_artifacts" in ctx and "diagnostics" in ctx:
        reports.append(build_step3(root, ctx, metadata))
    return reports


if __name__ == "__main__":
    raise SystemExit("Import build(root, ctx, metadata) from the run harness; standalone mode needs a run context.")

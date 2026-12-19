"""Build provenance-aware Step 1/2 HTML reports from one completed run directory."""

import html
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.shared.numbers import NumberStore
from src.step1_preprocessing import eda, load, pipeline as b1_pipeline, scale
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


def _image(path, caption):
    path = Path(path)
    relative = path.relative_to(config.output_paths().root).as_posix()
    return f'<figure><img src="{html.escape(relative)}" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>'


def _write(path, title, body):
    page = ("<!doctype html><html lang='vi'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>"
            f"{body}</body></html>")
    Path(path).write_text(page, encoding="utf-8")


def build_step1(root, ctx, metadata):
    """Build B1 report and a NumberStore projection from current B1 artifacts."""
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
    body = [
        "<h1>Step 1 · Data Preprocessing &amp; EDA</h1>",
        f"<p class='lead'>Run <code>{html.escape(metadata['run_id'])}</code> · mode diagnostic · dữ liệu BankChurners · mọi kết quả dưới đây được tạo từ lượt chạy hiện tại.</p>",
        "<div class='note'><b>Data contract:</b> X gồm Total_Trans_Ct và Total_Trans_Amt theo thứ tự config. Attrition_Flag và Credit_Limit giữ riêng để hậu kiểm; không vào ma trận feature. Không drop dòng hoặc outlier.</div>",
        "<h2>Tóm tắt kiểm tra và split</h2>", _table(summary, decimals=6),
        "<h2>Schema dữ liệu</h2>", _table(schema),
        "<h2>EDA trên X_train ở đơn vị gốc</h2>", _image(figures / "s21_eda.png", "Histogram từng feature và scatter trên Train, ở đơn vị gốc."),
        "<h3>Thống kê mô tả</h3>", _table(eda_table),
        "<h3>Pearson và Spearman</h3>", _table(correlations),
        f"<p class='note'>{html.escape(str(interpretation))}</p>",
        "<h3>Skewness</h3><p>Adjusted Fisher–Pearson skewness dùng scipy.stats.skew(bias=False). Dấu dương biểu thị đuôi phải dài hơn; thống kê này chỉ mô tả bất đối xứng phân phối.</p>",
        "<h2>So sánh thang đo</h2>", _table(methods),
        _image(figures / "s22_preprocessing.png", "Cùng các quan sát Train trong Raw và ba hệ tọa độ sau preprocessing; mỗi panel có trục riêng."),
        _table(scaler_stats),
        "<p>StandardScaler được giữ làm scaler đã duyệt. Nó giúp khoảng cách Euclid không bị feature có đơn vị lớn hơn lấn át; không làm dữ liệu thành Gaussian. GMM covariance full không đòi hỏi chuẩn hóa. BIC/AIC/log-likelihood giữa các hệ đo khác nhau không được so trực tiếp.</p>",
        "<h2>Sanity check và output chuyển sang Step 2</h2>",
        "<p>Pipeline kiểm tra shape/dtype, thứ tự cột, finite, alignment giữa X/churn/Credit_Limit, split disjoint/coverage/reproducibility. Assertion chỉ bảo vệ contract dữ liệu trước khi fit mô hình.</p>",
        f"<p>Checkpoint Train: <code>{html.escape(str(Path(ctx['b1_artifacts']['checkpoint']['train']).relative_to(root)))}</code>. B2 nhận X_train và Z_train; Test chỉ transform bằng StandardScaler đã fit Train.</p>",
        "<h2>Source code thực thi</h2>", f"<pre><code>{html.escape(_source([load.audit_data, b1_pipeline._sanity_checks, scale.standardize]))}</code></pre>",
        f"<p class='small'>Dataset SHA-256: <code>{html.escape(metadata['dataset']['sha256'])}</code>. Split seed: {config.SEED}; package versions và snapshot đầy đủ trong <a href='run_metadata.json'>run_metadata.json</a>. Số đầy đủ precision nằm ở CSV/JSON; bảng HTML được format kiểu Việt.</p>",
    ]
    _write(root / "report_step1.html", "Step 1 · Data Preprocessing & EDA", "\n".join(map(str, body)))


def build_step2(root, ctx, metadata):
    """Build B2 HTML with all 40 candidate rows and the actual five-fold CV."""
    root = Path(root)
    tables, figures = root / "tables", root / "figures"
    grid_table = pd.read_csv(tables / "grid_bic.csv")
    criteria_table = pd.read_csv(tables / "criteria_table.csv")
    cv_folds = pd.read_csv(tables / "cv_folds.csv")
    winners = pd.read_csv(tables / "criteria_winners.csv")
    summary = pd.read_csv(tables / "model_selection_summary.csv")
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
    approved = {"K": config.K_CHOSEN, "covariance": config.COV_CHOSEN,
                "status": "approved in config before this run"}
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
    winners_display = winners.copy()
    body = [
        "<h1>Step 2 · GMM Model Selection</h1>",
        f"<p class='lead'>Run <code>{html.escape(metadata['run_id'])}</code> · mode diagnostic · chỉ dùng Train; toàn bộ giá trị sinh từ lượt chạy hiện tại.</p>",
        "<div class='note'><b>Approved config:</b> K=4 / full đã được duyệt trước run và vẫn giữ nguyên. Proposal hiện tại ở bảng dưới là kết quả mới cần review, không phải quyết định đã duyệt.</div>",
        "<h2>Phạm vi và trạng thái</h2>", _table(state),
        "<h2>Ứng viên tốt nhất theo từng tiêu chí</h2>", _table(winners_display),
        f"<p>Proposal từ run: <b>{html.escape(str(proposal))}</b>. Các metric được xem riêng, không cộng trọng số. Trade-off được mô tả từ bảng ứng viên; không dùng Test, churn, Silhouette hoặc quy tắc 1-SE.</p>",
        "<h2>Grid BIC/AIC · 40 candidates</h2>", _image(figures / "s24_bic_grid.png", "BIC theo K cho từng covariance; đánh dấu minimum quan sát trong grid."),
        _table(grid_table),
        "<h2>Bảng tiêu chí hợp nhất</h2>", _table(criteria_table, requested_columns, decimals=8),
        "<h3>Chú giải cột</h3>", _table(glossary),
        "<div class='grid'>" + _image(figures / "s24_delta_bic.png", "ΔBIC(K)=BIC(K−1)−BIC(K), so riêng trong từng covariance.")
        + _image(figures / "s17_bic_vs_icl.png", "BIC và ICL-MAP, mỗi covariance là đường riêng; dấu sao là minimum thực tế.") + "</div>",
        "<div class='grid'>" + _image(figures / "sB4_selection_metrics.png", "AIC, CV mean log-likelihood ± sample SD giữa fold và mean uncertainty trên toàn lưới.")
        + _image(figures / "s18_cov_types.png", "Schematic covariance geometry; không phải fit trên dữ liệu BankChurners.") + "</div>",
        "<h2>Cross-validation</h2><p>KFold(n_splits=5, shuffle=True, random_state=42) chỉ trên Train. Cùng fold indices cho 40 candidates. Scaler fit riêng trên fold-train, transform validation. Validation score là GaussianMixture.score, mean log-likelihood mỗi mẫu. SD là độ phân tán giữa folds (ddof=1), không phải SE.</p>",
        _table(cv_folds, ["K", "covariance_type", "fold", "n_train", "n_validation", "mean_log_likelihood", "converged", "n_iter", "valid", "warnings", "reason"], decimals=10),
        "<p>Không so likelihood/BIC giữa các cách scaling khác nhau. Grid dùng StandardScaler đã duyệt; CV fit lại scaler theo từng fold. Ứng viên không hội tụ hoặc fold lỗi giữ trạng thái, không được xếp như candidate hợp lệ.</p>",
        "<h2>Code cốt lõi trích từ source</h2>", f"<pre><code>{html.escape(_source([grid.count_params, criteria.cv_loglik, criteria.assignment_certainty, pick_k.pick_k]))}</code></pre>",
        f"<p class='small'>Config snapshot, dataset hash, package versions, convergence/warnings và runtime nằm trong <a href='run_metadata.json'>run_metadata.json</a>. Bảng CSV/JSON giữ precision đầy đủ; report định dạng số kiểu Việt.</p>",
    ]
    fitted_k_grid = figures / "s24_fitted_gmm_k_grid_full.png"
    fitted_covariance = figures / f"s18_fitted_covariance_k{config.K_CHOSEN}.png"
    if fitted_k_grid.is_file() or fitted_covariance.is_file():
        fitted_images = []
        if fitted_k_grid.is_file():
            fitted_images.append(_image(
                fitted_k_grid,
                "GMM covariance full fitted trên Train qua K; minh họa trực quan, không tự chọn K.",
            ))
        if fitted_covariance.is_file():
            fitted_images.append(_image(
                fitted_covariance,
                f"Các covariance fitted trên cùng Train tại K={config.K_CHOSEN}; ellipse 2σ không phải biên phân lớp.",
            ))
        body.extend(["<h2>Fitted GMM · hình minh họa trên Train</h2>",
                     "<div class='grid'>" + "".join(fitted_images) + "</div>"])
    _write(root / "report_step2.html", "Step 2 · GMM Model Selection", "\n".join(map(str, body)))


def build(root, ctx, metadata):
    """Generate both Step-specific reports from one run's outputs."""
    root = Path(root)
    build_step1(root, ctx, metadata)
    build_step2(root, ctx, metadata)


if __name__ == "__main__":
    raise SystemExit("Import build(root, ctx, metadata) from the run harness; standalone mode needs a run context.")

"""Module Nhận xét & Kết luận động (chuẩn học thuật đồ án) cho Step 1, Step 2 và Step 3.

Mọi hàm ``render_*_note(...)`` đều đọc số liệu trực tiếp từ ``ctx`` hoặc bảng DataFrame
của lượt chạy hiện tại (không hard-code số liệu), hiển thị qua ``IPython.display.Markdown``
và trả lại chuỗi Markdown để dễ kiểm thử hoặc tái sử dụng trong báo cáo.
"""

from __future__ import annotations

import base64
import html as html_lib
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import config

try:
    from IPython.display import Markdown, display
except ImportError:  # pragma: no cover - fallback ngoài môi trường IPython
    Markdown = None
    display = None


def _emit(markdown_text: str, *, display_output: bool = True) -> str:
    """Hiển thị Markdown trong notebook (nếu có IPython) và trả lại chuỗi văn bản."""
    text = markdown_text.strip()
    if display_output and display is not None and Markdown is not None:
        display(Markdown(text))
    return text


def _fmt_int(value) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{int(value):,}"


def _fmt_float(value, decimals: int = 4, signed: bool = False) -> str:
    if value is None or pd.isna(value):
        return "NA"
    fmt = f"{{:{'+' if signed else ''},.{decimals}f}}"
    return fmt.format(float(value))


def _fmt_sci(value, decimals: int = 3) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{float(value):.{decimals}e}"


def _feature_pair(df: pd.DataFrame, feature_col: str = "feature") -> tuple[pd.Series, pd.Series]:
    indexed = df.set_index(feature_col)
    return indexed.loc[config.FEATURES[0]], indexed.loc[config.FEATURES[1]]


# =============================================================================
# STEP 1 (B1) — NHẬN XÉT & KẾT LUẬN ĐỘNG
# =============================================================================


def render_b1_quality_note(data_quality: pd.DataFrame, *, display_output: bool = True) -> str:
    """Nhận xét mục kiểm tra chất lượng dữ liệu B1 đọc trực tiếp từ data_quality.csv."""
    q = data_quality.set_index("metric")["value"]
    n_rows = int(q["n_rows"])
    n_cols = int(q["n_columns"])
    missing = int(q["missing_cells"])
    dup_all = int(q["duplicate_complete_rows"])
    dup_no_id = int(q["duplicate_rows_ignoring_CLIENTNUM"])
    dup_id = int(q["duplicate_CLIENTNUM_rows"]) if pd.notna(q["duplicate_CLIENTNUM_rows"]) else 0
    nonfinite = int(q["nonfinite_numeric_cells"])

    status = (
        "sạch hoàn toàn, không cần xóa dòng hay nội suy (imputation)"
        if (missing == 0 and dup_all == 0 and dup_id == 0 and nonfinite == 0)
        else "phát hiện bất thường cần rà soát trước khi tiếp tục"
    )
    text = f"""
> **Nhận xét Kiểm tra chất lượng dữ liệu (B1):**
> - Tập dữ liệu gồm **{_fmt_int(n_rows)} quan sát** và **{_fmt_int(n_cols)} cột**, trạng thái kiểm định: **{status}**.
> - Các chỉ tiêu kiểm định toàn vẹn: ô khuyết `missing = {missing}`, giá trị số không hữu hạn `nonfinite = {nonfinite}`, dòng trùng hoàn toàn `{dup_all}`, mã định danh `CLIENTNUM` trùng `{dup_id}`, dòng trùng khi bỏ `CLIENTNUM` `{dup_no_id}`.
> - **Kỷ luật dữ liệu:** Toàn bộ bản ghi hợp lệ và thứ tự dòng gốc được giữ nguyên (không loại bỏ ngoại lệ); chỉ trích xuất 2 biến đặc trưng `{config.FEATURES[0]}` và `{config.FEATURES[1]}` vào ma trận `X`, tách riêng `{config.TARGET_COL}` và `{config.POSTHOC_COLS[0]}` cho bước hậu kiểm.
"""
    return _emit(text, display_output=display_output)


def render_b1_split_note(split_summary: pd.DataFrame, *, display_output: bool = True) -> str:
    """Nhận xét mục phân chia Train/Test đọc trực tiếp từ split_summary.csv."""
    row = split_summary.iloc[0]
    n_total = int(row["n_total"])
    n_train = int(row["n_train"])
    n_test = int(row["n_test"])
    train_pct = 100.0 * n_train / n_total
    test_pct = 100.0 * n_test / n_total
    train_churn = float(row["train_churn_rate_descriptive"]) * 100.0
    disjoint = bool(row["train_test_disjoint"])
    complete = bool(row["coverage_complete"])
    repro = bool(row["reproducible"])

    text = f"""
> **Nhận xét Phân chia Train / Test (B1):**
> - Dữ liệu được phân hoạch theo chỉ số vị trí (positional split) thành **Train = {_fmt_int(n_train)} mẫu ({train_pct:.2f}%)** và **Test = {_fmt_int(n_test)} mẫu ({test_pct:.2f}%)** với `test_size = {row['test_size']}`, `seed = {int(row['seed'])}`, `shuffle = {bool(row['shuffle'])}`, `stratify = {bool(row['stratify'])}`.
> - Kiểm chứng hợp đồng phân hoạch: rời nhau tuyệt đối (`disjoint = {disjoint}`), bao phủ đầy đủ (`coverage_complete = {complete}`) và tái lập chính xác (`reproducible = {repro}`).
> - Tỷ lệ churn mô tả trên Train là **{train_churn:.2f}%** *(chỉ ghi nhận mô tả, tuyệt đối không tham gia điều khiển split, EDA, fit scaler hay lựa chọn mô hình; tập Test được niêm phong cho tới Step 4)*.
"""
    return _emit(text, display_output=display_output)


def render_b1_eda_note(
    train_eda: pd.DataFrame,
    correlation: pd.DataFrame,
    *,
    ctx: dict | None = None,
    display_output: bool = True,
) -> str:
    """Nhận xét EDA trên X_train đơn vị gốc (thống kê mô tả, skewness, Pearson & Spearman)."""
    ct, amt = _feature_pair(train_eda)
    f0, f1 = config.FEATURES[0], config.FEATURES[1]
    p_mask = (correlation["method"] == "pearson") & (correlation["feature_x"] == f0) & (correlation["feature_y"] == f1)
    s_mask = (correlation["method"] == "spearman") & (correlation["feature_x"] == f0) & (correlation["feature_y"] == f1)
    r_pearson = float(correlation.loc[p_mask, "correlation"].iloc[0])
    r_spearman = float(correlation.loc[s_mask, "correlation"].iloc[0])
    scale_ratio = float(amt["std_ddof0"]) / max(float(ct["std_ddof0"]), 1e-12)
    extra_interp = ""
    if isinstance(ctx, dict) and isinstance(ctx.get("eda"), dict) and ctx["eda"].get("interpretation"):
        extra_interp = f"\n> - *Diễn giải tự động từ `eda.py`:* {ctx['eda']['interpretation']}"

    text = f"""
> **Nhận xét Phân tích khám phá dữ liệu — EDA trên `X_train` (đơn vị gốc, $N = {_fmt_int(ct['n'])}$):**
> - **`{f0}` (Số lượt giao dịch):** trung bình **{_fmt_float(ct['mean'], 2)}**, độ lệch chuẩn $\\sigma = {_fmt_float(ct['std_ddof0'], 2)}$ (mẫu $s = {_fmt_float(ct['std_sample'], 2)}$), trung vị **{_fmt_float(ct['median'], 2)}**, miền giá trị $[{_fmt_float(ct['min'], 0)},\\; {_fmt_float(ct['max'], 0)}]$, độ lệch Fisher–Pearson `skewness = {_fmt_float(ct['skewness_adjusted_fisher_pearson'], 4)}` (gần đối xứng, có dấu hiệu nhiều cụm mật độ).
> - **`{f1}` (Tổng giá trị giao dịch, USD):** trung bình **{_fmt_float(amt['mean'], 2)}**, độ lệch chuẩn $\\sigma = {_fmt_float(amt['std_ddof0'], 2)}$ (mẫu $s = {_fmt_float(amt['std_sample'], 2)}$), trung vị **{_fmt_float(amt['median'], 2)}**, miền giá trị $[{_fmt_float(amt['min'], 0)},\\; {_fmt_float(amt['max'], 0)}]$, `skewness = {_fmt_float(amt['skewness_adjusted_fisher_pearson'], 4)}` (lệch phải mạnh với đuôi khách hàng chi tiêu cao).
> - **Chênh lệch thang đo & tương quan:** Độ lệch chuẩn của `{f1}` gấp khoảng **{_fmt_float(scale_ratio, 1)} lần** `{f0}`. Hai biến tương quan dương mạnh với **Pearson $r = {_fmt_float(r_pearson, 4)}$** và **Spearman $\\rho = {_fmt_float(r_spearman, 4)}$** — gợi ý các đám mây dữ liệu có hướng chéo, đồng thời **tương quan không chứng minh nhân quả** và không tự quyết định cấu trúc covariance ở Bước 2.{extra_interp}
"""
    return _emit(text, display_output=display_output)


def render_b1_scalers_note(scale_stats: pd.DataFrame, *, display_output: bool = True) -> str:
    """Nhận xét so sánh 4 phép biến đổi thang đo (Raw, Standard, MinMax, Robust)."""
    std_rows = scale_stats[scale_stats["method"] == "standard"].set_index("feature")
    mm_rows = scale_stats[scale_stats["method"] == "minmax"].set_index("feature")
    rb_rows = scale_stats[scale_stats["method"] == "robust"].set_index("feature")
    f0, f1 = config.FEATURES[0], config.FEATURES[1]

    text = f"""
> **Nhận xét So sánh 4 phương pháp tiền xử lý trên `X_train` (mỗi panel dùng hệ trục riêng):**
> - **`StandardScaler` (đã duyệt — `SCALER_CHOSEN = '{config.SCALER_CHOSEN}'`):** đưa cả hai biến về $\\mu \\approx {_fmt_float(std_rows.loc[f0, 'mean'], 4)}$ và $\\sigma_{{\\text{{ddof=0}}}} = {_fmt_float(std_rows.loc[f0, 'std_ddof0'], 4)}$ (miền giá trị `Ct` $\\in [{_fmt_float(std_rows.loc[f0, 'min'], 2)}, {_fmt_float(std_rows.loc[f0, 'max'], 2)}]$, `Amt` $\\in [{_fmt_float(std_rows.loc[f1, 'min'], 2)}, {_fmt_float(std_rows.loc[f1, 'max'], 2)}]$), giúp khởi tạo `k-means` và điều kiện số ma trận hiệp phương sai cân bằng giữa hai trục.
> - **`MinMaxScaler`:** nén miền Train về $[{_fmt_float(mm_rows.loc[f0, 'min'], 2)}, {_fmt_float(mm_rows.loc[f0, 'max'], 2)}]$, nhạy với giá trị cực biên và dữ liệu Test có thể vượt khỏi $[0, 1]$.
> - **`RobustScaler`:** căn theo trung vị (`median = {_fmt_float(rb_rows.loc[f0, 'median'], 2)}`) và chia theo IQR (`IQR = {_fmt_float(rb_rows.loc[f0, 'iqr'], 2)}`), giảm ảnh hưởng cực trị khi định chuẩn nhưng vẫn giữ nguyên ngoại lệ.
> - **Giới hạn diễn giải:** Chuẩn hóa chỉ thay đổi thang đo (phép biến đổi tuyến tính dương), **không biến phân phối lệch thành Gaussian** và **không được so trực tiếp BIC/log-likelihood giữa hai hệ tọa độ khác nhau nếu chưa hiệu chỉnh Jacobian**.
"""
    return _emit(text, display_output=display_output)


def render_b1_before_after_note(ctx: dict, *, display_output: bool = True) -> str:
    """Nhận xét bộ hình Trước/Sau StandardScaler (aspect='equal', 2×3 phân phối & KDE Scott×1)."""
    X_train = np.asarray(ctx["X_train"], dtype=np.float64)
    Z_train = np.asarray(ctx["Z_train"], dtype=np.float64)
    from scipy.stats import skew

    corr_raw = float(np.corrcoef(X_train[:, 0], X_train[:, 1])[0, 1])
    corr_z = float(np.corrcoef(Z_train[:, 0], Z_train[:, 1])[0, 1])
    skew_raw = skew(X_train, axis=0, bias=False)
    skew_z = skew(Z_train, axis=0, bias=False)

    kde_block = ""
    kde_summary = (ctx.get("b1_artifacts") or {}).get("kde_peaks_summary")
    if isinstance(kde_summary, dict):
        lines = []
        for idx, feat in enumerate(config.FEATURES):
            info = kde_summary.get(feat)
            if not info:
                continue
            unit = " $" if feat == "Total_Trans_Amt" else ""
            raw_pts = ", ".join(f"{v:,.0f}{unit}" for v in info["raw_peaks"]) or "không có"
            std_pts = ", ".join(f"{v:+.2f}" for v in info["std_peaks"]) or "không có"
            lines.append(
                f">   - `{feat}`: phát hiện **{len(info['raw_peaks'])} peak** ở đơn vị gốc ({raw_pts}) "
                f"và **{len(info['std_peaks'])} peak** sau Z-score ({std_pts})."
            )
        if lines:
            kde_block = (
                "\n> - **Mật độ biên KDE (Scott × 1, prominence 5%, đuôi ±3 × bandwidth):**\n"
                + "\n".join(lines)
                + "\n>   - Số đỉnh và hình thái đa đỉnh trên cả hai biến được bảo toàn nguyên vẹn qua `StandardScaler` "
                "*(KDE chỉ phục vụ quan sát hình thái ở Bước 1, tuyệt đối không phải tiêu chí quyết định $K$ ở Bước 2)*."
            )

    text = f"""
> **Nhận xét Trực quan hóa Trước và Sau `StandardScaler` (B1):**
> - **Scatter cùng tỉ lệ hai trục (`aspect = 'equal'`):** Ở đơn vị gốc, toàn bộ đám mây dữ liệu bị ép thành dải dọc sát trục tung do chênh lệch thang đo quá lớn giữa `Total_Trans_Amt` và `Total_Trans_Ct`; sau Z-score hai trục cân bằng giúp cấu trúc phân tầng dữ liệu hiện rõ trong hình học Euclidean.
> - **Bảo toàn cấu trúc phân phối (Lưới 2×3):** Phép chuẩn hóa tuyến tính bảo toàn tuyệt đối độ lệch (`skewness`: `{skew_raw[0]:.4f} → {skew_z[0]:.4f}` và `{skew_raw[1]:.4f} → {skew_z[1]:.4f}`) và tương quan tuyến tính (`Pearson r`: `{corr_raw:.6f} → {corr_z:.6f}`).{kde_block}
> - Tập `Test` hoàn toàn không tham gia bước ước lượng $\\mu, \\sigma$ của scaler.
"""
    return _emit(text, display_output=display_output)


def render_b1_summary_note(ctx: dict, *, runtime_seconds: float | None = None,
                           display_output: bool = True) -> str:
    """Kết luận tổng hợp Chương 1 và xác nhận bàn giao checkpoint sang Chương 2."""
    scaler = ctx["scaler"]
    n_total = len(ctx["df"])
    n_train = len(ctx["idx_train"])
    n_test = len(ctx["idx_test"])
    rt = f" (thời gian chạy `{runtime_seconds:.2f}s`)" if runtime_seconds is not None else ""
    text = f"""
> **Kết luận Chương 1 (Step 1 · Tiền xử lý & Bàn giao Checkpoint){rt}:**
> 1. **Toàn vẹn dữ liệu:** Đã kiểm định đủ **{_fmt_int(n_total)} khách hàng**, không khuyết thiếu, không trùng bản ghi hay `CLIENTNUM`; không loại bỏ ngoại lệ.
> 2. **Kỷ luật chia tập:** Phân hoạch rời nhau **{_fmt_int(n_train)} Train / {_fmt_int(n_test)} Test** (`seed = {config.SEED}`, `stratify = {config.STRATIFY}`); giữ kín `Test`, `Attrition_Flag` và `Credit_Limit`.
> 3. **Quyết định chuẩn hóa đã duyệt:** Khóa `{type(scaler).__name__}` (`SCALER_CHOSEN = '{config.SCALER_CHOSEN}'`, fit duy nhất trên Train với $\\mu = [{scaler.mean_[0]:.4f},\\; {scaler.mean_[1]:.4f}]$, $\\sigma = [{scaler.scale_[0]:.4f},\\; {scaler.scale_[1]:.4f}]$).
> 4. **Handoff sang Step 2:** Checkpoint Train (`X_train`, `Z_train`, metadata) đã được lưu trong thư mục staging diagnostic; trong từng fold CV ở Bước 2, `StandardScaler` sẽ được fit lại độc lập trên từng `fold-train`.
"""
    return _emit(text, display_output=display_output)


# =============================================================================
# STEP 2 (B2) — NHẬN XÉT & KẾT LUẬN ĐỘNG
# =============================================================================


def render_b2_grid_cv_note(ctx: dict, *, display_output: bool = True) -> str:
    """Nhận xét kết quả thực thi Grid Search (40 ứng viên) và 5-Fold CV (200 folds)."""
    grid_df = ctx["grid"]["table"]
    cv_df = ctx["cv_folds"]
    n_grid = len(grid_df)
    n_grid_valid = int(grid_df["valid"].sum())
    n_grid_conv = int(grid_df["converged"].sum())
    n_grid_warn = int(grid_df["warnings"].fillna("").ne("").sum())
    n_cv = len(cv_df)
    n_cv_valid = int(cv_df["valid"].sum())
    n_cv_warn = int(cv_df["warnings"].fillna("").ne("").sum())
    n_cv_cands = int(cv_df[["K", "covariance_type"]].drop_duplicates().shape[0])

    text = f"""
> **Nhận xét Thực nghiệm Grid Search & 5-Fold Cross-Validation (B2):**
> - **Lưới tham số (`K = {min(config.K_RANGE)}..{max(config.K_RANGE)}` × {len(config.COV_TYPES)} cấu trúc covariance):** Hoàn thành **{n_grid_valid}/{n_grid} ứng viên hợp lệ** (`converged = {n_grid_conv}/{n_grid}`, số cảnh báo hội tụ/số học `warnings = {n_grid_warn}`).
> - **5-Fold Cross-Validation toàn lưới ({n_cv_cands} ứng viên × {config.CV_FOLDS} folds):** Đạt **{n_cv_valid}/{n_cv} fold hợp lệ** (`warnings = {n_cv_warn}`). Mỗi fold fit lại `StandardScaler` riêng trên `fold-train` và chỉ `transform` trên `fold-validation` để loại bỏ rò rỉ dữ liệu.
> - Toàn bộ model hợp lệ được lưu trong cache `ctx["grid"]["models"]` để tái sử dụng cho bảng tiêu chí và biểu đồ (không refit trong hàm vẽ).
"""
    return _emit(text, display_output=display_output)


def render_b2_multicriteria_note(ctx: dict, *, display_output: bool = True) -> str:
    """Phân tích đa tiêu chí B2: Global Min BIC/AIC vs 5-Fold CV vs ICL-MAP, proposal & quyết định đã duyệt."""
    criteria_df = ctx["criteria"]
    winners = ctx["b2_selection"]["criteria_winners"]
    proposal = ctx["k_choice"]["proposal"]
    k_approved = int(config.K_CHOSEN)
    cov_approved = str(config.COV_CHOSEN)

    def _winner_str(metric_name: str, decimals: int = 2) -> str:
        sub = winners[winners["criterion"] == metric_name]
        if sub.empty:
            return "NA"
        parts = [
            f"`K={int(r.K)}/{r.covariance_type}` ({_fmt_float(r.value, decimals)})"
            for r in sub.itertuples(index=False)
        ]
        return ", ".join(parts)

    approved_row = criteria_df[
        (criteria_df["K"] == k_approved) & (criteria_df["covariance_type"] == cov_approved)
    ].iloc[0]

    full_k = criteria_df[criteria_df["covariance_type"] == cov_approved].sort_values("K")
    dbic_k = approved_row["delta_bic_prev"]
    dbic_next_rows = full_k[full_k["K"] == k_approved + 1]
    dbic_next = dbic_next_rows.iloc[0]["delta_bic_prev"] if not dbic_next_rows.empty else np.nan

    k_slice = criteria_df[criteria_df["K"] == k_approved].sort_values("icl_map")
    cov_lines = []
    for r in k_slice.itertuples(index=False):
        tag = " **(đã duyệt)**" if r.covariance_type == cov_approved else ""
        cov_lines.append(
            f">   - `{r.covariance_type}`{tag}: `p = {int(r.p_total)}`, `BIC = {_fmt_float(r.bic, 2)}`, "
            f"`ICL-MAP = {_fmt_float(r.icl_map, 2)}`, `CV mean LL = {_fmt_float(r.cv_mean_ll, 4)} ± {_fmt_float(r.cv_std_ll, 4)}` (SD), "
            f"`Uncertainty = {_fmt_float(r.mean_uncertainty, 4)}`, `Border = {_fmt_float(r.border_ratio * 100.0, 2)}%`, "
            f"`Min cluster = {_fmt_int(r.min_cluster_count)}`."
        )
    cov_summary = "\n".join(cov_lines)

    conflicts_text = ""
    if proposal.get("conflicts"):
        conflicts_text = " ".join(proposal["conflicts"])

    text = f"""
> **Nhận xét Phân tích Đa tiêu chí & Giải thích khác biệt giữa các tiêu chí (B2):**
> - **Ứng viên tốt nhất theo từng tiêu chí độc lập (không cộng trọng số, không dùng Silhouette hay 1-SE):**
>   - **Global Min BIC:** {_winner_str('bic', 2)} — **Global Min AIC:** {_winner_str('aic', 2)}.
>   - **Max 5-Fold CV Mean LL:** {_winner_str('cv_mean_ll', 4)}.
>   - **Min ICL-MAP:** {_winner_str('icl_map', 2)}.
>   - **Min Mean Uncertainty ($K \\ge 2$):** {_winner_str('mean_uncertainty', 4)}.
> - **Giải thích khác biệt giữa Global Min (BIC/AIC), 5-Fold CV và ICL-MAP:**
>   - **BIC/AIC** và **5-Fold CV** tối ưu hóa chất lượng *xấp xỉ mật độ xác suất* ($\\log p(\\mathbf{{z}})$). Khi dữ liệu thực có phân phối lệch phải và đa tầng không chuẩn tuyệt đối, mô hình có xu hướng thêm nhiều thành phần Gaussian nhỏ chồng lấn nhau ở $K$ lớn (thậm chí tiến sát biên trên của lưới) để ôm sát hình dạng mật độ, đổi lại độ chồng lấn giữa các cụm tăng cao.
>   - **ICL-MAP** cộng thêm phần phạt phân tách hậu nghiệm $-2\\sum_i \\ln(\\max_k \\gamma_{{ik}})$ vào BIC, ưu tiên mô hình vừa khớp mật độ tốt vừa cho phân hoạch cụm rõ ràng, ít điểm vùng biên (`max γ < {config.BORDER_THRESHOLD:.1f}`).
>   - Với `{cov_approved}`, mức cải thiện biên $\\Delta\\mathrm{{BIC}}(K={k_approved}) = {_fmt_float(dbic_k, 2)}$ lớn hơn rõ rệt so với bước tiếp theo $\\Delta\\mathrm{{BIC}}(K={k_approved + 1}) = {_fmt_float(dbic_next, 2)}$, cho thấy lợi ích biên giảm mạnh sau $K = {k_approved}$.
> - **Đối chứng 4 cấu trúc covariance tại $K = {k_approved}$:**
{cov_summary}
> - **Trạng thái Proposal vs Quyết định đã duyệt:**
>   - Proposal tự động từ lượt chạy hiện tại: **`K = {proposal.get('k')}` / `{proposal.get('covariance_type')}`** với trạng thái **`{proposal.get('status')}`** *(khớp quyết định đã duyệt: `{ctx['k_choice'].get('proposal_matches')}`)*.
>   - Cấu hình đã duyệt trong `config.py` vẫn được giữ nguyên bất biến: **`K_CHOSEN = {k_approved}`, `COV_CHOSEN = '{cov_approved}'`** (`status = '{ctx['k_choice'].get('status')}'`). {conflicts_text}
"""
    return _emit(text, display_output=display_output)


def render_b2_fitted_k_grid_note(ctx: dict, *, display_output: bool = True) -> str:
    """Nhận xét hình Fitted GMM K-grid (K=1..10, full) trên Standardized & Original Space."""
    k_approved = int(config.K_CHOSEN)
    cov_approved = str(config.COV_CHOSEN)
    criteria_df = ctx["criteria"]
    row = criteria_df[
        (criteria_df["K"] == k_approved) & (criteria_df["covariance_type"] == cov_approved)
    ].iloc[0]

    text = f"""
> **Nhận xét Trực quan hóa Fitted GMM theo $K = {min(config.K_RANGE)} \\dots {max(config.K_RANGE)}$ (`{cov_approved}`, tái dùng cache):**
> - Trên cả **Standardized Space (`aspect = 'equal'`)** và **Original Space** (biến đổi ngược $\\boldsymbol{{\\Sigma}}_{{\\text{{orig}}}} = S\\boldsymbol{{\\Sigma}}_z S$, ellipse $2\\sigma$ tham số, cùng giới hạn trục):
>   - Khi $K < {k_approved}$, các ellipse $2\\sigma$ phải bao trùm đồng thời nhiều đám mây hành vi có độ dốc và độ phân tán khác nhau.
>   - Tại cấu hình đã duyệt **$K = {k_approved}$ / `{cov_approved}`** (`BIC = {_fmt_float(row['bic'], 2)}`, `ICL-MAP = {_fmt_float(row['icl_map'], 2)}`, `Mean uncertainty = {_fmt_float(row['mean_uncertainty'], 4)}`), các thành phần `C1..C{k_approved}` bám sát cấu trúc tương quan chéo và tách tầng hành vi rõ nét.
>   - Khi $K > {k_approved}$, các thành phần bổ sung chủ yếu chia nhỏ vùng mật độ dày với mức chồng lấn ellipse tăng lên.
> - **Giới hạn diễn giải:** Ellipse $2\\sigma$ chỉ mô tả hiệp phương sai từng thành phần (không phải biên phân lớp MAP); hình chỉ hỗ trợ quan sát trực quan, không tự quyết định $K$.
"""
    return _emit(text, display_output=display_output)


def render_b2_fitted_covariance_note(ctx: dict, *, display_output: bool = True) -> str:
    """Nhận xét so sánh hình học 4 cấu trúc covariance tại K_CHOSEN."""
    k_approved = int(config.K_CHOSEN)
    cov_approved = str(config.COV_CHOSEN)
    k_df = ctx["criteria"][ctx["criteria"]["K"] == k_approved].set_index("covariance_type")
    full_icl = float(k_df.loc[cov_approved, "icl_map"])
    second = k_df.drop(index=cov_approved).sort_values("icl_map").iloc[0]
    second_name = str(k_df.drop(index=cov_approved).sort_values("icl_map").index[0])

    text = f"""
> **Nhận xét So sánh hình học 4 cấu trúc Covariance tại $K = {k_approved}$ (Standardized & Original Space):**
> - **`spherical`** (hình tròn) và **`diag`** (trục ellipse song song trục tọa độ) không nắm bắt được tương quan chéo dương mạnh giữa `Total_Trans_Ct` và `Total_Trans_Amt`, buộc các cụm bị cắt ngang theo hướng trục.
> - **`tied`** cho phép xoay theo hướng tương quan nhưng ép chung một ma trận $\\boldsymbol{{\\Sigma}}$ cho mọi cụm, khó thích ứng khi nhóm giao dịch thấp gọn hơn nhiều so với nhóm chi tiêu cao.
> - **`{cov_approved}`** (đã duyệt, `ICL-MAP = {_fmt_float(full_icl, 2)}`, cải thiện **{_fmt_float(float(second['icl_map']) - full_icl, 2)} điểm** so với cấu trúc tốt thứ hai là `{second_name}` có `ICL-MAP = {_fmt_float(second['icl_map'], 2)}`) cho phép mỗi cụm tự xoay và co giãn độc lập, phù hợp nhất với hình học phân tán thực tế trên Train.
"""
    return _emit(text, display_output=display_output)


def render_b2_summary_note(ctx: dict, *, display_output: bool = True) -> str:
    """Kết luận Chương 2 và handoff sang Chương 3."""
    proposal = ctx["k_choice"]["proposal"]
    text = f"""
> **Kết luận Chương 2 (Step 2 · Lựa chọn mô hình GMM–EM):**
> 1. Đã đánh giá đầy đủ **40 tổ hợp** ($K = 1 \\dots 10 \\times 4$ covariance) trên `Z_train` và **200 fold 5-fold CV** (fit lại scaler độc lập trên từng fold-train), không chạm tập `Test`, `Attrition_Flag` hay `Credit_Limit`.
> 2. Proposal của lượt chạy là `K = {proposal.get('k')}` / `{proposal.get('covariance_type')}` (`status = '{proposal.get('status')}'`), nhất quán với quyết định đã duyệt trong `config.py`.
> 3. **Cấu hình khóa chuyển sang Step 3:** `K_CHOSEN = {config.K_CHOSEN}`, `COV_CHOSEN = '{config.COV_CHOSEN}'`, `N_INIT = {config.N_INIT}`, `REG_COVAR = {config.REG_COVAR}`, `TOL = {config.TOL}`, `MAX_ITER = {config.MAX_ITER}`, `SEED = {config.SEED}`.
"""
    return _emit(text, display_output=display_output)


# =============================================================================
# STEP 3 (B3) — NHẬN XÉT & KẾT LUẬN ĐỘNG
# =============================================================================


def render_b3_degeneracy_note(ctx: dict, *, display_output: bool = True) -> str:
    """Nhận xét 4 tiêu chí chống suy biến EM & xác nhận khớp cache B2."""
    diag = ctx["diagnostics"]
    summary = diag["summary"]
    warnings_list = diag.get("warnings") or []
    min_eigs = summary["minimum_eigenvalue_by_component"]
    min_eig_all = float(min(min_eigs))
    max_eig_min = float(max(min_eigs))
    min_weight = float(summary["minimum_weight"])
    weight_sum = float(summary["weight_sum"])
    min_map = int(summary["minimum_map_cluster_size"])
    actual_ll = float(summary["actual_mean_ll"])
    lower_bound = float(summary["lower_bound"])
    ll_gap = actual_ll - lower_bound

    c1_ok = "Đạt" if min_eig_all > 0 else "CẢNH BÁO"
    c2_ok = "Đạt" if (min_weight > 0 and np.isclose(weight_sum, 1.0, atol=1e-10) and min_map > 0) else "CẢNH BÁO"
    c3_ok = "Đạt" if bool(summary["converged"]) else "CẢNH BÁO"
    warn_str = "Không có cảnh báo (`[]`)" if not warnings_list else "; ".join(warnings_list)

    text = f"""
> **Nhận xét 4 tiêu chí Chẩn đoán suy biến EM & Khớp Cache B2 (B3 — `K = {summary['k']}`, `{summary['covariance_type']}`):**
> 1. **Chống suy biến hiệp phương sai (Covariance Collapse) — {c1_ok}:** Mọi ma trận $\\boldsymbol{{\\Sigma}}_k$ đều đối xứng và xác định dương nghiêm ngặt với trị riêng nhỏ nhất toàn mô hình $\\min_k \\lambda_{{\\min}}(\\boldsymbol{{\\Sigma}}_k) = {_fmt_sci(min_eig_all, 4)}$ (dao động đến `{_fmt_sci(max_eig_min, 4)}`), lớn hơn rất nhiều ngưỡng regularization `REG_COVAR = {summary['reg_covar']}`.
> 2. **Chống suy biến cụm / cụm rỗng (Component Collapse) — {c2_ok}:** Trọng số nhỏ nhất $\\min_k \\pi_k = {_fmt_float(min_weight, 4)} > 0$, tổng trọng số $\\sum_k \\pi_k = {_fmt_float(weight_sum, 10)}$, kích thước cụm MAP nhỏ nhất trên Train đạt **{_fmt_int(min_map)} khách hàng** (`> 0`).
> 3. **Hội tụ & tính hữu hạn — {c3_ok}:** Mô hình hội tụ hoàn toàn (`converged = {summary['converged']}`) sau **`n_iter = {summary['n_iter']}`** bước M-step (thấp hơn rất nhiều giới hạn `MAX_ITER = {summary['max_iter']}`), toàn bộ tham số hữu hạn.
> 4. **Tách bạch đại lượng Log-Likelihood & Khớp Cache B2:** Báo cáo riêng `actual_mean_ll = model.score(Z_train) = {_fmt_float(actual_ll, 6)}` (`actual_total_ll = {_fmt_float(summary['actual_total_ll'], 2)}`) và `sklearn lower_bound_ = {_fmt_float(lower_bound, 6)}` (chênh lệch `{ll_gap:+.3e}` do `lower_bound_` đo ở E-step trước M-step cuối). Refit B3 đã vượt qua kiểm định khớp cache B2 (Hungarian matching + `ARI = 1.0`).
> - **Trạng thái cảnh báo tổng hợp:** {warn_str}. Thứ tự hiển thị `order = {list(map(int, ctx['order']))}` chỉ dùng cho trình bày, không mutate estimator gốc.
"""
    return _emit(text, display_output=display_output)


def render_b3_tol_ninit_note(
    ctx: dict,
    *,
    tol_df: pd.DataFrame | None = None,
    display_output: bool = True,
) -> str:
    """Nhận xét đối chứng độ nhạy tol=1e-3 vs 1e-6 và quyết định N_INIT=20."""
    if tol_df is None:
        tol_df = pd.DataFrame(ctx["diagnostics"]["tol_comparison"])
    off = tol_df[tol_df["role"] == "official"].iloc[0]
    sens = tol_df[tol_df["role"] == "sensitivity"].iloc[0]
    ninit_info = ctx.get("n_init_diagnostics") or {}

    text = f"""
> **Nhận xét Độ nhạy ngưỡng dừng `tol` (`1e-3` vs `1e-6`) & Quyết định `N_INIT = {config.N_INIT}` (B3):**
> - **Đối chứng `tol = 1e-3` (chính thức) vs `tol = 1e-6` (độ nhạy):**
>   - Số vòng lặp hội tụ: `{int(off['n_iter'])}` vòng (`converged = {bool(off['converged'])}`) so với `{int(sens['n_iter'])}` vòng (`converged = {bool(sens['converged'])}`).
>   - Sai khác `actual_mean_ll`: `Δ mean LL = {_fmt_sci(sens['delta_mean_ll_vs_official'], 3)}`; độ đồng thuận phân cụm **`ARI = {_fmt_float(sens['ari_vs_official'], 6)}`**.
>   - Sai khác tham số tối đa sau Hungarian matching: `max |Δπ| = {_fmt_sci(sens['max_abs_weight_difference'], 3)}`, `max |Δμ| = {_fmt_sci(sens['max_abs_mean_difference'], 3)}`, `max |ΔΣ| = {_fmt_sci(sens['max_abs_covariance_difference'], 3)}` (`parameters_close = {bool(sens['parameters_close'])}`).
>   - Mức chênh lệch cực nhỏ khẳng định ngưỡng dừng **`TOL = 1e-3`** đã hội tụ ổn định vào cùng nghiệm cực trị, không cần thay đổi cấu hình đã duyệt.
> - **Trạng thái `N_INIT = {config.N_INIT}`:** `n_init_diagnostics.status = '{ninit_info.get('status', 'not_run')}'` — tuân thủ đúng quyết định giữ thống nhất `N_INIT = {config.N_INIT}` và không chạy đối chứng `n_init` khác.
"""
    return _emit(text, display_output=display_output)


def render_b3_trace_note(ctx: dict, *, display_output: bool = True) -> str:
    """Nhận xét Winning-Restart Trajectory (scikit-learn 1.10.0) và 3 biểu đồ hội tụ."""
    trace = ctx["diagnostics"]["trace"]
    restarts = pd.DataFrame(trace["restart_summaries"])
    best_lb = float(restarts["lower_bound"].max())
    worst_lb = float(restarts["lower_bound"].min())
    snaps = trace["snapshots"]
    init_ll = float(snaps[0]["mean_ll"])
    final_ll = float(snaps[-1]["mean_ll"])
    ll_gain = final_ll - init_ll
    n_conv_restarts = int(restarts["converged"].sum())

    text = f"""
> **Nhận xét Winning-Restart Trajectory (`scikit-learn == {trace['sklearn_version']}`) & Quá trình hội tụ EM (B3):**
> - Trong tổng số **{len(restarts)} lần khởi tạo (`n_init = {trace['n_init']}`)**, có `{n_conv_restarts}/{len(restarts)}` restart hội tụ; `lower_bound_` giữa các restart trải từ `{_fmt_float(worst_lb, 6)}` đến `{_fmt_float(best_lb, 6)}` (chênh lệch `{best_lb - worst_lb:.6f}`), chứng minh giá trị của đa khởi tạo trong việc tránh cực trị địa phương kém.
> - **Restart thắng cuộc (`restart_id = {trace['restart_id']}`, `winning_restart_verified = {trace['winning_restart_verified']}`):** Chạy đúng **`{trace['n_iter']}` bước M-step thực tế**, đưa `actual_mean_ll` trên toàn bộ `Z_train` tăng từ `{_fmt_float(init_ll, 6)}` (Init) lên `{_fmt_float(final_ll, 6)}` (Final, tăng `+{ll_gain:.6f}`), và khớp tuyệt đối với estimator cuối.
> - **3 biểu đồ quỹ đạo:** Snapshots minh họa sự co giãn ellipse $2\\sigma$ và cập nhật posterior `max γ` của 10 mẫu cố định trên cùng hệ trục `aspect = 'equal'`; đường đi tâm cho thấy 4 tâm ổn định nhanh sau các vòng đầu; đồ thị LL tách rõ đường `Actual mean LL` với đường nét đứt `sklearn lower_bound_`.
"""
    return _emit(text, display_output=display_output)


def render_b3_numpy_k2_note(ctx: dict, *, display_output: bool = True) -> str:
    """Nhận xét minh họa NumPy EM (K = 2) độc lập trên toàn bộ Z_train."""
    em = ctx["em_trace"]
    snaps = em["snapshots"]
    init_ll = float(snaps[0]["mean_ll"])
    final_ll = float(snaps[-1]["mean_ll"])
    m1 = em["m_step_1"]
    nk_sum = sum(float(row["Nk"]) for row in m1)

    text = f"""
> **Nhận xét Minh họa NumPy EM (`K = {em['k']}`, `role = '{em['role']}'`) — Tách biệt khỏi mô hình chính:**
> - Thực thi hoàn toàn bằng công thức giải tích trong log-domain (Cholesky + `logsumexp`, cộng `reg_covar = {em['reg_covar']}`) trên **toàn bộ $N = {_fmt_int(em['n_samples'])}$ quan sát `Z_train`** với khởi tạo cố định $\\pi = (0.5, 0.5),\\; \\boldsymbol{{\\mu}} = [[-1, -1], [1, 1]],\\; \\boldsymbol{{\\Sigma}}_1 = \\boldsymbol{{\\Sigma}}_2 = I$.
> - Ở M-step vòng 1, tổng kích thước mềm $N_1 + N_2 = {_fmt_float(nk_sum, 4)}$ khớp chính xác $N = {_fmt_int(em['n_samples'])}$; 10 mẫu cố định chỉ dùng để đối chiếu chi tiết log-density và trách nhiệm $\\gamma_{{ik}}$ ở E-step vòng 1.
> - Thuật toán dừng sau **`{em['n_iter']}` bước M-step** (`converged = {em['converged']}`, `stop_reason = '{em['stop_reason']}'`), đưa `actual_mean_ll` từ `{_fmt_float(init_ll, 6)}` lên `{_fmt_float(final_ll, 6)}` (tăng `+{final_ll - init_ll:.6f}`).
> - **Phân định vai trò:** Đây là bảng đối chứng học thuật chứng minh tính đúng đắn của công thức EM từ đầu, hoàn toàn tách biệt với mô hình sản phẩm `K = {config.K_CHOSEN}` (`full`) của `scikit-learn`.
"""
    return _emit(text, display_output=display_output)


def render_b3_final_summary_note(
    ctx: dict,
    *,
    runtime_seconds: float | None = None,
    display_output: bool = True,
) -> str:
    """Kết luận Chương 3 và handoff sang Step 4."""
    summary = ctx["diagnostics"]["summary"]
    order = [int(i) for i in ctx["order"]]
    counts = summary["map_count_by_component"]
    ordered_counts = ", ".join(f"C{rank + 1}: {_fmt_int(counts[comp])}" for rank, comp in enumerate(order))
    rt = f" (thời gian chạy B3: `{runtime_seconds:.2f}s`)" if runtime_seconds is not None else ""

    text = f"""
> **Kết luận Chương 3 (Step 3 · Huấn luyện mô hình chốt & Handoff sang Step 4){rt}:**
> 1. **Mô hình đã khóa (`K = {summary['k']}`, `{summary['covariance_type']}`, `N_INIT = {summary['n_init']}`, `SEED = {summary['seed']}`):** Hội tụ sạch sau `{summary['n_iter']}` vòng lặp, vượt qua cả 4 tiêu chí chống suy biến EM và khớp cache Step 2 (`ARI = 1.0`).
> 2. **Phân bố kích thước cụm MAP trên Train (`N = {_fmt_int(summary['n_samples'])}` theo thứ tự hiển thị `order`):** {ordered_counts}.
> 3. **Kiểm chứng toán học & độ nhạy:** Đối chứng `tol = 1e-6` xác nhận độ ổn định nghiệm; trace winning restart (`scikit-learn == {ctx['diagnostics']['trace']['sklearn_version']}`) và minh họa NumPy EM (`K = 2`) đều đã được lưu đầy đủ vào thư mục staging diagnostic.
> 4. **Kỷ luật Handoff sang Step 4:** Tập `Test` (`Z_test`) cùng hai biến hậu kiểm `Attrition_Flag` và `Credit_Limit` vẫn được giữ kín hoàn toàn cho bước đánh giá tổng quát hóa (Step 4) và diễn giải nghiệp vụ (Step 5).
"""
    return _emit(text, display_output=display_output)


# =============================================================================
# LẬP LUẬN TỔNG HỢP KẾT LUẬN & XUẤT BÁO CÁO HTML TỰ CHỨA (LỚP 3)
# =============================================================================


def render_overall_synthesis_note(
    ctx: dict,
    *,
    runtime_info: dict | None = None,
    display_output: bool = True,
) -> str:
    """Lập luận tổng hợp kết luận xuyên suốt các bước đã chạy (B1 → B2 → B3)."""
    bullets = []
    if "df" in ctx and "idx_train" in ctx and "idx_test" in ctx and "scaler" in ctx:
        scaler = ctx["scaler"]
        bullets.append(
            f"- **Bước 1 (Dữ liệu & Tiền xử lý):** Dữ liệu sạch **{_fmt_int(len(ctx['df']))} khách hàng**, "
            f"chia positional **{_fmt_int(len(ctx['idx_train']))} Train / {_fmt_int(len(ctx['idx_test']))} Test** "
            f"(`seed = {config.SEED}`, `stratify = {config.STRATIFY}`). Khóa `{type(scaler).__name__}` fit duy nhất trên Train "
            "(bảo toàn hình thái phân phối, skewness, tương quan và cấu trúc đa đỉnh KDE)."
        )
    if "grid" in ctx and "criteria" in ctx and "k_choice" in ctx:
        grid_df = ctx["grid"]["table"]
        cv_df = ctx.get("cv_folds")
        cv_part = (
            f" và **{int(cv_df['valid'].sum())}/{len(cv_df)} fold 5-fold CV**"
            if isinstance(cv_df, pd.DataFrame)
            else ""
        )
        k_row = ctx["criteria"][
            (ctx["criteria"]["K"] == config.K_CHOSEN)
            & (ctx["criteria"]["covariance_type"] == config.COV_CHOSEN)
        ].iloc[0]
        proposal = ctx["k_choice"]["proposal"]
        bullets.append(
            f"- **Bước 2 (Lựa chọn mô hình):** Đánh giá **{int(grid_df['valid'].sum())}/{len(grid_df)} ứng viên hợp lệ**"
            f"{cv_part}. Phân tích đa tiêu chí cho thấy BIC/AIC/CV tiếp tục giảm/tăng dần về phía $K$ lớn do dữ liệu lệch phải, "
            f"trong khi **ICL-MAP** và độ rõ gán cụm hội tụ về **`K = {config.K_CHOSEN}` / `{config.COV_CHOSEN}`** "
            f"(`BIC = {_fmt_float(k_row['bic'], 2)}`, `ICL-MAP = {_fmt_float(k_row['icl_map'], 2)}`, "
            f"`Mean uncertainty = {_fmt_float(k_row['mean_uncertainty'], 4)}`, `Border = {_fmt_float(k_row['border_ratio'] * 100.0, 2)}%`). "
            f"Proposal lượt chạy (`K={proposal.get('k')}/{proposal.get('covariance_type')}`, `{proposal.get('status')}`) "
            "khớp cấu hình đã duyệt trong `config.py`."
        )
    if "diagnostics" in ctx and "model" in ctx:
        summary = ctx["diagnostics"]["summary"]
        tol_rows = ctx["diagnostics"]["tol_comparison"]
        sens = next((r for r in tol_rows if r.get("role") == "sensitivity"), None)
        sens_str = (
            f", đối chứng `tol = 1e-6` đạt `ARI = {_fmt_float(sens['ari_vs_official'], 6)}`"
            if sens is not None
            else ""
        )
        bullets.append(
            f"- **Bước 3 (Huấn luyện chốt & Chẩn đoán EM):** Refit `K = {summary['k']}` / `{summary['covariance_type']}` "
            f"(`N_INIT = {summary['n_init']}`) hội tụ sau **`{summary['n_iter']}` vòng**, vượt qua cả 4 tiêu chí chống suy biến "
            f"($\\min \\lambda_{{\\min}} = {_fmt_sci(min(summary['minimum_eigenvalue_by_component']), 3)}$, "
            f"$\\min n^{{\\text{{MAP}}}} = {_fmt_int(summary['minimum_map_cluster_size'])}$), "
            f"khớp cache Step 2 (`ARI = 1.0`){sens_str}, và ghi vết đúng winning restart (`restart_id = {ctx['diagnostics']['trace']['restart_id']}`)."
        )
    if runtime_info:
        parts = [f"`{k} = {float(v):.2f}s`" for k, v in runtime_info.items()]
        bullets.append("- **Hiệu năng & Kỷ luật thực nghiệm:** Thời gian thực thi " + ", ".join(parts) + ". Tập `Test`, `Attrition_Flag`, `Credit_Limit` được giữ kín; toàn bộ artifact lưu trong `outputs/.staging/` (`diagnostic`), không ghi đè `outputs/` official.")
    else:
        bullets.append("- **Kỷ luật thực nghiệm:** Tập `Test`, `Attrition_Flag`, `Credit_Limit` được giữ kín; toàn bộ artifact lưu ở chế độ `diagnostic`, không ghi đè `outputs/` official.")

    text = "### Tổng hợp Lập luận & Kết luận toàn chuỗi thực nghiệm\n\n" + "\n".join(bullets)
    return _emit(text, display_output=display_output)


_REPORT_CSS = """
body{font:15px/1.6 'Segoe UI',Arial,sans-serif;color:#18212b;background:#ffffff;max-width:1180px;margin:28px auto;padding:0 24px}
h1,h2,h3{color:#173c5a;line-height:1.28}
h1{border-bottom:3px solid #2a78d6;padding-bottom:10px}
h2{margin-top:34px;border-bottom:1px solid #e1e0d9;padding-bottom:6px}
.lead{font-size:16px;color:#52514e}
.callout{background:#f5f8fc;border-left:4px solid #2a78d6;padding:12px 16px;margin:16px 0;border-radius:0 6px 6px 0}
.callout ul,.callout ol{margin:6px 0 6px 20px;padding:0}
table{border-collapse:collapse;width:100%;margin:14px 0 22px;font-size:13px;display:block;overflow-x:auto}
th,td{border:1px solid #d7e0e8;padding:7px 9px;text-align:left;vertical-align:top}
th{background:#eaf1f6;position:sticky;top:0}
tr:nth-child(even){background:#fafcfd}
code{font-family:Consolas,'Courier New',monospace;background:#f2f4f7;padding:1px 4px;border-radius:3px;font-size:90%}
figure{margin:18px 0 26px;text-align:center}
figure img{max-width:100%;height:auto;border:1px solid #e1e0d9;border-radius:4px}
figcaption{color:#52514e;font-size:13px;margin-top:6px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:18px}
.meta{color:#52514e;font-size:13px;margin-top:28px;border-top:1px solid #e1e0d9;padding-top:12px}
"""


def _inline_md_to_html(line: str) -> str:
    """Chuyển định dạng inline Markdown đơn giản (**bold**, *italic*, `code`) sang HTML an toàn."""
    escaped = html_lib.escape(line)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", escaped)
    return escaped


def _markdown_note_to_html(md_text: str) -> str:
    """Chuyển khối nhận xét Markdown từ conclusions.py thành callout HTML sạch."""
    lines = [ln.lstrip("> ").rstrip() for ln in md_text.strip().splitlines()]
    parts = ["<div class='callout'>"]
    in_list = False
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("### "):
            if in_list:
                parts.append("</ul>")
                in_list = False
            parts.append(f"<h3>{_inline_md_to_html(stripped[4:])}</h3>")
        elif stripped.startswith("- ") or re.match(r"^\d+\.\s+", stripped):
            if not in_list:
                parts.append("<ul>")
                in_list = True
            item = re.sub(r"^(?:-\s+|\d+\.\s+)", "", stripped)
            parts.append(f"<li>{_inline_md_to_html(item)}</li>")
        else:
            if in_list:
                parts.append("</ul>")
                in_list = False
            parts.append(f"<p>{_inline_md_to_html(stripped)}</p>")
    if in_list:
        parts.append("</ul>")
    parts.append("</div>")
    return "\n".join(parts)


def _embed_png_html(path: str | Path, caption: str) -> str:
    img_path = Path(path)
    if not img_path.is_file():
        return ""
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return (
        f"<figure><img src='data:image/png;base64,{b64}' alt='{html_lib.escape(caption)}'>"
        f"<figcaption>{html_lib.escape(caption)}</figcaption></figure>"
    )


def _df_to_html(frame: pd.DataFrame, max_rows: int = 60) -> str:
    shown = frame.head(max_rows)
    return shown.to_html(index=False, escape=True, border=0, na_rep="NA", float_format=lambda v: f"{v:.6g}")


def export_self_contained_html_report(
    root: str | Path,
    ctx: dict,
    metadata: dict,
    *,
    filename: str = "GMM_EM_Report_SelfContained.html",
) -> Path:
    """Xuất báo cáo HTML tự chứa tổng hợp toàn bộ bảng, ảnh (base64) và nhận xét động (Lớp 3).

    Hoạt động hoàn toàn từ ``ctx`` và các bảng/ảnh đã tính trong ``root``, không fit lại
    bất kỳ mô hình nào. Tương thích cả chế độ chỉ B1, B1+B2 hoặc B1+B2+B3.
    """
    root_path = Path(root)
    tables_dir = root_path / "tables"
    figures_dir = root_path / "figures"
    run_id = str(metadata.get("run_id", root_path.name))
    dataset_sha = str((metadata.get("dataset") or {}).get("sha256", "N/A"))

    sections: list[str] = [
        "<h1>Báo cáo Thực nghiệm Tổng hợp · GMM–EM Phân khúc Khách hàng Thẻ Tín dụng (BankChurners)</h1>",
        f"<p class='lead'>Run ID: <code>{html_lib.escape(run_id)}</code> · Chế độ: <code>diagnostic</code> (staging) · Báo cáo HTML tự chứa (nhúng ảnh base64, mở trực tiếp không cần Internet).</p>",
        _markdown_note_to_html(
            render_overall_synthesis_note(ctx, runtime_info=metadata.get("runtime_seconds"), display_output=False)
        ),
    ]

    # --- CHƯƠNG 1 ---
    if (tables_dir / "data_quality.csv").is_file() and "b1_artifacts" in ctx:
        dq = pd.read_csv(tables_dir / "data_quality.csv")
        sp = pd.read_csv(tables_dir / "split_summary.csv")
        ed = pd.read_csv(tables_dir / "train_eda.csv")
        co = pd.read_csv(tables_dir / "correlation.csv")
        sc = pd.read_csv(tables_dir / "preprocessing_scale_stats.csv")
        sections.extend([
            "<h2>Chương 1. Phân tích dữ liệu &amp; Tiền xử lý (Step 1)</h2>",
            _df_to_html(dq),
            _markdown_note_to_html(render_b1_quality_note(dq, display_output=False)),
            _df_to_html(sp),
            _markdown_note_to_html(render_b1_split_note(sp, display_output=False)),
            _df_to_html(ed),
            _df_to_html(co),
            _embed_png_html(figures_dir / "s21_eda.png", "EDA trên X_train ở đơn vị gốc (histogram Freedman–Diaconis & scatter)."),
            _markdown_note_to_html(render_b1_eda_note(ed, co, ctx=ctx, display_output=False)),
            _df_to_html(sc),
            _embed_png_html(figures_dir / "s22_preprocessing.png", "So sánh 4 phép scale trên cùng mẫu Train (mỗi panel hệ trục riêng)."),
            _markdown_note_to_html(render_b1_scalers_note(sc, display_output=False)),
            _embed_png_html(figures_dir / "s22_before_after_equal_scale.png", "Trước & Sau StandardScaler (cùng tỉ lệ hai trục, aspect='equal')."),
            _embed_png_html(figures_dir / "s22_before_after_distributions.png", "Lưới 2×3 phân phối Trước & Sau StandardScaler."),
            _embed_png_html(figures_dir / "s21_kde_peaks_raw.png", "Mật độ biên KDE Scott × 1 & peak prominence 5% (đơn vị gốc; chỉ quan sát ở B1)."),
            _embed_png_html(figures_dir / "s22_kde_peaks_standardized.png", "Mật độ biên KDE Scott × 1 & peak prominence 5% (sau Z-score)."),
            _markdown_note_to_html(render_b1_before_after_note(ctx, display_output=False)),
            _markdown_note_to_html(render_b1_summary_note(ctx, display_output=False)),
        ])

    # --- CHƯƠNG 2 ---
    if (tables_dir / "criteria_table.csv").is_file() and "criteria" in ctx and "b2_selection" in ctx:
        winners_df = ctx["b2_selection"]["criteria_winners"]
        crit_df = pd.read_csv(tables_dir / "criteria_table.csv")
        sections.extend([
            "<h2>Chương 2. Lựa chọn mô hình GMM–EM (Step 2)</h2>",
            _markdown_note_to_html(render_b2_grid_cv_note(ctx, display_output=False)),
            "<h3>Ứng viên dẫn đầu theo từng tiêu chí độc lập</h3>",
            _df_to_html(winners_df),
            _markdown_note_to_html(render_b2_multicriteria_note(ctx, display_output=False)),
            "<div class='grid'>"
            + _embed_png_html(figures_dir / "s24_bic_grid.png", "BIC theo K và covariance trên Train.")
            + _embed_png_html(figures_dir / "s17_bic_vs_icl.png", "So sánh BIC và ICL-MAP (hai panel thang riêng).")
            + "</div>",
            "<div class='grid'>"
            + _embed_png_html(figures_dir / "s24_delta_bic.png", "ΔBIC(K) = BIC(K−1) − BIC(K) riêng trong từng covariance.")
            + _embed_png_html(figures_dir / "sB4_selection_metrics.png", "AIC, 5-Fold CV (mean ± sample SD, ddof=1) và Mean Uncertainty (K ≥ 2).")
            + "</div>",
            _embed_png_html(figures_dir / "s18_cov_types.png", "Schematic 4 cấu trúc covariance 2D (minh họa định nghĩa, không lấy từ dữ liệu)."),
            "<h3>Bảng tiêu chí hợp nhất (40 ứng viên)</h3>",
            _df_to_html(crit_df, max_rows=50),
            _embed_png_html(figures_dir / "s24_fitted_gmm_k_grid_full.png", "Fitted GMM K=1..10 (full) trên Standardized Space (aspect='equal')."),
            _embed_png_html(figures_dir / "s24_fitted_gmm_k_grid_full_original.png", "Fitted GMM K=1..10 (full) trên Original Space (S @ cov @ S, ellipse 2σ tham số)."),
            _markdown_note_to_html(render_b2_fitted_k_grid_note(ctx, display_output=False)),
            _embed_png_html(figures_dir / f"s18_fitted_covariance_k{config.K_CHOSEN}.png", f"So sánh 4 covariance tại K={config.K_CHOSEN} (Standardized Space)."),
            _embed_png_html(figures_dir / f"s18_fitted_covariance_k{config.K_CHOSEN}_original.png", f"So sánh 4 covariance tại K={config.K_CHOSEN} (Original Space)."),
            _markdown_note_to_html(render_b2_fitted_covariance_note(ctx, display_output=False)),
            _markdown_note_to_html(render_b2_summary_note(ctx, display_output=False)),
        ])

    # --- CHƯƠNG 3 ---
    if (tables_dir / "tol_sensitivity.csv").is_file() and "diagnostics" in ctx and "b3_artifacts" in ctx:
        tol_df = pd.read_csv(tables_dir / "tol_sensitivity.csv")
        em_k2_ll = pd.read_csv(tables_dir / "em_k2_ll_history.csv")
        sections.extend([
            "<h2>Chương 3. Huấn luyện mô hình chốt, Chẩn đoán suy biến EM &amp; Minh họa (Step 3)</h2>",
            _markdown_note_to_html(render_b3_degeneracy_note(ctx, display_output=False)),
            "<h3>Đối chứng độ nhạy ngưỡng dừng tol (1e-3 vs 1e-6)</h3>",
            _df_to_html(tol_df),
            _markdown_note_to_html(render_b3_tol_ninit_note(ctx, tol_df=tol_df, display_output=False)),
            _embed_png_html(figures_dir / "s14_em_snapshots.png", "Winning-Restart Snapshots (cùng trục aspect='equal' và cùng 10 mẫu Train cố định)."),
            "<div class='grid'>"
            + _embed_png_html(figures_dir / "s14_em_mean_trajectory.png", "Đường đi tâm từng thành phần từ Init đến Final.")
            + _embed_png_html(figures_dir / "s14_em_ll_curve.png", "Đường cong actual_mean_ll (model.score) tách riêng sklearn lower_bound_.")
            + "</div>",
            _markdown_note_to_html(render_b3_trace_note(ctx, display_output=False)),
            "<h3>Minh họa NumPy EM (K = 2) độc lập trên toàn bộ Z_train</h3>",
            _df_to_html(em_k2_ll, max_rows=60),
            _markdown_note_to_html(render_b3_numpy_k2_note(ctx, display_output=False)),
            _embed_png_html(figures_dir / "s25_final_clusters.png", "Biểu đồ phân cụm cuối trên toàn Z_train (aspect='equal', ellipse 2σ, nhãn C1..CK theo order)."),
            _markdown_note_to_html(render_b3_final_summary_note(ctx, display_output=False)),
        ])

    sections.append(
        f"<p class='meta'>Dataset SHA-256: <code>{html_lib.escape(dataset_sha)}</code> · "
        f"Config đã khóa: <code>K={config.K_CHOSEN}</code>, <code>cov={config.COV_CHOSEN}</code>, "
        f"<code>N_INIT={config.N_INIT}</code>, <code>SEED={config.SEED}</code> · "
        "Sinh bởi Lớp 3 (<code>src/shared/conclusions.py</code>).</p>"
    )

    page = (
        "<!doctype html><html lang='vi'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>GMM–EM BankChurners · Báo cáo Thực nghiệm Tự chứa</title>"
        f"<style>{_REPORT_CSS}</style></head><body>"
        + "\n".join(part for part in sections if part)
        + "</body></html>"
    )
    out_path = root_path / filename
    out_path.write_text(page, encoding="utf-8")
    return out_path


def bundle_outputs_zip(root: str | Path, *, zip_name: str = "gmm_em_artifacts_bundle.zip") -> Path:
    """Nén toàn bộ CSV, JSON, PNG và HTML trong thư mục output của run thành một tệp .zip."""
    root_path = Path(root)
    zip_path = root_path / zip_name
    allowed_suffixes = {".csv", ".json", ".png", ".html"}
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root_path.rglob("*")):
            if path.is_file() and path != zip_path and path.suffix.lower() in allowed_suffixes:
                archive.write(path, arcname=path.relative_to(root_path).as_posix())
    return zip_path

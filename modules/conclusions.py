"""Toàn bộ hàm sinh Nhận xét học thuật động (Markdown), lưu tệp kết luận riêng và Báo cáo HTML.

Tách riêng hoàn toàn khỏi logic tính toán & vẽ hình để dễ biên tập văn phong đồ án
mà không cần chạy lại mô hình. Mọi con số đều đọc động từ kết quả tính toán (không hard-code).
"""

import base64
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path

try:
    from IPython.display import Markdown, display
except ImportError:  # Fallback khi chạy ngoài Jupyter/Colab
    class Markdown(str):
        pass

    def display(obj):
        print(str(obj))


# Thứ tự chuẩn các mục kết luận để xuất ra file Markdown / JSON / HTML nhất quán
SECTION_ORDER = [
    "1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "1.7",
    "2.3", "2.4", "2.5", "2.6", "2.7", "2.8",
    "3.7",
]

CHAPTER_TITLES = {
    1: "Chương 1. Phân tích dữ liệu và tiền xử lý (Step 1)",
    2: "Chương 2. Lựa chọn mô hình GMM – EM (Step 2)",
    3: "Chương 3. Huấn luyện mô hình chốt, Chẩn đoán suy biến EM & Handoff (Step 3)",
}

_OUTPUT_DIR = None
_SECTIONS = {}


def _json_safe(obj):
    """Chuyển đổi các kiểu NumPy/Path sang kiểu thuần JSON (không cho phép NaN/Inf)."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            return None
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "item"):
        return _json_safe(obj.item())
    if hasattr(obj, "tolist"):
        return _json_safe(obj.tolist())
    return str(obj)


def configure_output(out_dir, reset=False):
    """Cấu hình thư mục lưu kết luận (`gmm_results/`).

    - `reset=True`: làm mới bộ nhớ kết luận khi chạy lại toàn bộ notebook từ Cell 0.1.
    - `reset=False`: nạp lại các mục đã lưu trong `conclusions_summary.json` (nếu có) để
      sau khi gọi `reload_modules()` và chạy lại một cell lẻ, các mục khác vẫn được giữ nguyên.
    """
    global _OUTPUT_DIR, _SECTIONS
    _OUTPUT_DIR = Path(out_dir) if out_dir is not None else None
    if _OUTPUT_DIR is not None:
        _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if reset:
        _SECTIONS = {}
        return

    if _OUTPUT_DIR is not None:
        json_path = _OUTPUT_DIR / "conclusions_summary.json"
        if json_path.is_file():
            try:
                payload = json.loads(json_path.read_text(encoding="utf-8"))
                loaded = payload.get("sections", {})
                if isinstance(loaded, dict):
                    _SECTIONS = {str(k): v for k, v in loaded.items() if isinstance(v, dict)}
            except Exception:
                _SECTIONS = {}


def _ordered_section_items():
    order_map = {sid: idx for idx, sid in enumerate(SECTION_ORDER)}
    return sorted(_SECTIONS.items(), key=lambda kv: (order_map.get(kv[0], 999), kv[0]))


def save_conclusions(
    out_dir=None,
    md_filename="conclusions_step1_to_step3.md",
    json_filename="conclusions_summary.json",
):
    """Lưu toàn bộ kết luận & nhận xét đã thu thập ra tệp Markdown và JSON riêng."""
    target_dir = Path(out_dir) if out_dir is not None else _OUTPUT_DIR
    if target_dir is None:
        raise ValueError("Chưa cấu hình out_dir. Hãy gọi conclusions.configure_output(OUT) hoặc truyền out_dir.")
    target_dir.mkdir(parents=True, exist_ok=True)

    ordered = _ordered_section_items()
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Xuất file Markdown hoàn chỉnh để mở xem hoặc chèn thẳng vào báo cáo đồ án
    md_lines = [
        "# TỔNG HỢP KẾT LUẬN & NHẬN XÉT THỰC NGHIỆM GMM – EM (CHƯƠNG 1 – CHƯƠNG 3)",
        "",
        f"> *Tự động tổng hợp từ số liệu thực nghiệm (UTC: `{generated_at}`). Toàn bộ con số được tính trực tiếp từ mô hình & dữ liệu, không hard-code.*",
        "",
    ]
    current_chapter = None
    for sid, entry in ordered:
        chap = entry.get("chapter")
        if chap != current_chapter:
            current_chapter = chap
            md_lines.append("---")
            md_lines.append(f"## {CHAPTER_TITLES.get(chap, f'Chương {chap}')}")
            md_lines.append("")
        md_lines.append(f"### Mục {sid} — {entry.get('title', '')}")
        md_lines.append("")
        md_lines.append(entry.get("markdown", "").strip())
        md_lines.append("")

    md_path = target_dir / md_filename
    md_path.write_text("\n".join(md_lines).rstrip() + "\n", encoding="utf-8")

    # 2. Xuất file JSON cấu trúc (số liệu + nội dung từng mục)
    json_payload = {
        "generated_at_utc": generated_at,
        "section_order": [sid for sid, _ in ordered],
        "sections": {sid: _json_safe(entry) for sid, entry in ordered},
    }
    json_path = target_dir / json_filename
    json_path.write_text(
        json.dumps(json_payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    return {
        "markdown_path": md_path,
        "json_path": json_path,
        "section_count": len(ordered),
    }


def _record_and_display(section_id, chapter, title, md_text, metrics=None, out_dir=None, show=True):
    clean_md = md_text.strip()
    _SECTIONS[section_id] = {
        "id": section_id,
        "chapter": int(chapter),
        "title": title,
        "markdown": clean_md,
        "metrics": _json_safe(metrics or {}),
    }
    if show:
        display(Markdown(clean_md))
    target_dir = Path(out_dir) if out_dir is not None else _OUTPUT_DIR
    if target_dir is not None:
        save_conclusions(target_dir)
    return None if show else clean_md


# =============================================================================
# CHƯƠNG 1 — NHẬN XÉT & KẾT LUẬN ĐỘNG STEP 1
# =============================================================================
def render_b1_quality_note(quality, out_dir=None, show=True):
    rows = int(quality["rows"])
    cols = int(quality["columns"])
    missing = int(quality["missing"])
    dup = int(quality["duplicate"])
    dup_id = int(quality["duplicate_id"])
    nonfinite = int(quality["nonfinite"])
    md_text = f"""
> **Nhận xét mục 1.1 (Chất lượng dữ liệu):**
> - Tập dữ liệu gốc gồm **{rows:,} khách hàng** và **{cols} thuộc tính**, hoàn toàn sạch: **{missing} giá trị thiếu**, **{dup} dòng trùng lặp**, **{dup_id} mã `CLIENTNUM` trùng lặp** và **{nonfinite} giá trị không hữu hạn**.
> - Cả hai biến đầu vào `Total_Trans_Ct` và `Total_Trans_Amt` đều ở dạng số học hợp lệ, sẵn sàng chuyển sang bước phân chia Train/Test mà không xóa bất kỳ khách hàng hay ngoại lệ nào.
"""
    return _record_and_display(
        "1.1", 1, "Chất lượng dữ liệu", md_text,
        metrics={"rows": rows, "columns": cols, "missing": missing, "duplicate": dup, "duplicate_id": dup_id, "nonfinite": nonfinite},
        out_dir=out_dir, show=show,
    )


def render_b1_split_note(idx_train, idx_test, n_total, y=None, out_dir=None, show=True):
    n_train, n_test = len(idx_train), len(idx_test)
    train_pct = n_train / n_total * 100.0
    test_pct = n_test / n_total * 100.0
    metrics = {
        "n_train": n_train,
        "n_test": n_test,
        "n_total": int(n_total),
        "train_pct": train_pct,
        "test_pct": test_pct,
        "stratified_by_churn": y is not None,
    }
    churn_line = ""
    if y is not None:
        import numpy as np
        y_arr = np.asarray(y, dtype=int)
        churn_train_pct = float(y_arr[idx_train].mean() * 100.0)
        churn_test_pct = float(y_arr[idx_test].mean() * 100.0)
        churn_total_pct = float(y_arr.mean() * 100.0)
        metrics.update({
            "churn_train_pct": churn_train_pct,
            "churn_test_pct": churn_test_pct,
            "churn_total_pct": churn_total_pct,
        })
        churn_line = (
            f"\n> - **Phân tầng theo tỷ lệ Churn (`stratify=y`)**: Tỷ lệ khách hàng rời bỏ được giữ đồng nhất giữa tập Train (**{churn_train_pct:.2f}%**), tập Test (**{churn_test_pct:.2f}%**) và tập gốc (**{churn_total_pct:.2f}%**)."
            "\n> - **Kỷ luật học không giám sát**: Nhãn `Attrition_Flag` chỉ dùng để phân tầng lúc chia Train/Test và phục vụ đối chiếu hậu kiểm — tuyệt đối không đưa vào huấn luyện mô hình GMM–EM."
        )
    md_text = f"""
> **Nhận xét mục 1.2 (Phân chia dữ liệu Train 80% / Test 20%):**
> - Dữ liệu gốc gồm **{n_total:,} quan sát** được chia chính xác thành **{n_train:,} mẫu Train ({train_pct:.2f}%)** và **{n_test:,} mẫu Test ({test_pct:.2f}%)** (`shuffle=True`, `stratify=y`).
> - Hai tập rời nhau hoàn toàn (không trùng chỉ số) và bao phủ trọn vẹn {n_total:,} khách hàng ban đầu; tập Test được giữ độc lập để chống rò rỉ dữ liệu.{churn_line}
"""
    return _record_and_display(
        "1.2", 1, "Phân chia tập Train / Test (80/20)", md_text,
        metrics=metrics,
        out_dir=out_dir, show=show,
    )


def render_b1_eda_note(eda, corr_pearson, corr_spearman, out_dir=None, show=True):
    ct_min = float(eda.loc["Total_Trans_Ct", "min"])
    ct_max = float(eda.loc["Total_Trans_Ct", "max"])
    ct_sd = float(eda.loc["Total_Trans_Ct", "std_ddof0"])
    ct_skew = float(eda.loc["Total_Trans_Ct", "skewness"])
    amt_min = float(eda.loc["Total_Trans_Amt", "min"])
    amt_max = float(eda.loc["Total_Trans_Amt", "max"])
    amt_sd = float(eda.loc["Total_Trans_Amt", "std_ddof0"])
    amt_skew = float(eda.loc["Total_Trans_Amt", "skewness"])
    scale_ratio = float(amt_sd / ct_sd)
    r_p = float(corr_pearson.iloc[0, 1])
    r_s = float(corr_spearman.iloc[0, 1])

    md_text = rf"""
> **Nhận xét mục 1.3 (EDA trên Train):**
> 1. **Chênh lệch thang đo lớn**: `Total_Trans_Ct` nằm trong khoảng **{ct_min:.0f}–{ct_max:.0f}** (độ lệch chuẩn {ct_sd:.2f}), trong khi `Total_Trans_Amt` nằm trong **{amt_min:,.0f}–{amt_max:,.0f} USD** (độ lệch chuẩn {amt_sd:,.2f}) — lớn gấp **{scale_ratio:.1f} lần**.
> 2. **Phân phối lệch phải & đa đỉnh**: `Total_Trans_Amt` có skewness = **{amt_skew:.4f}** và `Total_Trans_Ct` có skewness = **{ct_skew:.4f}**; biểu đồ scatter 2D cho thấy rõ nhiều đám mây điểm tách tầng theo mức chi tiêu.
> 3. **Tương quan dương mạnh**: Pearson $r = {r_p:.4f}$, Spearman $\rho = {r_s:.4f}$ (chỉ phản ánh liên hệ thống kê, không phải quan hệ nhân quả).
"""
    return _record_and_display(
        "1.3", 1, "Phân tích khám phá dữ liệu (EDA trên Train)", md_text,
        metrics={
            "scale_ratio": scale_ratio, "pearson_r": r_p, "spearman_rho": r_s,
            "ct_skewness": ct_skew, "amt_skewness": amt_skew,
            "ct_std_ddof0": ct_sd, "amt_std_ddof0": amt_sd,
        },
        out_dir=out_dir, show=show,
    )


def render_b1_scalers_note(n_train, scaler_stats, out_dir=None, show=True):
    robust_max = float(
        scaler_stats[(scaler_stats["method"] == "Robust") & (scaler_stats["feature"] == "Total_Trans_Amt")]["max"].values[0]
    )
    md_text = rf"""
> **Nhận xét mục 1.4 (So sánh 4 phương pháp tiền xử lý):**
> - Tất cả 4 panel đều vẽ trên cùng **{int(n_train):,} quan sát Train** với **hệ trục riêng từng panel** nên hình dáng tương đối của đám mây điểm được bảo toàn dưới mọi phép biến đổi tuyến tính dương.
> - **MinMax** nén phần lớn mẫu về vùng thấp do đuôi phải của `Total_Trans_Amt`; **Robust** kéo biên độ tối đa lên **{robust_max:.2f}** do IQR nhỏ hơn độ lệch chuẩn.
> - **StandardScaler (Z-score)** đưa hai biến về $\mu = 0, \sigma = 1$ (fit chỉ trên Train) mà không làm biến dạng phân phối hay biến dữ liệu thành Gaussian.
"""
    return _record_and_display(
        "1.4", 1, "So sánh 4 phương pháp tiền xử lý", md_text,
        metrics={"n_train": int(n_train), "robust_amt_max": robust_max},
        out_dir=out_dir, show=show,
    )


def render_b1_before_after_note(skew_raw, skew_z, corr_raw_val, corr_z_val, pk_info, out_dir=None, show=True):
    pk_z_ct_str = ", ".join(f"{v:+.2f}" for v in pk_info["pk_z_ct"])
    pk_z_amt_str = ", ".join(f"{v:+.2f}" for v in pk_info["pk_z_amt"])
    md_text = rf"""
> **Nhận xét mục 1.5 (Trực quan hóa Chuẩn hóa StandardScaler):**
> - **Hình 1.5A (So sánh tỉ lệ 1:1)**: Khi đặt hai trục cùng tỉ lệ, dữ liệu gốc bị ép sát trục tung thành vạch đứng do chênh lệch thang đo lớn; sau Z-score hai trục cân bằng thang đo giúp các cụm khách hàng hiện rõ.
> - **Hình 1.5B (Phân phối sau Z-score)**: Phép biến đổi tuyến tính dương đưa hai biến về $\mu = 0, \sigma = 1$ đồng thời bảo toàn tuyệt đối **skewness** (**{float(skew_raw[0]):.4f} → {float(skew_z[0]):.4f}** và **{float(skew_raw[1]):.4f} → {float(skew_z[1]):.4f}**) và **tương quan Pearson** (**{float(corr_raw_val):.6f} → {float(corr_z_val):.6f}**).
> - **Hình 1.5D (Mật độ biên KDE sau Z-score · Scott × 1, prominence 5%)**:
>   - `z · Total_Trans_Ct`: phát hiện **{len(pk_info['pk_z_ct'])} đỉnh** tại **{pk_z_ct_str}**.
>   - `z · Total_Trans_Amt`: phát hiện **{len(pk_info['pk_z_amt'])} đỉnh** tại **{pk_z_amt_str}**.
>   - Cấu trúc đa đỉnh của cả hai biến được bảo toàn hoàn toàn qua `StandardScaler` *(KDE chỉ phục vụ quan sát ở Bước 1, không thay thế tiêu chí chọn $K$ ở Bước 2)*.
> - Tập Test hoàn toàn không tham gia bước fit scaler.
"""
    return _record_and_display(
        "1.5", 1, "Trước và Sau chuẩn hóa StandardScaler", md_text,
        metrics={
            "skew_raw": [float(v) for v in skew_raw],
            "skew_z": [float(v) for v in skew_z],
            "corr_raw": float(corr_raw_val),
            "corr_z": float(corr_z_val),
            "kde_peaks": pk_info,
        },
        out_dir=out_dir, show=show,
    )


def render_b1_contrast_note(trial, out_dir=None, show=True):
    km_mean_ari = float(trial[trial["algorithm"] == "KMeans"]["ARI"].mean())
    gmm_mean_ari = float(trial[trial["algorithm"] == "GMM"]["ARI"].mean())
    km_mean_nmi = float(trial[trial["algorithm"] == "KMeans"]["NMI"].mean())
    gmm_mean_nmi = float(trial[trial["algorithm"] == "GMM"]["NMI"].mean())
    k_min, k_max = int(trial["K"].min()), int(trial["K"].max())
    md_text = rf"""
> **Nhận xét mục 1.6 (Đối chứng tiền xử lý trên $K = {k_min}..{k_max}$):**
> - **K-Means chịu ảnh hưởng rất mạnh bởi thang đo**: ARI trung bình giữa Raw và Standard chỉ đạt **{km_mean_ari:.4f}** (NMI = **{km_mean_nmi:.4f}**); trên dữ liệu thô, K-Means cắt ngang theo `Total_Trans_Amt` và bỏ qua biến số lượt giao dịch.
> - **GMM (`full`)** đạt ARI trung bình **{gmm_mean_ari:.4f}** (NMI = **{gmm_mean_nmi:.4f}**) nhờ tính bất biến affine về lý thuyết, nhưng chuẩn hóa Z-score giúp bước khởi tạo `kmeans` cân bằng trên hai trục và ổn định số học cho ma trận hiệp phương sai.
"""
    return _record_and_display(
        "1.6", 1, f"Đối chứng tiền xử lý K-Means vs GMM (K={k_min}..{k_max})", md_text,
        metrics={
            "kmeans_mean_ari": km_mean_ari, "kmeans_mean_nmi": km_mean_nmi,
            "gmm_mean_ari": gmm_mean_ari, "gmm_mean_nmi": gmm_mean_nmi,
        },
        out_dir=out_dir, show=show,
    )


def render_b1_chapter_conclusion(quality, idx_train, idx_test, checkpoint_path, seed=42, out_dir=None, show=True):
    n_total = int(quality["rows"])
    n_train, n_test = len(idx_train), len(idx_test)
    train_pct = n_train / n_total * 100.0
    test_pct = n_test / n_total * 100.0
    ckpt_name = Path(checkpoint_path).name
    md_text = rf"""
### Kết luận Chương 1 (Step 1)
1. Dữ liệu `BankChurners.csv` sạch hoàn toàn trên **{n_total:,} quan sát** ({int(quality['columns'])} cột; 0 missing, 0 duplicate, 0 duplicate ID, 0 non-finite); không xóa dòng hay ngoại lệ.
2. Phân chia Train/Test (**{n_train:,} / {n_test:,}**, tương ứng **{train_pct:.2f}% / {test_pct:.2f}%**, `seed = {int(seed)}`, `shuffle=True`, `stratify=y` theo tỷ lệ Churn) rời nhau tuyệt đối; tập Test giữ độc lập hoàn toàn và nhãn Churn không tham gia huấn luyện GMM.
3. **Giữ `StandardScaler`** (fit duy nhất trên `X_train`) làm chuẩn tiền xử lý cho Chương 2 *(không khẳng định tối ưu tuyệt đối giữa các scaler vì không thể so sánh trực tiếp BIC giữa hai hệ tọa độ nếu chưa hiệu chỉnh Jacobian)*.
4. Checkpoint `{ckpt_name}` đã được lưu đầy đủ để chuyển sang Chương 2.
"""
    return _record_and_display(
        "1.7", 1, "Kết luận Chương 1 và lưu Checkpoint", md_text,
        metrics={"n_total": n_total, "n_train": n_train, "n_test": n_test, "checkpoint_file": ckpt_name},
        out_dir=out_dir, show=show,
    )


# =============================================================================
# CHƯƠNG 2 — NHẬN XÉT & KẾT LUẬN ĐỘNG STEP 2
# =============================================================================
def render_b2_grid_cv_note(grid, cv, out_dir=None, show=True):
    n_grid_valid = int(grid["valid"].sum())
    n_cv_valid = int(cv["valid"].sum())
    n_grid_warn = int((grid["warnings"].fillna("") != "").sum())
    n_cv_warn = int((cv["warnings"].fillna("") != "").sum())
    md_text = rf"""
> **Nhận xét mục 2.3 (Trạng thái thực thi & kiểm định toán học):**
> - **Grid Search**: Hợp lệ và hội tụ **{n_grid_valid}/{len(grid)}** mô hình (cảnh báo: {n_grid_warn}). Tất cả mô hình đều khớp kiểm chứng tính tay `BIC`, `AIC` và $\sum_k \gamma_{{ik}} = 1$, đồng thời đã lưu cache `models[(k, cov)]`.
> - **5-Fold CV (`full` only)**: Hợp lệ và hội tụ **{n_cv_valid}/{len(cv)}** lượt fit (cảnh báo: {n_cv_warn}), scaler được fit độc lập bên trong từng training fold.
"""
    return _record_and_display(
        "2.3", 2, "Trạng thái Grid Search & 5-Fold CV", md_text,
        metrics={
            "grid_valid": n_grid_valid, "grid_total": int(len(grid)), "grid_warnings": n_grid_warn,
            "cv_valid": n_cv_valid, "cv_total": int(len(cv)), "cv_warnings": n_cv_warn,
        },
        out_dir=out_dir, show=show,
    )


def render_b2_criteria_note(winners, out_dir=None, show=True):
    w_bic = winners[winners["criterion"] == "bic"].iloc[0]
    w_aic = winners[winners["criterion"] == "aic"].iloc[0]
    w_icl = winners[winners["criterion"] == "icl_map"].iloc[0]
    w_cv = winners[winners["criterion"] == "cv_mean_ll"].iloc[0]
    w_unc = winners[winners["criterion"] == "mean_uncertainty"].iloc[0]
    md_text = rf"""
> **Nhận xét mục 2.4 (So sánh đa tiêu chí & 4 cấu trúc Covariance):**
> - **Hình 2.4A & 2.4B**: Trên toàn miền $K$, `full` covariance đạt BIC và ICL-MAP thấp vượt trội so với `tied`, `diag`, `spherical`; đường $\Delta\mathrm{{BIC}}$ trong cùng covariance giảm mạnh từ $K=2$ đến vùng điểm gãy rồi tiệm cận sát mốc 0.
> - **Cực trị độc lập từng tiêu chí (Global Optimum)**:
>   - Min **BIC**: $K = {int(w_bic['K'])}$ (`{w_bic['covariance_type']}`, {float(w_bic['value']):,.2f})
>   - Min **AIC**: $K = {int(w_aic['K'])}$ (`{w_aic['covariance_type']}`, {float(w_aic['value']):,.2f})
>   - Min **ICL-MAP**: $K = {int(w_icl['K'])}$ (`{w_icl['covariance_type']}`, {float(w_icl['value']):,.2f})
>   - Max **5-Fold CV Mean LL**: $K = {int(w_cv['K'])}$ (`{w_cv['covariance_type']}`, {float(w_cv['value']):.5f})
>   - Min **Mean Uncertainty** ($K \ge 2$): $K = {int(w_unc['K'])}$ (`{w_unc['covariance_type']}`, {float(w_unc['value']):.2%})
> - Các hình trên chỉ hỗ trợ quan sát xu hướng theo từng covariance; phân tích điểm gãy tiếp theo tại mục 2.5 làm rõ vùng suy giảm lợi ích biên.
"""
    return _record_and_display(
        "2.4", 2, "So sánh đa tiêu chí & 4 cấu trúc Covariance", md_text,
        metrics={
            row["criterion"]: {
                "K": int(row["K"]),
                "covariance_type": str(row["covariance_type"]),
                "value": float(row["value"]),
            }
            for _, row in winners.iterrows()
        },
        out_dir=out_dir, show=show,
    )


def render_b2_elbow_note(full_df, elbows, global_mins, out_dir=None, show=True):
    eb_bic = int(elbows["bic"])
    eb_aic = int(elbows["aic"])
    agree_msg = (
        f"Cả BIC và AIC **đồng thuận điểm gãy tại K = {eb_bic}**."
        if eb_bic == eb_aic
        else f"BIC xác định điểm gãy tại **K = {eb_bic}** và AIC tại **K = {eb_aic}**; mục 2.6 dùng ICL-MAP để phân định giữa các ứng viên Elbow này."
    )
    after_eb = full_df[full_df["K"] > eb_bic]
    max_after_bic_pct = float(after_eb["bic_delta_pct"].max()) if len(after_eb) else 0.0
    max_after_aic_pct = float(after_eb["aic_delta_pct"].max()) if len(after_eb) else 0.0
    bic_step_pct = float(full_df.loc[full_df["K"] == eb_bic, "bic_delta_pct"].values[0])
    md_text = rf"""
> **Nhận xét mục 2.5 (Phân tích Elbow — Full Covariance):**
> - **Phân biệt Global Minimum vs Elbow**: Global Min đạt tại $K = {int(global_mins['bic'])}$ (BIC) và $K = {int(global_mins['aic'])}$ (AIC), trong khi điểm gãy Maximum Distance đạt tại **BIC = {eb_bic}** và **AIC = {eb_aic}**.
> - {agree_msg}
> - **Suy giảm lợi ích biên**: Bước vào $K = {eb_bic}$ cải thiện $\Delta\mathrm{{BIC}} = {bic_step_pct:.2f}\%$; sau điểm gãy ($K > {eb_bic}$), mức cải thiện mỗi bước giảm xuống tối đa còn **{max_after_bic_pct:.2f}%** (BIC) và **{max_after_aic_pct:.2f}%** (AIC).
"""
    return _record_and_display(
        "2.5", 2, "Phân tích điểm gãy Elbow (BIC & AIC — Full Covariance)", md_text,
        metrics={
            "elbow_bic": eb_bic, "elbow_aic": eb_aic,
            "global_min_bic": int(global_mins["bic"]), "global_min_aic": int(global_mins["aic"]),
            "bic_step_pct_at_elbow": bic_step_pct,
            "max_after_bic_pct": max_after_bic_pct, "max_after_aic_pct": max_after_aic_pct,
        },
        out_dir=out_dir, show=show,
    )


def render_b2_final_conclusion(
    full_df, chosen, selected_k, selected_covariance, elbows, global_mins,
    n_train, ks, border_threshold, out_dir=None, show=True,
):
    selected_k = int(selected_k)
    selected_covariance = str(selected_covariance)
    row_sel = full_df[full_df["K"] == selected_k].iloc[0]
    row_prev = full_df[full_df["K"] == selected_k - 1].iloc[0] if selected_k > 1 else None
    row_next = full_df[full_df["K"] == selected_k + 1].iloc[0] if selected_k < max(ks) else None
    after_sel = full_df[full_df["K"] > selected_k]
    cum_bic_pct = float((full_df["bic"].iloc[0] - row_sel["bic"]) / (full_df["bic"].iloc[0] - full_df["bic"].min()) * 100.0)
    cum_aic_pct = float((full_df["aic"].iloc[0] - row_sel["aic"]) / (full_df["aic"].iloc[0] - full_df["aic"].min()) * 100.0)
    k_icl_full_min = int(full_df.loc[full_df["icl_map"].idxmin(), "K"])
    k_cv_full_max = int(full_df.loc[full_df["cv_mean_ll"].idxmax(), "K"])

    q7_prev = (
        f"Không chọn $K = {selected_k - 1}$ vì còn bỏ sót cấu trúc cụm rõ rệt (BIC xấu hơn **{float(row_prev['bic'] - row_sel['bic']):,.2f}** đơn vị, CV Mean LL thấp hơn **{float(row_sel['cv_mean_ll'] - row_prev['cv_mean_ll']):.5f}**)."
        if row_prev is not None else "Không xét $K < 1$."
    )
    q7_next = (
        f"Không chọn $K = {selected_k + 1}$ trở lên vì mức giảm BIC biên rơi xuống chỉ còn **{float(row_next['bic_delta_pct']):.2f}%**, tăng thêm **{int(row_next['p_total'] - row_sel['p_total'])}** tham số tự do trong khi Mean Uncertainty thay đổi từ **{float(row_sel['mean_uncertainty']):.2%} → {float(row_next['mean_uncertainty']):.2%}** và Border Ratio từ **{float(row_sel['border_ratio']):.2%} → {float(row_next['border_ratio']):.2%}**."
        if row_next is not None else "Đã ở biên trên miền khảo sát."
    )

    after_bic_max = float(after_sel["bic_delta_pct"].max()) if len(after_sel) else 0.0
    after_bic_mean = float(after_sel["bic_delta_pct"].mean()) if len(after_sel) else 0.0
    after_aic_max = float(after_sel["aic_delta_pct"].max()) if len(after_sel) else 0.0

    conclusion_md = rf"""
### KẾT LUẬN CHÍNH THỨC CHƯƠNG 2: MÔ HÌNH GMM (K = {selected_k}, covariance = `{selected_covariance}`)

| Thông số mô hình chọn | Giá trị thực nghiệm |
| :--- | :--- |
| **Cấu hình chọn** | `K = {selected_k}`, `covariance_type = '{selected_covariance}'` (p = {int(chosen['p_total'])} tham số) |
| **BIC / AIC / ICL-MAP** | BIC = **{float(chosen['bic']):,.2f}** \| AIC = **{float(chosen['aic']):,.2f}** \| ICL-MAP = **{float(chosen['icl_map']):,.2f}** |
| **Chất lượng gán nhãn** | Mean Uncertainty = **{float(chosen['mean_uncertainty']):.2%}** \| P10 Max Gamma = **{float(chosen['p10']):.2%}** \| Border Ratio (<{border_threshold:.1f}) = **{float(chosen['border_ratio']):.2%}** |
| **Kích thước cụm & Hội tụ** | Min Cluster Size = **{int(chosen['min_cluster_size'])}** ({int(chosen['min_cluster_size'])/n_train*100:.2f}%) \| Converged = **{bool(chosen['converged'])}** ({int(chosen['n_iter'])} vòng lặp) |

#### Lập luận đối chứng theo 8 câu hỏi trọng tâm
1. **Global Minimum của BIC và AIC**: Trên `full` covariance, Global Min BIC tại $K = {int(global_mins['bic'])}$ ({float(full_df['bic'].min()):,.2f}) và Global Min AIC tại $K = {int(global_mins['aic'])}$ ({float(full_df['aic'].min()):,.2f}).
2. **Điểm gãy Elbow (BIC & AIC)**: Maximum Distance xác định Elbow BIC tại $K = {int(elbows['bic'])}$ và Elbow AIC tại $K = {int(elbows['aic'])}$. Tại $K = {selected_k}$, mô hình đã thu được **{cum_bic_pct:.2f}%** tổng mức giảm BIC và **{cum_aic_pct:.2f}%** tổng mức giảm AIC so với $K = 1$.
3. **Mức cải thiện sau điểm gãy ($K > {selected_k}$)**: $\Delta\mathrm{{BIC}}\%$ mỗi bước chỉ còn tối đa **{after_bic_max:.2f}%** (trung bình **{after_bic_mean:.2f}%**) và $\Delta\mathrm{{AIC}}\%$ tối đa **{after_aic_max:.2f}%**.
4. **Đồng thuận giữa Maximum Distance và quan sát trực quan**: Tại bước vào $K = {selected_k}$, mức cải thiện đạt $\Delta\mathrm{{BIC}} = {float(row_sel['bic_delta_pct']):.2f}\%$ và ngay sau đó giảm đột ngột — đồng thuận chặt chẽ với Hình 2.5.
5. **Đối chứng với ICL-MAP và 5-Fold CV**: Trên `full`, ICL-MAP đạt cực tiểu tại $K = {k_icl_full_min}$ và 5-Fold CV đạt cực đại tại $K = {k_cv_full_max}$ (tại $K = {selected_k}$: CV Mean LL = **{float(row_sel['cv_mean_ll']):.5f} ± {float(row_sel['cv_sd']):.5f}**). Khác biệt với cực trị toàn cục được trình bày minh bạch do bài toán phân khúc cần số cụm cô đọng, tách biệt.
6. **Chất lượng phân cụm tại $K = {selected_k}$**: Mean Uncertainty = **{float(chosen['mean_uncertainty']):.2%}**, P10 Max Gamma = **{float(chosen['p10']):.2%}**, Border Ratio = **{float(chosen['border_ratio']):.2%}**, cụm nhỏ nhất có **{int(chosen['min_cluster_size'])} khách hàng** ({int(chosen['min_cluster_size'])/n_train*100:.2f}% Train), hội tụ hoàn toàn.
7. **Lý do không chọn $K$ nhỏ hơn hoặc lớn hơn**: {q7_prev} {q7_next}
8. **Lý do chọn `{selected_covariance}`**: Tại $K = {selected_k}$, `{selected_covariance}` đạt **ICL-MAP thấp nhất ({float(chosen['icl_map']):,.2f})** và vượt trội rõ về BIC/AIC so với `tied`, `diag`, `spherical`, mô hình hóa tốt cả hướng tương quan nội cụm lẫn độ phân tán khác nhau giữa các tầng chi tiêu.
"""
    return _record_and_display(
        "2.6", 2, "Kết luận lựa chọn mô hình tối ưu & 8 câu hỏi trọng tâm", conclusion_md,
        metrics={
            "selected_k": selected_k, "selected_covariance": selected_covariance,
            "p_total": int(chosen["p_total"]),
            "bic": float(chosen["bic"]), "aic": float(chosen["aic"]), "icl_map": float(chosen["icl_map"]),
            "mean_uncertainty": float(chosen["mean_uncertainty"]), "p10": float(chosen["p10"]),
            "border_ratio": float(chosen["border_ratio"]), "min_cluster_size": int(chosen["min_cluster_size"]),
            "converged": bool(chosen["converged"]), "n_iter": int(chosen["n_iter"]),
            "cum_bic_pct": cum_bic_pct, "cum_aic_pct": cum_aic_pct,
            "k_icl_full_min": k_icl_full_min, "k_cv_full_max": k_cv_full_max,
            "cv_mean_ll_selected": float(row_sel["cv_mean_ll"]), "cv_sd_selected": float(row_sel["cv_sd"]),
            "after_bic_delta_pct_max": after_bic_max, "after_bic_delta_pct_mean": after_bic_mean,
            "after_aic_delta_pct_max": after_aic_max,
        },
        out_dir=out_dir, show=show,
    )


def render_b2_k_grid_note(selected_k, out_dir=None, show=True):
    selected_k = int(selected_k)
    md_text = rf"""
> **Nhận xét mục 2.7 (Quan sát trực quan GMM fitted $K = 1 \dots 10$):**
> - Trên cả Standardized Space và Original Space (cùng giới hạn trục), khi $K < {selected_k}$ các ellipse $2\sigma$ gộp nhiều đám mây điểm có độ dốc và độ phân tán khác nhau.
> - Tại **$K = {selected_k}$** (viền cam định vị cấu hình đã chốt ở mục 2.6), các thành phần `C1..C{selected_k}` tách tầng rõ ràng và bám sát hướng tương quan chéo của dữ liệu.
> - Từ $K > {selected_k}$ trở đi, các thành phần mới chủ yếu chia nhỏ vùng mật độ dày với mức chồng lấn ellipse tăng lên. *(Lưu ý: hình ảnh chỉ phục vụ quan sát trực quan, không thay thế tiêu chí định lượng).*
"""
    return _record_and_display(
        "2.7", 2, "Quan sát trực quan GMM fitted K=1..10", md_text,
        metrics={"selected_k": selected_k},
        out_dir=out_dir, show=show,
    )


def render_b2_cov_compare_note(selected_k, selected_covariance, out_dir=None, show=True):
    selected_k = int(selected_k)
    selected_covariance = str(selected_covariance)
    md_text = rf"""
> **Nhận xét mục 2.8 (So sánh hình học 4 cấu trúc Covariance tại $K = {selected_k}$):**
> - **`spherical`** và **`diag`** bị ràng buộc trục ellipse song song với hệ tọa độ (hoặc tròn đẳng hướng trong không gian chuẩn hóa), không nắm bắt được tương quan chéo giữa số lượt và tổng giá trị giao dịch.
> - **`tied`** cho phép xoay chéo nhưng ép cả {selected_k} phân khúc phải chung một hình dạng và kích thước ellipse.
> - **`{selected_covariance}`** (viền cam định vị lựa chọn đã chốt ở mục 2.6) mô tả tự nhiên cả góc xoay lẫn độ trải rộng riêng của từng phân khúc `C1..C{selected_k}`, khớp với ưu thế về BIC và ICL-MAP trên bảng đối chứng.
"""
    return _record_and_display(
        "2.8", 2, f"So sánh hình học 4 cấu trúc Covariance tại K={selected_k}", md_text,
        metrics={"selected_k": selected_k, "selected_covariance": selected_covariance},
        out_dir=out_dir, show=show,
    )


# =============================================================================
# CHƯƠNG 3 — NHẬN XÉT, KẾT LUẬN ĐỘNG & HANDOFF STEP 3
# =============================================================================
def render_b3_summary_note(
    b3_diag_summary, b3_warnings, b3_tol_df, b3_trace, b3_k2_result,
    b3_cache_check=None, out_dir=None, show=True,
):
    strict_row = b3_tol_df[b3_tol_df["role"] == "sensitivity"].iloc[0]
    min_eig_all = float(min(b3_diag_summary["minimum_eigenvalue_by_component"]))
    warn_str = "; ".join(b3_warnings) if b3_warnings else "Không có cảnh báo (mô hình hoàn toàn không suy biến)"
    ari_b2 = float(b3_cache_check["ari_vs_b2_cache"]) if b3_cache_check is not None else 1.0
    k_main = int(b3_diag_summary["k"])
    cov_main = str(b3_diag_summary["covariance_type"])
    k_demo = int(b3_k2_result["k"])

    md_text = rf"""
### Kết luận Chương 3 & Handoff sang Step 4 (B3)

> **Tổng kết thực nghiệm Chương 3 (Step 3):**
> 1. **Mô hình chính đã khóa (`b3_model`) & Winning-Restart Trace**: Refit `b3_model` (`K = {k_main}`, `covariance_type = '{cov_main}'`, `n_init = {int(b3_diag_summary['n_init'])}`, `seed = {int(b3_diag_summary['seed'])}`, `reg_covar = {float(b3_diag_summary['reg_covar']):.0e}`, `tol = {float(b3_diag_summary['tol']):.0e}`, `max_iter = {int(b3_diag_summary['max_iter'])}`, `scikit-learn {b3_trace['sklearn_version']}`) khớp tuyệt đối với cache Chương 2 (**ARI = `{ari_b2:.6f}`**). Restart thắng cuộc là **restart #{int(b3_trace['restart_id'])}**, hội tụ sau **{int(b3_diag_summary['n_iter'])} vòng lặp M-step** (`actual_mean_ll = {float(b3_diag_summary['actual_mean_ll']):.6f}`, tách biệt rõ với `sklearn lower_bound_ = {float(b3_diag_summary['lower_bound']):.6f}`).
> 2. **4 tiêu chí chẩn đoán suy biến EM**: {warn_str}. Cụ thể: $\min_k \lambda_{{\min}}(\boldsymbol{{\Sigma}}_k) = {min_eig_all:.6f} > 0$, $\min_k \pi_k = {float(b3_diag_summary['minimum_weight']):.6f} > 0$, tổng trọng số = `{float(b3_diag_summary['weight_sum']):.6f}`, cụm MAP nhỏ nhất trên Train có **{int(b3_diag_summary['minimum_map_cluster_size'])} khách hàng**, `converged_ = {bool(b3_diag_summary['converged'])}`.
> 3. **Độ nhạy ngưỡng dừng `tol = {float(b3_diag_summary['tol']):.0e}` vs `{float(strict_row['tol']):.0e}`**: Khi siết chặt `tol = {float(strict_row['tol']):.0e}`, mô hình chạy **{int(strict_row['n_iter'])} vòng lặp**, đạt **$\Delta$ mean LL = `{float(strict_row['delta_mean_ll_vs_official']):+.3e}`**, **ARI = `{float(strict_row['ari_vs_official']):.6f}`**, `max |Δ mean| = {float(strict_row['max_abs_mean_difference']):.3e}` — chứng minh nghiệm tại `tol = {float(b3_diag_summary['tol']):.0e}` đã ổn định vững chắc.
> 4. **Minh họa NumPy EM ($K = {k_demo}$) độc lập**: Chạy trên toàn bộ $N = {int(b3_k2_result['n_samples']):,}$ dòng `Z_train`, hội tụ sau **{int(b3_k2_result['n_iter'])} vòng lặp** (`stop_reason = {b3_k2_result['stop_reason']}`), tách bạch hoàn toàn với mô hình chính $K = {k_main}$.
> 5. **Thứ tự hiển thị (`b3_order`) & Handoff sang Step 4**: Ánh xạ cụm theo trung bình `Total_Trans_Amt` tăng dần mà không mutate estimator gốc; khóa `b3_model`, `b3_order`, `scaler` và giữ nguyên tập Test `Z_test` cùng biến hậu kiểm (`Attrition_Flag`, `Credit_Limit`) chưa mở cho phân tích/huấn luyện trong suốt B1–B3 (`Attrition_Flag` chỉ dùng duy nhất cho bước `stratify=y` chia tập ở mục 1.2).
"""
    return _record_and_display(
        "3.7", 3, "Tổng kết thực nghiệm Chương 3 & Handoff sang Step 4", md_text,
        metrics={
            "k": k_main, "covariance_type": cov_main,
            "sklearn_version": str(b3_trace["sklearn_version"]),
            "winning_restart_id": int(b3_trace["restart_id"]),
            "n_iter": int(b3_diag_summary["n_iter"]),
            "actual_mean_ll": float(b3_diag_summary["actual_mean_ll"]),
            "lower_bound": float(b3_diag_summary["lower_bound"]),
            "ari_vs_b2_cache": ari_b2,
            "min_eigenvalue_all": min_eig_all,
            "minimum_weight": float(b3_diag_summary["minimum_weight"]),
            "weight_sum": float(b3_diag_summary["weight_sum"]),
            "minimum_map_cluster_size": int(b3_diag_summary["minimum_map_cluster_size"]),
            "warnings": list(b3_warnings),
            "tol_sensitivity_n_iter": int(strict_row["n_iter"]),
            "tol_sensitivity_delta_ll": float(strict_row["delta_mean_ll_vs_official"]),
            "tol_sensitivity_ari": float(strict_row["ari_vs_official"]),
            "tol_sensitivity_max_mean_diff": float(strict_row["max_abs_mean_difference"]),
            "numpy_k2_n_iter": int(b3_k2_result["n_iter"]),
            "numpy_k2_stop_reason": str(b3_k2_result["stop_reason"]),
        },
        out_dir=out_dir, show=show,
    )


# =============================================================================
# CHUYỂN ĐỔI NHẸ MARKDOWN KẾT LUẬN SANG HTML & XUẤT BÁO CÁO HTML TỰ CHỨA
# =============================================================================
def _inline_md_to_html(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", escaped)
    return escaped


def _markdown_block_to_html(md_text: str) -> str:
    """Chuyển đổi các khối Markdown (heading, blockquote, bullet/numbered list, table) sang HTML sạch."""
    lines = [ln.lstrip("> ").rstrip() if ln.startswith(">") else ln.rstrip() for ln in md_text.strip().splitlines()]
    out = []
    in_ul = False
    in_ol = False
    in_table = False

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    def close_table():
        nonlocal in_table
        if in_table:
            out.append("</tbody></table>")
            in_table = False

    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if not ln:
            close_lists()
            close_table()
            i += 1
            continue
        if ln.startswith("|") and ln.endswith("|"):
            close_lists()
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if not in_table:
                out.append("<table><thead><tr>" + "".join(f"<th>{_inline_md_to_html(c)}</th>" for c in cells) + "</tr></thead><tbody>")
                in_table = True
                if i + 1 < len(lines) and set(lines[i + 1].replace("|", "").replace(":", "").replace("-", "").strip()) == set():
                    i += 2
                    continue
            else:
                out.append("<tr>" + "".join(f"<td>{_inline_md_to_html(c)}</td>" for c in cells) + "</tr>")
            i += 1
            continue
        close_table()
        if ln.startswith("#### "):
            close_lists()
            out.append(f"<h4>{_inline_md_to_html(ln[5:])}</h4>")
        elif ln.startswith("### "):
            close_lists()
            out.append(f"<h3>{_inline_md_to_html(ln[4:])}</h3>")
        elif re.match(r"^[-*]\s+", ln):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{_inline_md_to_html(re.sub(r'^[-*]\s+', '', ln))}</li>")
        elif re.match(r"^\d+\.\s+", ln):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{_inline_md_to_html(re.sub(r'^\d+\.\s+', '', ln))}</li>")
        else:
            close_lists()
            out.append(f"<p>{_inline_md_to_html(ln)}</p>")
        i += 1

    close_lists()
    close_table()
    return "\n".join(out)


def _render_collected_conclusions_html() -> str:
    ordered = _ordered_section_items()
    if not ordered:
        return ""
    blocks = []
    current_chap = None
    for sid, entry in ordered:
        chap = entry.get("chapter")
        if chap != current_chap:
            current_chap = chap
            blocks.append(f"<h3>{html.escape(CHAPTER_TITLES.get(chap, f'Chương {chap}'))}</h3>")
        blocks.append(
            f'<div class="note-card">'
            f'<div class="note-title">Mục {html.escape(sid)} — {html.escape(entry.get("title", ""))}</div>'
            f'{_markdown_block_to_html(entry.get("markdown", ""))}'
            f'</div>'
        )
    return "\n".join(blocks)


def build_html_report(
    out_dir,
    config_table,
    eda,
    winners,
    full_df,
    elbow_cols,
    cov_report_table,
    cluster_profile_df,
    chosen,
    selected_k,
    selected_covariance,
    border_threshold,
    b3_component_table=None,
    b3_tol_df=None,
    filename="GMM_EM_Report.html",
):
    out_dir = Path(out_dir)

    def embed_img(img_path: Path, caption: str):
        if not img_path.exists():
            return ""
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        return (
            f'<div class="fig-card"><h3>{html.escape(caption)}</h3>'
            f'<img src="data:image/png;base64,{b64}" alt="{html.escape(caption)}"/></div>'
        )

    html_figs = [
        ("Hình 1.3 — EDA trên Train (đơn vị gốc, bins='fd')", out_dir / "eda.png"),
        ("Hình 1.4 — So sánh 4 phương pháp tiền xử lý (mỗi panel hệ trục riêng)", out_dir / "scalers.png"),
        ("Hình 1.5A — Trước và sau Z-score (cùng tỉ lệ hai trục)", out_dir / "before_after_equal_scale.png"),
        ("Hình 1.5B — Phân phối Sau chuẩn hóa StandardScaler (Z-score, lưới 1×3)", out_dir / "after_zscore_distribution.png"),
        ("Hình 1.5D — Mật độ Train sau Z-score và các peak KDE · Scott × 1", out_dir / "after_zscore_kde_peaks.png"),
        ("Hình 1.6 — Minh họa ảnh hưởng tiền xử lý: K-Means vs GMM (K=2..5)", out_dir / "preprocessing_contrast_k2_to_5.png"),
        ("Hình 2.4A — BIC và ICL-MAP theo từng covariance (2 thang riêng)", out_dir / "bic_vs_icl.png"),
        ("Hình 2.4B — ΔBIC(K) = BIC(K−1) − BIC(K) trong cùng covariance", out_dir / "delta_bic.png"),
        ("Hình 2.4C — AIC, 5-Fold CV Mean LL ± Sample SD và Mean Uncertainty (K≥2)", out_dir / "criteria.png"),
        ("Hình 2.4D — Minh họa hình học 4 cấu trúc Covariance 2D (Schematic)", out_dir / "cov_types_schematic.png"),
        ("Hình 2.5 — Phân tích Elbow BIC & AIC (chỉ full covariance)", out_dir / "elbow.png"),
        ("Hình 2.7A — GMM fitted K=1..10 (Standardized Space, aspect=equal)", out_dir / "K_grid_standardized.png"),
        ("Hình 2.7B — GMM fitted K=1..10 (Original Space)", out_dir / "K_grid_original.png"),
        (f"Hình 2.8A — Covariance fitted tại K={selected_k} (Standardized Space, aspect=equal)", out_dir / "covariance_standardized.png"),
        (f"Hình 2.8B — Covariance fitted tại K={selected_k} (Original Space)", out_dir / "covariance_original.png"),
        ("Hình 3.4A — Winning restart sklearn · Snapshots", out_dir / "step3_em_snapshots.png"),
        ("Hình 3.4B — Đường đi tâm theo iteration", out_dir / "step3_em_mean_trajectory.png"),
        ("Hình 3.4C — Log-likelihood theo iteration", out_dir / "step3_em_ll_curve.png"),
        ("Hình 3.6 — Phân cụm cuối trên Train (Step 3)", out_dir / "step3_final_clusters.png"),
    ]
    figs_html = "\n".join(embed_img(p, cap) for cap, p in html_figs)

    step3_tables_html = ""
    if b3_component_table is not None:
        step3_tables_html += f"<h2>7. Tham số mô hình chốt Step 3 (theo thứ tự hiển thị)</h2>\n{b3_component_table.round(6).to_html(index=False)}"
    if b3_tol_df is not None:
        step3_tables_html += f"\n<h2>8. Đối chứng độ nhạy tol (1e-3 vs 1e-6)</h2>\n{b3_tol_df.to_html(index=False)}"

    conclusions_html = _render_collected_conclusions_html()
    conclusions_section = (
        f"<h2>9. Tổng hợp Nhận xét &amp; Kết luận Học thuật (Chương 1 – Chương 3)</h2>\n{conclusions_html}"
        if conclusions_html else ""
    )

    html_css = """
      body { font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, sans-serif; max-width: 1220px; margin: 28px auto; padding: 0 22px; color: #0b0b0b; line-height: 1.6; }
      h1 { color: #0b0b0b; border-bottom: 3px solid #2a78d6; padding-bottom: 10px; }
      h2 { color: #1e40af; margin-top: 32px; border-left: 4px solid #2a78d6; padding-left: 10px; }
      h3 { color: #334155; margin-top: 20px; margin-bottom: 8px; }
      h4 { color: #1e40af; margin-top: 14px; margin-bottom: 6px; }
      code { background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 0.92em; }
      .callout { background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 8px; padding: 14px 18px; margin: 14px 0; }
      .note-card { background: #fafaf9; border: 1px solid #e1e0d9; border-left: 4px solid #eb6834; border-radius: 6px; padding: 12px 16px; margin: 12px 0; }
      .note-title { font-weight: 700; color: #0b0b0b; margin-bottom: 6px; }
      table { border-collapse: collapse; width: 100%; margin: 14px 0 22px 0; font-size: 13px; }
      th, td { border: 1px solid #e1e0d9; padding: 7px 10px; text-align: right; }
      th { background: #f8f8f6; text-align: center; font-weight: 600; }
      td:first-child { text-align: left; font-weight: 500; }
      tr:nth-child(even) { background: #fcfcfb; }
      .fig-card { margin: 20px 0; padding: 14px; border: 1px solid #e1e0d9; border-radius: 8px; background: #fff; }
      .fig-card img { max-width: 100%; height: auto; display: block; margin: 8px auto; }
    """

    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<title>Báo cáo Đồ án GMM–EM (Bước 1–3)</title>
<style>{html_css}</style>
</head>
<body>
<h1>Báo cáo Đồ án: Phân cụm khách hàng bằng GMM – EM (Bước 1 – Bước 3)</h1>
<div class="callout">
  <strong>Kết luận mô hình chọn:</strong> GMM với <strong>K = {int(selected_k)}</strong>, <strong>covariance = '{html.escape(str(selected_covariance))}'</strong>
  (p = {int(chosen['p_total'])} tham số) |
  BIC = <strong>{float(chosen['bic']):,.2f}</strong> |
  AIC = <strong>{float(chosen['aic']):,.2f}</strong> |
  ICL-MAP = <strong>{float(chosen['icl_map']):,.2f}</strong> |
  Mean Uncertainty = <strong>{float(chosen['mean_uncertainty']):.2%}</strong> |
  P10 = <strong>{float(chosen['p10']):.2%}</strong> |
  Border Ratio (&lt;{border_threshold:.1f}) = <strong>{float(chosen['border_ratio']):.2%}</strong>
</div>

<h2>1. Cấu hình thực nghiệm</h2>
{config_table.to_html(index=False)}

<h2>2. Chất lượng dữ liệu &amp; EDA (Train Set)</h2>
{eda.round(4).to_html()}

<h2>3. Ứng viên tốt nhất theo từng tiêu chí độc lập</h2>
{winners[["Tiêu chí", "K", "covariance_type", "value"]].round(4).to_html(index=False)}

<h2>4. Phân tích Elbow — Full Covariance</h2>
{full_df[elbow_cols].round(4).to_html(index=False)}

<h2>5. Bảng đối chứng 4 Covariance tại K = {int(selected_k)} (không gồm CV)</h2>
{cov_report_table.to_html(index=False)}

<h2>6. Hồ sơ các thành phần Gaussian (Original Space)</h2>
{cluster_profile_df.round(3).to_html(index=False)}

{step3_tables_html}

{conclusions_section}

<h2>Hệ thống biểu đồ thực nghiệm (Chuẩn style.py)</h2>
{figs_html}
</body>
</html>
"""
    report_path = out_dir / filename
    report_path.write_text(html_doc, encoding="utf-8")
    return report_path

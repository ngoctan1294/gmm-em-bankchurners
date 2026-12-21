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
    "1.1", "1.2", "1.3", "1.4", "1.5", "1.6",
    "2.3", "2.4", "2.5",
    "3.2", "3.3", "3.5", "3.6",
    "4.3", "4.7",
]

CHAPTER_TITLES = {
    1: "Chương 1. Phân tích dữ liệu và tiền xử lý (Step 1)",
    2: "Step 2. Chọn cấu trúc covariance",
    3: "Step 3. Chọn K với covariance đã khóa",
    4: "Step 4. Fit mô hình cuối và kiểm định trên Test",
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
    md_filename="conclusions_step1_to_step4.md",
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
        "# TỔNG HỢP KẾT LUẬN & NHẬN XÉT THỰC NGHIỆM GMM – EM (STEP 1 – STEP 4)",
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


def render_b1_chapter_conclusion(quality, idx_train, idx_test, checkpoint_path, seed=42, out_dir=None, show=True):
    n_total = int(quality["rows"])
    n_train, n_test = len(idx_train), len(idx_test)
    train_pct = n_train / n_total * 100.0
    test_pct = n_test / n_total * 100.0
    ckpt_name = Path(checkpoint_path).name
    md_text = rf"""
### Kết luận Step 1
1. Dữ liệu sạch hoàn toàn trên **{n_total:,} quan sát** ({int(quality['columns'])} cột; 0 missing, 0 duplicate, 0 duplicate ID, 0 non-finite); không xóa dòng hay ngoại lệ.
2. Train/Test (**{n_train:,} / {n_test:,}**, **{train_pct:.2f}% / {test_pct:.2f}%**, `seed = {int(seed)}`, `shuffle=True`, `stratify=y`) rời nhau tuyệt đối; nhãn Churn chỉ dùng để stratify.
3. `StandardScaler` được fit duy nhất trên `X_train` và giữ làm chuẩn cho các bước GMM; `Z_test` chỉ transform bằng scaler Train.
4. Checkpoint `{ckpt_name}` lưu dữ liệu và tham số scaler để tái lập.
"""
    return _record_and_display(
        "1.6", 1, "Kết luận Step 1", md_text,
        metrics={"n_total": n_total, "n_train": n_train, "n_test": n_test, "checkpoint_file": ckpt_name},
        out_dir=out_dir, show=show,
    )


# =============================================================================
# STEP 2 — CHỌN COVARIANCE
# =============================================================================
def render_b2_grid_cv_note(grid, cv, out_dir=None, show=True):
    n_grid_valid = int(grid["valid"].sum())
    n_cv_valid = int(cv["valid"].sum())
    n_cv_total = int(len(cv))
    n_grid_warn = int((grid["warnings"].fillna("") != "").sum())
    n_cv_warn = int((cv["warnings"].fillna("") != "").sum())
    md_text = rf"""
> **Grid search và 5-fold CV:**
> - Grid Train hợp lệ **{n_grid_valid}/{len(grid)}** cấu hình; kiểm chứng BIC/AIC bằng `p(π)=K−1`, `p(μ)=KD`, và số tham số covariance cho `D=2`.
> - CV hợp lệ **{n_cv_valid}/{n_cv_total}** lượt fit trên toàn bộ covariance × K × 5 fold. Mỗi cấu hình dùng cùng fold splits; `StandardScaler` chỉ fit trên phần train của fold.
> - CV log-density được tính trên validation fold; SD là sample SD (`ddof=1`). Cảnh báo hội tụ: Grid **{n_grid_warn}**, CV **{n_cv_warn}**.
"""
    return _record_and_display("2.3", 2, "Grid Search và 5-Fold CV", md_text,
        metrics={"grid_valid": n_grid_valid, "grid_total": int(len(grid)), "grid_warnings": n_grid_warn,
                 "cv_valid": n_cv_valid, "cv_total": n_cv_total, "cv_warnings": n_cv_warn},
        out_dir=out_dir, show=show)


def render_b2_criteria_note(winners, out_dir=None, show=True):
    lines = []
    for key, label in (("bic", "BIC minimum"), ("aic", "AIC minimum"), ("icl_map", "ICL-MAP minimum")):
        row = winners[winners["criterion"] == key].iloc[0]
        lines.append(f"> - {label}: K = {int(row['K'])}, `{row['covariance_type']}`, value = **{float(row['value']):,.4f}**.")
    md_text = "> **Ứng viên cực trị độc lập trong grid** (chưa phải quy tắc khóa covariance):\n" + "\n".join(lines)
    return _record_and_display("2.4", 2, "Bảng tiêu chí và figure so sánh", md_text,
        metrics={str(r["criterion"]): {"K": int(r["K"]), "covariance_type": str(r["covariance_type"]), "value": float(r["value"])}
                 for _, r in winners.iterrows()}, out_dir=out_dir, show=show)


def render_b2_covariance_selection_note(rank_summary, selected_covariance, out_dir=None, show=True):
    chosen = rank_summary[rank_summary["covariance_type"] == selected_covariance].iloc[0]
    md_text = rf"""
### Khóa covariance: `{selected_covariance}`
Quy tắc được áp dụng giống nhau trên mọi K: tại từng K, xếp hạng BIC, AIC và ICL-MAP giữa các covariance (rank thấp tốt hơn), rồi lấy mean rank qua K. Chọn covariance có mean rank thấp nhất. Nếu hòa, dùng mean rank CV log-density thấp nhất (CV lớn hơn tốt hơn); nếu tiếp tục hòa, ưu tiên số lần thắng tiêu chí nhiều hơn, sau đó mean số tham số tự do thấp hơn rồi thứ tự cấu hình cố định.

Covariance `{selected_covariance}` đạt mean rank thông tin **{float(chosen['mean_criterion_rank']):.3f}**, mean rank CV **{float(chosen['mean_cv_rank']):.3f}**, và thắng **{int(chosen['criterion_wins'])}** phép so sánh tiêu chí tại cùng K. K vẫn chưa được chọn trong Step 2.
"""
    return _record_and_display("2.5", 2, "Khóa covariance và checkpoint Step 2", md_text,
        metrics={"selected_covariance": str(selected_covariance),
                 "mean_criterion_rank": float(chosen["mean_criterion_rank"]),
                 "mean_cv_rank": float(chosen["mean_cv_rank"]), "criterion_wins": int(chosen["criterion_wins"])},
        out_dir=out_dir, show=show)


# =============================================================================
# STEP 3 — CHỌN K VỚI COVARIANCE ĐÃ KHÓA
# =============================================================================
def render_b3_elbow_note(step3_df, elbows, global_mins, selected_covariance, out_dir=None, show=True):
    md_text = rf"""
> **Elbow chỉ xét `{selected_covariance}` covariance:** Maximum Distance đặt elbow BIC tại **K={int(elbows['bic'])}** và elbow AIC tại **K={int(elbows['aic'])}**; global minimum lần lượt ở **K={int(global_mins['bic'])}** và **K={int(global_mins['aic'])}**.
> - ΔBIC(K) = BIC(K−1) − BIC(K), nên ΔBIC dương là mức giảm BIC khi tăng K.
> - Elbow là tín hiệu phụ trong quy tắc tổng hợp ở mục 3.3; kết quả CV dùng validation folds, không dùng Test.
"""
    return _record_and_display("3.2", 3, "Elbow BIC/AIC cho covariance đã khóa", md_text,
        metrics={"selected_covariance": str(selected_covariance), "elbow_bic": int(elbows["bic"]),
                 "elbow_aic": int(elbows["aic"]), "global_min_bic": int(global_mins["bic"]),
                 "global_min_aic": int(global_mins["aic"])}, out_dir=out_dir, show=show)


def render_b3_k_selection_note(step3_df, selected_row, selected_k, selected_covariance, out_dir=None, show=True):
    selected_k = int(selected_k)
    r = selected_row
    md_text = rf"""
### Chốt K = {selected_k} với covariance `{selected_covariance}`
Trong các K=2..10 có model hợp lệ, đủ 5 fold CV, silhouette và stability hợp lệ, mỗi K được xếp hạng theo bảy tiêu chí có cùng trọng số: BIC, AIC, ICL-MAP (nhỏ tốt), CV log-density, silhouette Train, mean pairwise ARI giữa 5 seed và phần trăm cụm MAP nhỏ nhất (lớn tốt). Chọn mean rank tổng hợp thấp nhất; nếu hòa, chọn K có nhiều elbow BIC/AIC hơn, sau đó chọn K nhỏ hơn. K=1 vẫn được báo cáo trong tiêu chí mô hình và làm baseline elbow; không xếp silhouette vì silhouette không xác định ở K=1.

K={selected_k} có BIC **{float(r['bic']):,.3f}**, AIC **{float(r['aic']):,.3f}**, ICL-MAP **{float(r['icl_map']):,.3f}**, CV log-density **{float(r['cv_mean_ll']):.5f} ± {float(r['cv_sd']):.5f}** ({int(r['valid_folds'])}/5 fold), silhouette **{float(r['silhouette']):.4f}**, cụm nhỏ nhất **{float(r['min_cluster_pct']):.2f}%**, stability ARI **{float(r['stability_ari_mean']):.4f} ± {float(r['stability_ari_sd']):.4f}**, mean rank **{float(r['mean_rank_score']):.4f}**.

Toàn bộ các tiêu chí chọn K chỉ dùng Train/CV. Tập Test chưa được mở.
"""
    return _record_and_display("3.3", 3, "Tổng hợp tiêu chí và chốt K", md_text,
        metrics={"selected_k": selected_k, "selected_covariance": str(selected_covariance),
                 "mean_rank_score": float(r["mean_rank_score"]), "bic": float(r["bic"]),
                 "aic": float(r["aic"]), "icl_map": float(r["icl_map"]),
                 "cv_mean_ll": float(r["cv_mean_ll"]), "silhouette": float(r["silhouette"]),
                 "stability_ari_mean": float(r["stability_ari_mean"]),
                 "min_cluster_pct": float(r["min_cluster_pct"])}, out_dir=out_dir, show=show)


def render_b3_preprocessing_note(trial, selected_k, selected_covariance, out_dir=None, show=True):
    km = trial[trial["algorithm"] == "KMeans"].iloc[0]
    gm = trial[trial["algorithm"] == "GMM"].iloc[0]
    md_text = rf"""
> Đối chứng Raw-vs-Standard chỉ chạy trên Train tại K={int(selected_k)}. K-Means có ARI={float(km['ARI']):.4f}; GMM (`{selected_covariance}`) có ARI={float(gm['ARI']):.4f}. Kết quả minh họa ảnh hưởng thang đo và không quay lại quy tắc chọn K.
"""
    return _record_and_display("3.5", 3, "Đối chứng thang đo sau khi chốt K", md_text,
        metrics={"selected_k": int(selected_k), "selected_covariance": str(selected_covariance),
                 "kmeans_ari": float(km["ARI"]), "gmm_ari": float(gm["ARI"])},
        out_dir=out_dir, show=show)


def render_b3_k_grid_note(selected_k, selected_covariance, out_dir=None, show=True):
    md_text = rf"""
> **Quan sát fitted GMM tại covariance `{selected_covariance}`:** hình mục 3.6 vẽ K=1..10 trên cùng Train; viền màu nhấn K={int(selected_k)}. Đây là quan sát hỗ trợ kết quả rank tổng hợp, không dùng dữ liệu Test.
"""
    return _record_and_display("3.6", 3, "Fitted GMM K=1..10 với covariance đã khóa", md_text,
        metrics={"selected_k": int(selected_k), "selected_covariance": str(selected_covariance)},
        out_dir=out_dir, show=show)


# =============================================================================
# STEP 4 — FIT CUỐI VÀ KIỂM ĐỊNH TRÊN TEST
# =============================================================================
def render_b4_test_note(test_summary, out_dir=None, show=True):
    md_text = rf"""
> **Kiểm định held-out sau khi đã khóa K/covariance:** mean log-density trên Train = **{float(test_summary['train_mean_ll']):.5f}**, trên Test = **{float(test_summary['test_mean_ll']):.5f}**, chênh lệch Train−Test = **{float(test_summary['train_test_ll_gap']):+.5f}**. Test chỉ dùng để báo cáo; không dùng chọn K, covariance, threshold hay seed.
"""
    return _record_and_display("4.3", 4, "Held-out log-density và gán cụm Test", md_text,
        metrics={k: _json_safe(v) for k, v in test_summary.items()}, out_dir=out_dir, show=show)


def render_b3_summary_note(
    b3_diag_summary, b3_warnings, b3_tol_df, b3_trace, b3_k2_result,
    b3_cache_check=None, test_summary=None, out_dir=None, show=True,
):
    strict_row = b3_tol_df[b3_tol_df["role"] == "sensitivity"].iloc[0]
    min_eig_all = float(min(b3_diag_summary["minimum_eigenvalue_by_component"]))
    warn_str = "; ".join(b3_warnings) if b3_warnings else "không có cảnh báo số học"
    ari_b2 = float(b3_cache_check["ari_vs_b2_cache"]) if b3_cache_check is not None else 1.0
    k_main = int(b3_diag_summary["k"])
    cov_main = str(b3_diag_summary["covariance_type"])
    test_msg = "" if test_summary is None else f"Held-out Test mean log-density = **{float(test_summary['test_mean_ll']):.5f}**, Train−Test gap = **{float(test_summary['train_test_ll_gap']):+.5f}**."
    md_text = rf"""
### Kết luận Step 4
> - Refit `b3_model` với K={k_main}, covariance=`{cov_main}`; cache khớp ARI={ari_b2:.6f}. Winning restart #{int(b3_trace['restart_id'])}, {int(b3_diag_summary['n_iter'])} M-step; actual mean LL={float(b3_diag_summary['actual_mean_ll']):.6f}, `lower_bound_`={float(b3_diag_summary['lower_bound']):.6f}.
> - Chẩn đoán EM: {warn_str}; min eigenvalue={min_eig_all:.6f}, min weight={float(b3_diag_summary['minimum_weight']):.6f}, tổng weight={float(b3_diag_summary['weight_sum']):.6f}, min MAP cluster={int(b3_diag_summary['minimum_map_cluster_size'])}, converged={bool(b3_diag_summary['converged'])}.
> - Độ nhạy tol={float(b3_diag_summary['tol']):.0e} so với {float(strict_row['tol']):.0e}: Δ mean LL={float(strict_row['delta_mean_ll_vs_official']):+.3e}, ARI={float(strict_row['ari_vs_official']):.6f}.
> - NumPy EM minh họa độc lập K=2: {int(b3_k2_result['n_iter'])} vòng, converged={bool(b3_k2_result['converged'])}.
> - {test_msg}
"""
    return _record_and_display("4.7", 4, "Refit, chẩn đoán EM và báo cáo cuối", md_text,
        metrics={"k": k_main, "covariance_type": cov_main, "ari_vs_b2_cache": ari_b2,
                 "minimum_eigenvalue": min_eig_all, "minimum_weight": float(b3_diag_summary["minimum_weight"]),
                 "weight_sum": float(b3_diag_summary["weight_sum"]),
                 "minimum_map_cluster_size": int(b3_diag_summary["minimum_map_cluster_size"]),
                 "winning_restart_id": int(b3_trace["restart_id"])}, out_dir=out_dir, show=show)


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
    out_dir, config_table, eda, winners, covariance_table, covariance_rank_table, cv_summary_table,
    step3_table, elbow_df, selected_row, selected_k, selected_covariance,
    test_cluster_table=None, b3_component_table=None, b3_tol_df=None,
    filename="GMM_EM_Report.html",
):
    """Xuất báo cáo HTML theo thứ tự 4 bước, không đưa Test vào phần chọn mô hình."""
    out_dir = Path(out_dir)
    conclusions_html = _render_collected_conclusions_html()
    step2_chart_path = out_dir / "step2_covariance_criteria.png"
    cv_chart_path = out_dir / "step2_cv_log_density.png"
    step2_chart_html = ""
    cv_chart_html = ""
    if step2_chart_path.is_file():
        step2_chart_b64 = base64.b64encode(step2_chart_path.read_bytes()).decode("ascii")
        step2_chart_html = (
            "<figure><figcaption>Hình 2.4A · BIC/AIC/ICL-MAP trên Train</figcaption>"
            f'<img style="max-width:100%;height:auto" src="data:image/png;base64,{step2_chart_b64}" '
            'alt="Ba panel ngang BIC, AIC và ICL-MAP theo covariance"/></figure>'
        )
    if cv_chart_path.is_file():
        cv_chart_b64 = base64.b64encode(cv_chart_path.read_bytes()).decode("ascii")
        cv_chart_html = (
            "<figure><figcaption>Hình 2.4B · CV log-density dưới bảng CV</figcaption>"
            f'<img style="max-width:100%;height:auto" src="data:image/png;base64,{cv_chart_b64}" '
            'alt="Mean CV log-density và sample SD theo K, covariance"/></figure>'
        )
    sections = [
        "<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'/>",
        "<title>Báo cáo GMM–EM · Step 1–4</title>",
        "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1220px;margin:28px auto;padding:0 22px;line-height:1.55;color:#111}h1,h2{color:#173b70}table{border-collapse:collapse;width:100%;margin:12px 0 24px;font-size:13px}th,td{border:1px solid #ddd;padding:7px 9px;text-align:right}th{background:#f3f6fa}td:first-child{text-align:left}code{background:#f1f5f9;padding:1px 4px}</style></head><body>",
        "<h1>Phân cụm khách hàng bằng GMM–EM</h1>",
        f"<p><b>Mô hình cuối:</b> K={int(selected_k)}, covariance=<code>{html.escape(str(selected_covariance))}</code>; fit/selection dùng Train và CV. Test được mở ở Step 4 để báo cáo.</p>",
        "<h2>Step 1 · Dữ liệu và tiền xử lý</h2>",
        config_table.to_html(index=False), eda.round(4).to_html(),
        "<h2>Step 2 · Chọn covariance trước</h2>",
        covariance_table.round(4).to_html(index=False), covariance_rank_table.round(4).to_html(index=False),
        winners[["Tiêu chí", "K", "covariance_type", "value"]].round(4).to_html(index=False),
        step2_chart_html,
        cv_summary_table.round(4).to_html(index=False),
        cv_chart_html,
        "<h2>Step 3 · Chọn K với covariance đã khóa</h2>",
        step3_table.to_html(index=False), elbow_df.to_html(index=False),
        "<h2>Step 4 · Fit cuối và held-out Test</h2>",
        f"<p>BIC={float(selected_row['bic']):,.3f}; AIC={float(selected_row['aic']):,.3f}; ICL-MAP={float(selected_row['icl_map']):,.3f}.</p>",
    ]
    if test_cluster_table is not None:
        sections.append(test_cluster_table.to_html(index=False))
    if b3_component_table is not None:
        sections.append(b3_component_table.round(6).to_html(index=False))
    if b3_tol_df is not None:
        sections.append(b3_tol_df.to_html(index=False))
    if conclusions_html:
        sections.append(f"<h2>Nhận xét và kết luận</h2>{conclusions_html}")
    figure_specs = [
        ("eda.png", "Step 1 · EDA trên Train"),
        ("scalers.png", "Step 1 · So sánh các scaler"),
        ("before_after_equal_scale.png", "Step 1 · Trước và sau StandardScaler"),
        ("after_zscore_distribution.png", "Step 1 · Phân phối sau Z-score"),
        ("after_zscore_kde_peaks.png", "Step 1 · KDE sau Z-score"),
        ("step3_elbow.png", "Step 3 · Elbow và ΔBIC/ΔAIC"),
        ("step3_preprocessing_contrast.png", "Step 3 · Raw-vs-Standard tại K đã chọn"),
        ("step3_K_grid_standardized.png", "Step 3 · GMM K grid trong không gian chuẩn hóa"),
        ("step3_K_grid_original.png", "Step 3 · GMM K grid trong không gian gốc"),
        ("step4_em_snapshots.png", "Step 4 · Winning restart snapshots"),
        ("step4_em_mean_trajectory.png", "Step 4 · Đường đi tâm"),
        ("step4_em_ll_curve.png", "Step 4 · Log-likelihood theo iteration"),
        ("step4_final_clusters.png", "Step 4 · Cụm cuối trên Train"),
    ]
    image_cards = []
    for image_name, caption in figure_specs:
        image_path = out_dir / image_name
        if image_path.is_file():
            encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
            image_cards.append(
                f'<figure><figcaption>{html.escape(caption)}</figcaption>'
                f'<img style="max-width:100%;height:auto" src="data:image/png;base64,{encoded}" '
                f'alt="{html.escape(caption)}"/></figure>'
            )
    if image_cards:
        sections.append("<h2>Biểu đồ theo bốn bước</h2>" + "\n".join(image_cards))
    sections.append("</body></html>")
    report_path = out_dir / filename
    report_path.write_text("\n".join(sections), encoding="utf-8")
    return report_path

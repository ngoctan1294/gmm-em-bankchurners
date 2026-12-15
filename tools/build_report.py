"""Sinh báo cáo HTML kết quả một bước: bảng số kèm giải thích + hình + bảng CSV.

Đọc outputs/steps/stepN_numbers.json (phải chạy `python run_all.py --step N` trước), ghi
outputs/report_stepN.html. Hình nhúng base64 nên file HTML mở được độc lập, gửi cho nhóm được.

Cách chạy:
    python tools/build_report.py --step 1
"""
import argparse
import base64
import html
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

# ───────────────────────── giải thích từng khóa, theo nhóm
# Mỗi nhóm: (tiêu đề, lời dẫn, [(khóa, ý nghĩa, cách tính)])
EXPLAIN = {
    1: {
        "title": "B1 · Tiền xử lý",
        "intro": "Đọc dữ liệu, chia Train/Test, chuẩn hóa Z-score và khám phá dữ liệu trên Train. "
                 "Ct = Total_Trans_Ct (số lượt giao dịch), Amt = Total_Trans_Amt (tổng giá trị giao dịch, $).",
        "groups": [
            ("1. Dữ liệu", "", [
                ("data.n_total", "Tổng số khách hàng trong BankChurners.", "Số dòng của file CSV."),
                ("data.n_duplicates", "Số dòng trùng lặp hoàn toàn. Bằng 0 nên không phải xóa dòng nào.",
                 "Đếm dòng trùng sau khi bỏ cột mã khách hàng CLIENTNUM."),
                ("data.churn_pct", "Tỉ lệ khách rời bỏ (%) trên toàn bộ dữ liệu.",
                 "Số khách Attrited Customer / tổng số khách × 100."),
            ]),
            ("2. Chia Train/Test", "Test được giữ riêng, chỉ mở ở bước đánh giá.", [
                ("split.n_train", "Số khách dùng để huấn luyện và chọn mô hình.", "Tổng − số khách Test."),
                ("split.n_test", "Số khách giữ riêng để đánh giá.",
                 "⌈20% × tổng⌉, chọn bằng hoán vị ngẫu nhiên seed 42."),
                ("split.churn_test_pct",
                 "Tỉ lệ rời bỏ (%) trong Test. Gần tỉ lệ toàn bộ nên Test không bị lệch dù chia không stratify.",
                 "Số khách rời bỏ trong Test / số khách Test × 100."),
            ]),
            ("3. Chuẩn hóa Z-score", "z = (x − μ) / σ, với μ và σ chỉ tính trên Train rồi áp cho cả Test.", [
                ("scale.mean.ct", "Trung bình số lượt giao dịch trên Train (μ của Ct).", "mean(Ct) trên Train."),
                ("scale.std.ct", "Độ lệch chuẩn số lượt giao dịch trên Train (σ của Ct).", "std(Ct) trên Train, chia N."),
                ("scale.mean.amt", "Trung bình tổng giá trị giao dịch trên Train ($).", "mean(Amt) trên Train."),
                ("scale.std.amt",
                 "Độ lệch chuẩn tổng giá trị giao dịch ($). Lớn gấp hơn trăm lần σ của Ct: đó là lý do phải chuẩn hóa.",
                 "std(Amt) trên Train, chia N."),
                ("scale.test_mean.ct",
                 "Trung bình của Test sau chuẩn hóa. Khác 0 một chút vì μ, σ chỉ lấy từ Train: "
                 "bằng chứng Test không rò rỉ vào bước chuẩn hóa.", "mean(z) của Ct trên Test."),
                ("scale.test_mean.amt", "Như trên, cho Amt.", "mean(z) của Amt trên Test."),
            ]),
            ("4. Khám phá dữ liệu (Train, đơn vị gốc)", "", [
                ("eda.pearson",
                 "Tương quan tuyến tính mạnh: giao dịch nhiều lần thì thường tiêu nhiều tiền; đám điểm có dạng elip nghiêng.",
                 "Hệ số tương quan Pearson r."),
                ("eda.spearman",
                 "Tương quan theo thứ hạng, cao hơn Pearson: quan hệ đồng biến rõ nhưng không hoàn toàn thẳng (do Amt lệch phải).",
                 "Pearson trên thứ hạng."),
                ("eda.skew.ct", "Số lượt giao dịch gần đối xứng (|skew| < 0,5).",
                 "Độ lệch = mean(((x − x̄)/s)³)."),
                ("eda.skew.amt",
                 "Tổng giá trị giao dịch lệch phải mạnh (> 1): đa số khách tiêu ít, một nhóm nhỏ tiêu rất nhiều.",
                 "Như trên."),
                ("eda.kde.n_peaks_amt",
                 "Số đỉnh của phân bố Amt: có thể có chừng ấy nhóm khách theo mức chi tiêu. Là một căn cứ chọn k.",
                 "Ước lượng mật độ KDE (bandwidth Scott), đếm cực đại địa phương."),
                ("eda.kde.peak1_amt", "Vị trí đỉnh 1 ($): nhóm chi tiêu thấp.", "Hoành độ cực đại của KDE."),
                ("eda.kde.peak2_amt", "Vị trí đỉnh 2 ($): nhóm chi tiêu trung bình, đông nhất.", "Như trên."),
                ("eda.kde.peak3_amt", "Vị trí đỉnh 3 ($): nhóm chi tiêu khá.", "Như trên."),
                ("eda.kde.peak4_amt", "Vị trí đỉnh 4 ($): nhóm chi tiêu rất cao.", "Như trên."),
            ]),
            ("5. Đối chứng Z-score",
             "Fit k = 4 trên dữ liệu gốc và trên dữ liệu đã chuẩn hóa rồi so hai bộ nhãn bằng ARI "
             "(1 = giống hệt, ≈ 0 = trùng nhau chỉ ở mức ngẫu nhiên).", [
                ("zscore.ari_gmm",
                 "GMM gần như không đổi khi chuẩn hóa vì Σ full tự co giãn theo thang đo từng biến. "
                 "Chưa bằng 1 vì EM dừng sớm ở tol = 1e-3.",
                 "ARI(nhãn GMM trên X gốc, nhãn GMM trên Z)."),
                ("zscore.ari_kmeans",
                 "K-Means đổi kết quả nhiều: khoảng cách Euclid trên dữ liệu gốc bị Amt lấn át. "
                 "Chuẩn hóa là bắt buộc với K-Means.",
                 "ARI(nhãn K-Means trên X gốc, nhãn K-Means trên Z)."),
            ]),
        ],
        "figures": [
            ("s21_eda.png", "Phân bố hai biến và quan hệ giữa chúng",
             "Ct gần đối xứng, Amt lệch phải và có nhiều cụm rời nhau. Scatter cho thấy các đám điểm xếp theo "
             "đường chéo, tức quan hệ đồng biến mạnh."),
            ("s21_kde_amt.png", "Mật độ của tổng giá trị giao dịch",
             "Bốn đỉnh tương ứng bốn mức chi tiêu. Hai đỉnh bên phải thấp vì ít khách nhưng tách hẳn khỏi phần còn lại."),
            ("s22_zscore.png", "Trước và sau chuẩn hóa",
             "Trước chuẩn hóa (hai trục cùng tỉ lệ), toàn bộ dữ liệu bị ép thành một vạch đứng vì Amt có thang đo lớn "
             "hơn rất nhiều. Sau Z-score hai biến cùng thang, hình dạng các nhóm hiện rõ."),
        ],
        "tables": [("describe_train.csv", "Thống kê mô tả của Train (đơn vị gốc)")],
        "conclusion": [
            "Dữ liệu sạch (không có dòng trùng); Train/Test chia ngẫu nhiên nhưng tỉ lệ rời bỏ hai bên gần như nhau.",
            "Hai biến tương quan mạnh và Amt lệch phải, có 4 đỉnh mật độ: gợi ý dùng Gaussian có Σ đầy đủ (elip nghiêng) "
            "và thử k quanh 4.",
            "Chuẩn hóa fit trên Train, áp cho Test: không rò rỉ. Chuẩn hóa gần như không ảnh hưởng GMM full nhưng "
            "ảnh hưởng mạnh K-Means.",
        ],
    },
}

CSS = """
body{font-family:"Segoe UI",Arial,sans-serif;color:#0b0b0b;max-width:1100px;margin:32px auto;padding:0 24px;line-height:1.5}
h1{font-size:26px;margin-bottom:4px}h2{font-size:20px;margin-top:36px;border-bottom:1px solid #e1e0d9;padding-bottom:4px}
.meta{color:#52514e;font-size:14px}.intro{color:#52514e}
table{border-collapse:collapse;width:100%;margin:10px 0 4px;font-size:14px}
th,td{border-bottom:1px solid #e1e0d9;padding:7px 10px;text-align:left;vertical-align:top}
th{background:#f5f4ef;font-weight:600;white-space:nowrap}
td.key{font-family:Consolas,monospace;font-size:13px;white-space:nowrap}
td.val{text-align:right;font-weight:600;white-space:nowrap;font-variant-numeric:tabular-nums}
td.how{color:#52514e}
.note{color:#52514e;font-size:14px;margin:4px 0 0}
figure{margin:18px 0}figure img{max-width:100%;border:1px solid #e1e0d9}
figcaption{font-size:14px;color:#52514e;margin-top:6px}figcaption b{color:#0b0b0b}
.badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;font-weight:600}
.ok{background:#e3f4ec;color:#0d6b47}.warn{background:#fdecdf;color:#9a4210}
ul.concl li{margin:6px 0}
"""


def img_tag(path):
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{html.escape(path.name)}">'


def build(step):
    spec = EXPLAIN[step]
    numbers_path = config.STEP_DIR / f"step{step}_numbers.json"
    if not numbers_path.exists():
        raise SystemExit(f"Chưa có {numbers_path.name}: chạy `python run_all.py --step {step}` trước.")
    payload = json.loads(numbers_path.read_text(encoding="utf-8"))
    numbers = payload["numbers"]
    badge = ('<span class="badge ok">chính thức</span>' if payload["official"]
             else '<span class="badge warn">chạy --fast, không dùng cho slide</span>')

    parts = [f"<h1>{html.escape(spec['title'])}</h1>",
             f'<p class="meta">Nguồn: outputs/steps/{numbers_path.name} · n_init = {config.N_INIT} · '
             f"seed = {config.SEED} · {badge}</p>",
             f'<p class="intro">{html.escape(spec["intro"])}</p>']

    used = set()
    for title, note, rows in spec["groups"]:
        parts.append(f"<h2>{html.escape(title)}</h2>")
        if note:
            parts.append(f'<p class="note">{html.escape(note)}</p>')
        parts.append("<table><tr><th>Mục</th><th>Giá trị</th><th>Ý nghĩa</th><th>Cách tính</th></tr>")
        for key, meaning, how in rows:
            used.add(key)
            val = numbers[key]["display"] if key in numbers else "—"
            parts.append(f'<tr><td class="key">{key}</td><td class="val">{html.escape(val)}</td>'
                         f"<td>{html.escape(meaning)}</td><td class=\"how\">{html.escape(how)}</td></tr>")
        parts.append("</table>")

    extra = [k for k in numbers if k not in used]
    if extra:                                    # số mới trong code chưa có lời giải thích
        parts.append("<h2>Số chưa có giải thích</h2><table><tr><th>Mục</th><th>Giá trị</th></tr>")
        parts += [f'<tr><td class="key">{k}</td><td class="val">{html.escape(numbers[k]["display"])}</td></tr>'
                  for k in extra]
        parts.append("</table>")

    parts.append("<h2>Hình</h2>")
    for name, title, caption in spec["figures"]:
        path = config.FIG_DIR / name
        body = img_tag(path) if path.exists() else f"<p>(chưa có {name})</p>"
        parts.append(f"<figure>{body}<figcaption><b>{html.escape(title)}</b> · {name}<br>"
                     f"{html.escape(caption)}</figcaption></figure>")

    for name, title in spec["tables"]:
        path = config.TABLE_DIR / name
        if path.exists():
            df = pd.read_csv(path, index_col=0, encoding="utf-8-sig")
            parts.append(f"<h2>Bảng · {html.escape(title)}</h2>")
            parts.append(df.to_html(float_format=lambda x: f"{x:,.2f}", border=0))

    parts.append("<h2>Kết luận</h2><ul class=\"concl\">")
    parts += [f"<li>{html.escape(c)}</li>" for c in spec["conclusion"]]
    parts.append("</ul>")

    out = config.OUT_DIR / f"report_step{step}.html"
    out.write_text(f'<!doctype html><html lang="vi"><head><meta charset="utf-8">'
                   f"<title>{html.escape(spec['title'])}</title><style>{CSS}</style></head>"
                   f"<body>{''.join(parts)}</body></html>", encoding="utf-8")
    return out, extra


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, required=True, choices=sorted(EXPLAIN))
    args = parser.parse_args()
    out, extra = build(args.step)
    print(f"Đã sinh {out}")
    if extra:
        print(f"Cảnh báo: {len(extra)} số chưa có giải thích: {', '.join(extra)}")


if __name__ == "__main__":
    main()

"""Sinh docs/CODE_GUIDE.html: giải thích từng file code và chức năng từng hàm.

Nội dung đọc trực tiếp từ code (docstring của file, tên hàm, tham số, docstring của hàm),
nên chạy lại script sau khi sửa code là tài liệu cập nhật theo.

Cách chạy (từ thư mục code_gmm):
    python tools/build_docs.py
"""
import ast
import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUT = ROOT / "docs" / "CODE_GUIDE.html"
esc = html.escape

STEP_INFO = {   # vai trò, dữ liệu dùng, slide — bổ sung cho docstring
    "shared": ("Phần dùng chung giữa các bước", "—", "—"),
    "step1_preprocessing": ("B1 · Tiền xử lý", "Train (Test chỉ được transform)", "3, 20–22"),
    "step2_model_selection": ("B2 · Chọn mô hình", "Train (CV theo fold)", "17, 18, 24, B4"),
    "step3_training": ("B3 · Refit & chẩn đoán EM", "Train", "12–15, 25, B6, B8"),
    "step4_evaluation": ("B4 · Kiểm chứng nội", "Mở Test đúng một lần", "27, 28"),
    "step5_posthoc": ("B5 · Hậu kiểm & diễn giải", "Test + nhãn churn, hạn mức", "26, 29, B7"),
    "appendix": ("Phụ lục", "Train", "B5, B9"),
}
ROLE = {"__init__.py": "Cổng export của bước (như index.js): chỉ export hàm run.",
        "pipeline.py": "Ghép các phần của bước: run(ctx, store) gọi lần lượt các hàm, ghi số cho slide, trả ctx.",
        "figures.py": "Vẽ hình riêng của bước này, lưu outputs/figures/sNN_*.png theo số slide."}


def run_order():
    sys.path.insert(0, str(ROOT))
    import run_all
    return [m.__name__.split(".")[-1] for m in run_all.PIPELINE]


def parse(path):
    """Trả về (docstring file, danh sách hàm/lớp, danh sách hằng số viết hoa, trạng thái)."""
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    items, consts = [], []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            if isinstance(node, ast.FunctionDef):
                sig = f"{node.name}({ast.unparse(node.args)})"
                stub = any(isinstance(n, ast.Raise) and "NotImplementedError" in ast.unparse(n) for n in ast.walk(node))
                items.append(("def", sig, ast.get_docstring(node) or "", stub))
            else:
                items.append(("class", f"class {node.name}", ast.get_docstring(node) or "", False))
                for sub in node.body:
                    if isinstance(sub, ast.FunctionDef) and not sub.name.startswith("__"):
                        items.append(("method", f"{node.name}.{sub.name}({ast.unparse(sub.args)})",
                                      ast.get_docstring(sub) or "", False))
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id.isupper():
                    consts.append((t.id, ast.unparse(node.value)[:80],
                                   _line_comment(text, node.lineno)))
    stubs = [i for i in items if i[3]]
    status = "chưa viết" if stubs and len(stubs) == len([i for i in items if i[0] == "def"]) else \
             ("viết một phần" if stubs else ("xong" if items else "—"))
    return (ast.get_docstring(tree) or "").strip(), items, consts, status


def _line_comment(text, lineno):
    line = text.splitlines()[lineno - 1]
    return line.split("#", 1)[1].strip() if "#" in line else ""


def doc_html(s):
    if not s:
        return '<p class="muted">(chưa có mô tả)</p>'
    blocks = re.split(r"\n\s*\n", s.strip())
    out = []
    for b in blocks:
        lines = b.splitlines()
        if all(l.strip().startswith(("-", "•")) or not l.strip() for l in lines):
            out.append("<ul>" + "".join(f"<li>{esc(l.strip().lstrip('-•').strip())}</li>" for l in lines if l.strip()) + "</ul>")
        elif len(lines) > 1 and any(l.startswith("    ") for l in lines):
            out.append(f"<pre>{esc(b)}</pre>")
        else:
            out.append(f"<p>{esc(' '.join(l.strip() for l in lines))}</p>")
    return "".join(out)


BADGE = {"xong": "ok", "viết một phần": "part", "chưa viết": "todo", "—": "none"}


def file_card(path, title=None):
    doc, items, consts, status = parse(path)
    rel = path.relative_to(ROOT).as_posix()
    role = ROLE.get(path.name, "")
    fid = "f-" + re.sub(r"[^a-z0-9]+", "-", rel.lower())
    h = [f'<section class="file" id="{fid}"><div class="fhead"><code class="fname">{esc(title or rel)}</code>'
         f'<span class="badge {BADGE[status]}">{esc(status)}</span></div>']
    if role:
        h.append(f'<p class="role">{esc(role)}</p>')
    h.append(doc_html(doc))
    if consts:
        h.append('<table class="consts"><thead><tr><th>Hằng số</th><th>Giá trị</th><th>Ghi chú</th></tr></thead><tbody>')
        h += [f"<tr><td><code>{esc(n)}</code></td><td><code>{esc(v)}</code></td><td>{esc(c)}</td></tr>" for n, v, c in consts]
        h.append("</tbody></table>")
    if items:
        h.append('<table class="funcs"><thead><tr><th>Hàm / lớp</th><th>Chức năng</th></tr></thead><tbody>')
        for kind, sig, d, stub in items:
            mark = ' <span class="tag">chưa viết</span>' if stub else ""
            h.append(f'<tr><td><code>{esc(sig)}</code>{mark}</td><td>{doc_html(d)}</td></tr>')
        h.append("</tbody></table>")
    h.append("</section>")
    return "".join(h), fid, rel, status


def step_files(folder):
    files = sorted(folder.glob("*.py"))
    first = [f for f in files if f.name == "__init__.py"]
    last = sorted([f for f in files if f.name in ("figures.py", "pipeline.py")], key=lambda f: f.name != "figures.py")
    return first + [f for f in files if f not in first + last] + last


def ctx_line(folder):
    p = folder / "pipeline.py"
    if not p.exists():
        return ""
    d = ast.get_docstring(ast.parse(p.read_text(encoding="utf-8"))) or ""
    need = re.search(r"Nhận từ ctx:\s*(.*)", d)
    give = re.search(r"Thêm vào ctx:\s*(.*)", d)
    if not (need or give):
        return ""
    return (f'<div class="ctx"><div><b>Nhận từ ctx:</b> <code>{esc(need.group(1)) if need else "—"}</code></div>'
            f'<div><b>Thêm vào ctx:</b> <code>{esc(give.group(1)) if give else "—"}</code></div></div>')


def build(output=OUT):
    order = run_order()
    toc, body, stats = [], [], {"xong": 0, "viết một phần": 0, "chưa viết": 0, "—": 0}

    def add(card):
        html_, fid, rel, st = card
        stats[st] += 1
        return html_, fid, rel

    # ---- gốc
    sec = ['<h2 id="goc">Thư mục gốc</h2>']
    toc.append('<a class="t2" href="#goc">Thư mục gốc</a>')
    for name in ("config.py", "run_all.py"):
        c, fid, rel = add(file_card(ROOT / name))
        sec.append(c); toc.append(f'<a class="t3" href="#{fid}">{esc(rel)}</a>')
    body.append("".join(sec))

    # ---- shared + các bước
    for folder_name in ["shared"] + order:
        folder = SRC / folder_name
        title, data, slides = STEP_INFO.get(folder_name, (folder_name, "—", "—"))
        sid = "s-" + folder_name
        toc.append(f'<a class="t2" href="#{sid}">{esc(title)}</a>')
        sec = [f'<h2 id="{sid}">{esc(title)} <code class="dir">src/{folder_name}/</code></h2>']
        if folder_name != "shared":
            sec.append(f'<div class="meta"><span><b>Dữ liệu:</b> {esc(data)}</span><span><b>Slide:</b> {esc(slides)}</span></div>')
        sec.append(ctx_line(folder))
        for f in step_files(folder):
            c, fid, rel = add(file_card(f))
            sec.append(c); toc.append(f'<a class="t3" href="#{fid}">{esc(f.name)}</a>')
        body.append("".join(sec))

    # ---- tests + tools
    for folder_name, title in (("tests", "Kiểm chứng (tests/)"), ("tools", "Công cụ (tools/)")):
        sid = "s-" + folder_name
        toc.append(f'<a class="t2" href="#{sid}">{esc(title)}</a>')
        sec = [f'<h2 id="{sid}">{esc(title)}</h2>']
        for f in sorted((ROOT / folder_name).glob("*.py")):
            if f.name == "__init__.py":
                continue
            c, fid, rel = add(file_card(f))
            sec.append(c); toc.append(f'<a class="t3" href="#{fid}">{esc(f.name)}</a>')
        body.append("".join(sec))

    flow = " → ".join(f'<a href="#s-{s}">{esc(STEP_INFO.get(s, (s,))[0])}</a>' for s in order)
    tree = """code_gmm/
├── config.py            mọi tham số (một chỗ duy nhất)
├── run_all.py           chạy lần lượt các bước, truyền ctx
├── data/                BankChurners.csv
├── src/
│   ├── shared/          dùng chung: kho số cho slide, theme hình, EM tự cài
│   ├── step1_preprocessing/    B1
│   ├── step2_model_selection/  B2
│   ├── step3_training/         B3
│   ├── step4_evaluation/       B4
│   ├── step5_posthoc/          B5
│   └── appendix/               phụ lục
├── tests/               kiểm chứng cài đặt EM
├── tools/               kiểm số slide, sinh notebook, sinh tài liệu này
├── notebooks/           notebook sinh tự động từ src/
└── outputs/             numbers.json, tables/, figures/ (sinh khi chạy)"""
    intro = f"""
<section class="intro" id="tong-quan">
<h2>Tổng quan</h2>
<p><b>Nguyên tắc:</b> code là nguồn số liệu duy nhất cho slide. Mọi con số trên slide lấy từ <code>outputs/numbers.json</code>, mọi hình lấy từ <code>outputs/figures/</code>.</p>
<div class="flow"><b>Luồng chạy</b> (<code>python run_all.py</code>): {flow}</div>
<p>Mỗi bước là một thư mục trong <code>src/</code>, tổ chức như component của frontend:</p>
<table class="funcs"><thead><tr><th>File</th><th>Vai trò</th><th>Tương đương frontend</th></tr></thead><tbody>
<tr><td><code>__init__.py</code></td><td>Chỉ export <code>run</code></td><td><code>index.js</code></td></tr>
<tr><td><code>pipeline.py</code></td><td><code>run(ctx, store)</code>: gọi các phần, ghi số, trả <code>ctx</code></td><td>Component cha</td></tr>
<tr><td><code>&lt;phần&gt;.py</code></td><td>Logic từng phần</td><td>Component con / hook</td></tr>
<tr><td><code>figures.py</code></td><td>Hình của bước</td><td>Phần view</td></tr>
</tbody></table>
<p><b><code>ctx</code></b> là dict truyền qua các bước (như props/state); <b><code>store</code></b> (<code>NumberStore</code>) ghi các con số dùng trên slide.</p>
<pre class="tree">{esc(tree)}</pre>
<div class="stats"><b>Trạng thái code:</b>
<span class="badge ok">xong {stats['xong']}</span>
<span class="badge part">viết một phần {stats['viết một phần']}</span>
<span class="badge todo">chưa viết {stats['chưa viết']}</span>
<span class="badge none">không có hàm {stats['—']}</span></div>
</section>"""
    toc.insert(0, '<a class="t2" href="#tong-quan">Tổng quan</a>')
    page = TEMPLATE.replace("{{TOC}}", "".join(toc)).replace("{{BODY}}", intro + "".join(body))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    print(f"Đã sinh {output} · {sum(stats.values())} file · {stats}")


TEMPLATE = """<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hướng dẫn code — GMM–EM BankChurners</title>
<style>
:root{--bg:#f9f9f7;--card:#fcfcfb;--fg:#0b0b0b;--fg2:#52514e;--muted:#898781;--bd:#e1e0d9;--ac:#2a78d6;--code:#f0efec;
--ok:#006300;--okb:#e3f2e3;--part:#8a5a00;--partb:#fbefd5;--todo:#9b2c2c;--todob:#fbe4e4}
@media(prefers-color-scheme:dark){:root{--bg:#0d0d0d;--card:#1a1a19;--fg:#f0efec;--fg2:#c3c2b7;--muted:#898781;--bd:#2c2c2a;--ac:#3987e5;--code:#262624;
--ok:#0ca30c;--okb:#14281a;--part:#e0a020;--partb:#2e2410;--todo:#e66767;--todob:#2e1717}}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:16px}
body{margin:0;font:15px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--bg);color:var(--fg);display:flex}
nav{flex:0 0 280px;position:sticky;top:0;height:100vh;overflow:auto;padding:20px 14px;border-right:1px solid var(--bd);background:var(--card)}
nav .brand{font-weight:700;margin-bottom:12px}
nav a{display:block;text-decoration:none;color:var(--fg2);padding:2px 6px;border-radius:4px;line-height:1.35}
nav a:hover{background:var(--code);color:var(--fg)}
nav a.t2{font-weight:600;margin-top:10px}nav a.t3{padding-left:18px;font-size:13px;font-family:Consolas,monospace}
main{flex:1;min-width:0;max-width:1100px;padding:24px 36px 80px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:20px;margin:40px 0 12px;padding-bottom:6px;border-bottom:2px solid var(--ac)}
code{font:13px Consolas,monospace;background:var(--code);padding:1px 5px;border-radius:4px}
code.dir{font-size:13px;color:var(--fg2)}
pre{background:var(--code);padding:12px 14px;border-radius:8px;overflow:auto;font:13px/1.5 Consolas,monospace}
.sub{color:var(--fg2);margin:0 0 8px}
.file{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:14px 18px;margin:12px 0}
.fhead{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.fname{font-size:14px;font-weight:600}
.role{color:var(--fg2);font-style:italic;margin:6px 0}
.badge{font-size:12px;padding:1px 9px;border-radius:999px;font-weight:600;white-space:nowrap}
.badge.ok{background:var(--okb);color:var(--ok)}.badge.part{background:var(--partb);color:var(--part)}
.badge.todo{background:var(--todob);color:var(--todo)}.badge.none{background:var(--code);color:var(--muted)}
.tag{font-size:11px;color:var(--todo);margin-left:4px}
table{width:100%;border-collapse:collapse;margin:10px 0;font-size:14px}
th,td{text-align:left;vertical-align:top;padding:7px 10px;border-bottom:1px solid var(--bd)}
th{background:var(--code);font-weight:600}td p{margin:0 0 4px}td ul{margin:0;padding-left:18px}
table.funcs td:first-child{width:38%}table.consts td:first-child{width:22%}
.meta{display:flex;gap:24px;color:var(--fg2);margin:-4px 0 8px;flex-wrap:wrap}
.ctx{background:var(--card);border-left:3px solid var(--ac);padding:8px 12px;margin:8px 0;border-radius:0 6px 6px 0}
.flow{background:var(--card);border:1px solid var(--bd);border-radius:8px;padding:10px 14px;margin:10px 0}
.flow a{color:var(--ac);text-decoration:none}.stats{margin:10px 0;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.muted{color:var(--muted)}
@media(max-width:900px){body{display:block}nav{position:static;height:auto}main{padding:16px}}
@media print{nav{display:none}.file{break-inside:avoid}}
</style></head><body>
<nav><div class="brand">GMM–EM · Hướng dẫn code</div>{{TOC}}</nav>
<main><h1>Hướng dẫn code — GMM–EM phân khúc thẻ tín dụng</h1>
<p class="sub">Sinh tự động từ code bằng <code>tools/build_docs.py</code>. Nội dung lấy từ docstring; sửa code rồi chạy lại script để cập nhật.</p>
{{BODY}}</main></body></html>"""

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT,
                        help="đường dẫn HTML đích (mặc định docs/CODE_GUIDE.html)")
    build(parser.parse_args().output)

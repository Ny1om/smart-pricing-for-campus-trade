"""为第二批网图生成可交互筛选页：勾选保留、改类目/成色，导出 labels CSV。

用法：ml/.venv/Scripts/python.exe scripts/build_screening_page.py [--dir data/images/web2]
"""
import argparse
import csv
import html as H
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAT_NAME = {1: "书籍教材", 2: "电子产品", 3: "生活用品", 4: "运动器材", 5: "衣物鞋帽", 6: "其他"}
COND_NAME = {1: "全新/几乎全新", 2: "九成新", 3: "八成新", 4: "七成及以下"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/images/web2")
    args = ap.parse_args()
    out = (ROOT / args.dir).resolve()
    rel_dir = out.relative_to(ROOT / "data" / "images").as_posix()

    rows = list(csv.DictReader((out / "candidates.csv").open(encoding="utf-8-sig")))
    cards = []
    for r in rows:
        key = Path(r["file"]).stem
        cat_opts = "".join(
            f"<option value='{c}'{' selected' if str(c) == r['category_id'] else ''}>{c} {CAT_NAME[c]}</option>"
            for c in CAT_NAME)
        cond_opts = "".join(
            f"<option value='{c}'{' selected' if str(c) == r['condition_suggested'] else ''}>{c} {COND_NAME[c]}</option>"
            for c in COND_NAME)
        cards.append(
            f"<figure data-key='{key}' data-title='{H.escape(r['title'], quote=True)}' "
            f"data-source='{H.escape(r['source'], quote=True)}' data-query='{H.escape(r['query'], quote=True)}'>"
            f"<img src='{r['file']}' loading='lazy'>"
            f"<figcaption><label><input type='checkbox' class='keep' checked> 保留</label> "
            f"<b>{key}</b><br>{H.escape(r['title'])}"
            f"<br><select class='cat'>{cat_opts}</select>"
            f"<br><select class='cond'>{cond_opts}</select></figcaption></figure>")

    page = f"""<!doctype html><meta charset='utf-8'><title>第二批网图筛选</title>
<style>
body{{font-family:sans-serif;margin:20px;background:#fafafa}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:14px}}
figure{{margin:0;border:1px solid #ddd;padding:6px;border-radius:6px;background:#fff}}
img{{width:100%;height:190px;object-fit:cover}}
figcaption{{font-size:12px;line-height:1.7;margin-top:4px}}
select{{width:100%;margin-top:2px}}
.bar{{position:sticky;top:0;background:#fff;padding:10px;border-bottom:1px solid #ccc;z-index:9}}
button{{padding:6px 14px;font-size:14px}}
</style>
<div class='bar'><b>{len(rows)} 张候选</b> · 取消勾选=丢弃；类目/成色可改；完成后点
<button id='exp'>导出 labels_web2.csv</button> <span id='msg'></span></div>
<div class='grid'>{''.join(cards)}</div>
<script>
document.getElementById('exp').onclick = () => {{
  const rows = [['file','category_id','condition_rank','title','source','query']];
  document.querySelectorAll('figure').forEach(f => {{
    if (!f.querySelector('.keep').checked) return;
    rows.push(['{rel_dir}/raw/' + f.dataset.key + '.jpg',
      f.querySelector('.cat').value, f.querySelector('.cond').value,
      f.dataset.title, f.dataset.source, f.dataset.query]);
  }});
  const esc = v => '"' + String(v).replace(/"/g, '""') + '"';
  const csv = '\\ufeff' + rows.map(r => r.map(esc).join(',')).join('\\r\\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], {{type: 'text/csv'}}));
  a.download = 'labels_web2.csv';
  a.click();
  document.getElementById('msg').textContent = '已导出 ' + (rows.length - 1) + ' 张';
}};
</script>"""
    (out / "review.html").write_text(page, encoding="utf-8")
    print("wrote", out / "review.html", f"({len(rows)} cards)")


if __name__ == "__main__":
    main()
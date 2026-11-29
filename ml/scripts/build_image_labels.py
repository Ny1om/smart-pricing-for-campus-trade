"""由候选清单生成最终标注表 labels.csv 与人工复核页 review.html。"""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "data" / "images"

DROP = {"b3", "b5", "b8", "p1", "p4", "d3", "s2"}
OVERRIDE = {
    # key: (category_id or None, condition_rank or None)
    "s11": (5, 1),   # 实为篮球鞋而非篮球
    "d7": (None, 2),
    "a3": (None, 3),
    "a10": (None, 2),
}

CAT_NAME = {1: "书籍教材", 2: "电子产品", 3: "生活用品", 4: "运动器材", 5: "衣物鞋帽", 6: "其他"}
COND_NAME = {1: "全新/几乎全新", 2: "九成新", 3: "八成新", 4: "七成及以下"}


def main():
    cands = json.loads((IMG / "candidates.json").read_text(encoding="utf-8"))
    rows = []
    for c in cands:
        if c["key"] in DROP:
            continue
        if not (IMG / "raw" / f"{c['key']}.jpg").exists():
            continue
        cat = c["cat"]
        cond = c["suggested"]
        if c["key"] in OVERRIDE:
            oc, on = OVERRIDE[c["key"]]
            cat = oc or cat
            cond = on or cond
        rows.append({"file": f"raw/{c['key']}.jpg", "category_id": cat, "condition_rank": cond,
                     "title": c["title"], "source": c["host"], "query": c["query"]})

    with (IMG / "labels.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=["file", "category_id", "condition_rank", "title", "source", "query"])
        wr.writeheader()
        wr.writerows(rows)

    by_cat = Counter(r["category_id"] for r in rows)
    by_cond = Counter(r["condition_rank"] for r in rows)
    print("total:", len(rows))
    print("by category:", {CAT_NAME[k]: v for k, v in sorted(by_cat.items())})
    print("by condition:", {COND_NAME[k]: v for k, v in sorted(by_cond.items())})

    html = ["<!doctype html><meta charset='utf-8'><title>图片标注复核</title>",
            "<style>body{font-family:sans-serif;margin:20px} .grid{display:grid;",
            "grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:14px}",
            "figure{margin:0;border:1px solid #ddd;padding:6px;border-radius:6px}",
            "img{width:100%;height:180px;object-fit:cover}",
            "figcaption{font-size:12px;line-height:1.5;margin-top:4px}</style>",
            f"<h2>候选图片复核（{len(rows)} 张，直接编辑 labels.csv 改标签）</h2><div class='grid'>"]
    for k, v in sorted(by_cond.items()):
        html.append(f"<p><b>{COND_NAME[k]}</b>：{v} 张</p>")
    for r in rows:
        html.append(
            f"<figure><img src='{r['file']}'><figcaption>"
            f"<b>{Path(r['file']).stem}</b> · 类{r['category_id']} {CAT_NAME[r['category_id']]}"
            f" · 成色{r['condition_rank']} {COND_NAME[r['condition_rank']]}<br>{r['title']}</figcaption></figure>")
    html.append("</div>")
    (IMG / "review.html").write_text("\n".join(html), encoding="utf-8")


if __name__ == "__main__":
    main()
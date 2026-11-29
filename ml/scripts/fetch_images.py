"""下载 B 路线候选图片：校验、转 JPEG、生成预览与联系表。

用法：ml/.venv/Scripts/python.exe scripts/fetch_images.py
"""
import argparse
import csv
import io
import json
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "data" / "images"

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")

REFERERS = {
    "xhscdn.com": "https://www.xiaohongshu.com/",
    "xiaohongshu.com": "https://www.xiaohongshu.com/",
    "alicdn.com": "https://www.taobao.com/",
    "jianshu.io": "https://www.jianshu.com/",
    "pddpic.com": "https://mobile.yangkeduo.com/",
    "hdslb.com": "https://www.bilibili.com/",
    "qj023.com": "http://www.qj023.com/",
    "zhimg.com": "https://www.zhihu.com/",
    "58cdn.com.cn": "https://www.58.com/",
    "360buyimg.com": "https://item.jd.com/",
    "itc.cn": "https://www.sohu.com/",
    "doubanio.com": "https://www.douban.com/",
    "smzdm.com": "https://www.smzdm.com/",
    "zdmimg.com": "https://www.smzdm.com/",
    "jmbbs.com": "https://www.jmbbs.com/",
    "tiebapic.baidu.com": "https://tieba.baidu.com/",
    "baidu.com": "https://image.baidu.com/",
}


def _referer(url: str) -> str:
    for h, r in REFERERS.items():
        if h in url:
            return r
    return "https://www.baidu.com/"


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": _referer(url)})
    with urllib.request.urlopen(req, timeout=25) as r:
        return r.read()


def to_jpeg(data: bytes, dest: Path) -> tuple[int, int]:
    im = Image.open(io.BytesIO(data))
    im.load()
    if im.mode not in ("RGB", "L"):
        im = im.convert("RGB")
    w, h = im.size
    scale = min(1.0, 1024.0 / max(w, h))
    if scale < 1.0:
        im = im.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    im.save(dest, "JPEG", quality=92)
    return im.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=Path, default=IMG_DIR / "candidates.json")
    ap.add_argument("--outdir", type=Path, default=IMG_DIR,
                    help="输出目录，内部建立 raw/ 与 candidates.csv、contact_sheet.jpg")
    args = ap.parse_args()
    out = args.outdir
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    cands = json.loads(args.candidates.read_text(encoding="utf-8"))
    ok, bad = [], []
    for c in cands:
        dest = raw / f"{c['key']}.jpg"
        try:
            if dest.exists():
                with Image.open(dest) as im:
                    w, h = im.size
            else:
                data = fetch(c["url"])
                w, h = to_jpeg(data, dest)
            if min(w, h) < 400:
                raise ValueError(f"too small {w}x{h}")
            c["file"] = f"raw/{c['key']}.jpg"
            c["width"], c["height"] = w, h
            ok.append(c)
        except Exception as e:  # noqa: BLE001 - 逐条记录失败原因
            bad.append({"key": c["key"], "url": c["url"], "err": str(e)[:120]})
            if dest.exists():
                dest.unlink()

    fields = ["file", "category_id", "condition_suggested", "title", "source", "query", "width", "height"]
    with (out / "candidates.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for c in ok:
            wr.writerow({"file": c["file"], "category_id": c["cat"], "condition_suggested": c["suggested"],
                         "title": c["title"], "source": c["host"], "query": c["query"],
                         "width": c["width"], "height": c["height"]})

    # 联系表：4 列，方便快速目检
    cell, cols = 320, 4
    rows = (len(ok) + cols - 1) // cols
    sheet = Image.new("RGB", (cell * cols, (cell + 28) * rows), "white")
    dr = ImageDraw.Draw(sheet)
    for i, c in enumerate(ok):
        im = Image.open(out / c["file"])
        im.thumbnail((cell, cell))
        x, y = (i % cols) * cell, (i // cols) * (cell + 28)
        sheet.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
        dr.text((x + 4, y + cell + 6), f"{c['key']}  cat{c['cat']}  cond~{c['suggested']}", fill="black")
    sheet.save(out / "contact_sheet.jpg", quality=88)

    (out / "download_log.json").write_text(
        json.dumps({"ok": len(ok), "bad": bad}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"downloaded {len(ok)}/{len(cands)}; failed {len(bad)}")
    for b in bad:
        print(" FAIL", b["key"], b["err"])
    from collections import Counter
    print("by category:", dict(sorted(Counter(c["cat"] for c in ok).items())))


if __name__ == "__main__":
    main()
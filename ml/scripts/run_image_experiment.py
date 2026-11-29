"""V2-2 小样本视觉实验：成色 4 分类，ResNet18 冻结特征 vs 标题文本基线。

用法：ml/.venv/Scripts/python.exe scripts/run_image_experiment.py
数据：ml/data/images/labels.csv（45 张公开网络图片，人工标注）
"""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features.image_features import extract_embeddings

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "data" / "images"
OUT = ROOT / "artifacts" / "vision"
OUT.mkdir(parents=True, exist_ok=True)
COND = {1: "全新/几乎全新", 2: "九成新", 3: "八成新", 4: "七成及以下"}


def item_type(stem: str) -> str:
    """中性物品名：去掉成色词，避免文本基线泄漏标签。"""
    key = stem.split("_")[0]
    if key.startswith("b"):
        return "二手教材"
    if key.startswith("l"):
        return "笔记本电脑"
    if key.startswith("p"):
        return "手机"
    if key == "a11":
        return "运动鞋"
    if key.startswith("a"):
        return "帆布鞋" if key in {"a6", "a7", "a9", "a10"} else "运动鞋"
    if key.startswith("s"):
        return "羽毛球拍" if key in {"s13", "s15"} else "篮球"
    if key.startswith("o"):
        return "自行车" if key in {"o1", "o2", "o3", "o4"} else "吉他"
    return "台灯" if key in {"d1", "d2", "d3", "d9", "d10"} else "保温杯"


CAT_GENERIC = {1: "二手教材", 2: "笔记本电脑", 3: "生活用品", 4: "运动器材", 5: "衣物鞋帽", 6: "吉他"}


def load_labels():
    rows = list(csv.DictReader((IMG / "labels.csv").open(encoding="utf-8-sig")))
    paths = [IMG / r["file"] for r in rows]
    y = np.array([int(r["condition_rank"]) for r in rows])
    titles = [item_type(Path(r["file"]).stem) for r in rows]

    # 第二批网图：web2/labels.csv（筛选页导出后放入），文本基线用品类通用名
    web2 = IMG / "web2" / "labels.csv"
    if web2.exists():
        for r in csv.DictReader(web2.open(encoding="utf-8-sig")):
            rows.append(r)
            paths.append(IMG / r["file"])
            y = np.append(y, int(r["condition_rank"]))
            titles.append(CAT_GENERIC.get(int(r["category_id"]), "物品"))

    # 自拍样本：文件名 类别号_成色_序号.jpg，例如 2_2_01.jpg
    import re
    for p in sorted((IMG / "self").glob("*")):
        m = re.match(r"^([1-6])_([1-4])_\d+", p.stem)
        if not m or p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        rows.append({"file": f"self/{p.name}", "category_id": m.group(1),
                     "condition_rank": m.group(2), "title": "", "source": "self", "query": ""})
        paths.append(p)
        y = np.append(y, int(m.group(2)))
        titles.append(CAT_GENERIC[int(m.group(1))])
    return rows, paths, y, titles


def evaluate(name, X, y, cv):
    accs, f1s = [], []
    for tr, te in cv.split(X, y):
        clf = make_pipeline(StandardScaler(with_mean=True),
                            LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        accs.append(accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, average="macro", zero_division=0))
    return {"accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
            "macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s))}


def main():
    t0 = time.time()
    rows, paths, y, titles = load_labels()
    classes = sorted(set(y.tolist()))
    print(f"images={len(rows)}  classes={dict(zip(*np.unique(y, return_counts=True)))}")

    X_img = extract_embeddings(paths)
    X_txt = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 2)).fit_transform(titles).toarray()
    print(f"embeddings={X_img.shape}  text_tfidf={X_txt.shape}")

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    maj = max(Counter(y.tolist()).values()) / len(y)
    res = {
        "majority": {"accuracy_mean": maj, "accuracy_std": 0.0, "macro_f1_mean": 0.0, "macro_f1_std": 0.0},
        "title_text": evaluate("text", X_txt, y, cv),
        "resnet18_image": evaluate("image", X_img, y, cv),
        "text+image": evaluate("both", np.hstack([X_txt, X_img]), y, cv),
    }
    for k, v in res.items():
        print(f"{k:15s} acc={v['accuracy_mean']:.3f}±{v['accuracy_std']:.3f}  macroF1={v['macro_f1_mean']:.3f}")

    # 管线有效性 sanity check：同样的 embedding 做 6 类品类分类
    y_cat = np.array([int(r["category_id"]) for r in rows])
    res["category_sanity"] = evaluate("cat", X_img, y_cat, cv)
    print(f"category(6cls)  acc={res['category_sanity']['accuracy_mean']:.3f}"
          f"±{res['category_sanity']['accuracy_std']:.3f}")

    # 成色二分：新/较新(1-2) vs 旧(3-4)
    y_bin = (y >= 3).astype(int)
    res["condition_binary"] = evaluate("bin", X_img, y_bin, cv)
    res["condition_binary_majority"] = {"accuracy_mean": max(y_bin.mean(), 1 - y_bin.mean()),
                                        "accuracy_std": 0.0, "macro_f1_mean": 0.0, "macro_f1_std": 0.0}
    print(f"cond binary     acc={res['condition_binary']['accuracy_mean']:.3f}"
          f"±{res['condition_binary']['accuracy_std']:.3f} (majority {res['condition_binary_majority']['accuracy_mean']:.3f})")

    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))
    oof = cross_val_predict(clf, X_img, y, cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=42))
    cm = confusion_matrix(y, oof, labels=classes)
    per_cls = {COND[c]: float(cm[i, i] / max(cm[i].sum(), 1)) for i, c in enumerate(classes)}
    print("OOF per-class recall:", {k: round(v, 2) for k, v in per_cls.items()})

    # 域偏移：网图训练 → 自拍测试
    src = np.array(["self" if r["file"].startswith("self/") else "web" for r in rows])
    if (src == "self").sum() >= 10 and (src == "web").sum() >= 10:
        tr, te = src == "web", src == "self"
        clf.fit(X_img[tr], y[tr])
        pred = clf.predict(X_img[te])
        shift = {
            "n_train_web": int(tr.sum()), "n_test_self": int(te.sum()),
            "accuracy": float(accuracy_score(y[te], pred)),
            "macro_f1": float(f1_score(y[te], pred, average="macro", zero_division=0)),
            "self_majority_baseline": float(max(np.bincount(y[te])) / te.sum()),
            "pred_distribution": {COND[int(k)]: int(v) for k, v in zip(*np.unique(pred, return_counts=True))},
        }
        res["web_to_self_shift"] = shift
        print(f"web->self       acc={shift['accuracy']:.3f}  (self majority {shift['self_majority_baseline']:.3f})")

    ver = time.strftime("%Y%m%d_%H%M%S")
    (OUT / f"condition_report_{ver}.json").write_text(json.dumps({
        "version": ver,
        "dataset": {"n_images": len(rows), "categories": len({r["category_id"] for r in rows}),
                    "condition_counts": {COND[int(k)]: int(v) for k, v in Counter(y.tolist()).items()},
                    "source": "公开网络图片（百度图片检索），人工标注成色"},
        "protocol": "RepeatedStratifiedKFold(5x5), LogisticRegression(class_weight=balanced)",
        "metrics": res,
        "confusion_matrix": {"labels": [COND[c] for c in classes], "matrix": cm.tolist()},
        "per_class_recall_oof": per_cls,
        "elapsed_sec": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez(OUT / f"image_embeddings_{ver}.npz", X=X_img, y=y,
             files=np.array([r["file"] for r in rows]))

    fig, ax = plt.subplots(figsize=(4.6, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), [COND[c] for c in classes], rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), [COND[c] for c in classes])
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(OUT / f"confusion_matrix_{ver}.png", dpi=150)
    print("saved:", OUT / f"condition_report_{ver}.json")


if __name__ == "__main__":
    sys.exit(main())
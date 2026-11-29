# -*- coding: utf-8 -*-
"""V2-3 稀疏用户兜底：按活跃度分层，比较 热门 / BPR / 内容召回 / LTR 排序。

动机：新用户无行为时无法个性化，需要一个不依赖历史交互的兜底策略。
数据限制：数据集过滤了交互 <3 的用户，**真正零行为用户无法离线评估**；
这里用「低活跃用户」（训练交互数最低的 1/3）作为冷启动代理，
看内容召回是否更适合作为兜底路径，并把结论写成服务层规则。

用法：ml/.venv/Scripts/python.exe models/recsys/cold_start.py
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import pickle
import time
from datetime import datetime

import numpy as np

from config import ARTIFACTS
from evaluation.recsys_metrics import (
    catalog_coverage, evaluate_recommendations, per_user_metrics,
    bootstrap_delta_ci, bootstrap_ci,
)
from features.build_recsys_data import RecSysData

RECSYS_DIR = ARTIFACTS / "recsys"
K = 10


def main() -> None:
    t0 = time.time()
    print("=" * 74)
    print("V2-3 稀疏用户兜底实验（按活跃度分层）")
    print("=" * 74)

    data = RecSysData()
    with open(sorted(RECSYS_DIR.glob("ranker_preds_*.pkl"))[-1], "rb") as f:
        rp = pickle.load(f)
    with open(RECSYS_DIR / "recall_results.pkl", "rb") as f:
        rc = pickle.load(f)

    val_users = sorted(rp["val_users"])
    gt = rp["gt_val"]
    act = data.train.groupby("user_id").size().to_dict()

    preds = {
        "hot": {u: [g for g, _ in rc["hot"].get(u, [])[:K]] for u in val_users},
        "bpr": {u: [g for g, _ in rc["bpr"].get(u, [])[:K]] for u in val_users},
        "content": {u: [g for g, _ in rc["content"].get(u, [])[:K]] for u in val_users},
        "ltr": {u: rp["pred"][u][:K] for u in val_users},
    }

    # 全局质量先验：成色 45% + 折扣 30% + 新鲜度 25%，不需要任何用户历史
    it = data.items.drop_duplicates("item_id").set_index("item_id")
    it = it.reindex(data.item_ids).dropna(subset=["condition_rank", "price_clean", "original_price"])
    cond_q = (5 - it["condition_rank"].clip(1, 4)) / 4
    disc = (1 - it["price_clean"] / it["original_price"].clip(lower=1)).clip(0, 1)
    fresh = np.exp(-it["days_ago"] / 60)
    qs = (0.45 * cond_q + 0.30 * disc + 0.25 * fresh).sort_values(ascending=False)
    quality_top = qs.head(K).index.tolist()
    preds["quality"] = {u: quality_top for u in val_users}

    vals = np.array([act.get(u, 0) for u in val_users])
    q1, q2 = np.quantile(vals, [1 / 3, 2 / 3])
    buckets = {
        "低活跃": [u for u, v in zip(val_users, vals) if v <= q1],
        "中活跃": [u for u, v in zip(val_users, vals) if q1 < v <= q2],
        "高活跃": [u for u, v in zip(val_users, vals) if v > q2],
    }

    out = {"buckets": {}, "n_items": data.n_items,
           "interaction_quantiles": {"q33": float(q1), "q67": float(q2)}}
    for name, users in buckets.items():
        print(f"\n[{name}] {len(users)} 人（训练交互 ≤{vals[vals <= q1].max() if name == '低活跃' else '—'}）")
        row = {"n_users": len(users), "metrics": {}}
        for pname, pred in preds.items():
            p = {u: pred[u] for u in users}
            m = evaluate_recommendations(p, gt, (K,))
            cov = catalog_coverage([p[u] for u in users], data.n_items, K)
            row["metrics"][pname] = {
                "NDCG@10": m[f"NDCG@{K}"], "Recall@10": m[f"Recall@{K}"],
                "HitRate@10": m[f"HitRate@{K}"], "coverage": cov,
            }
            print(f"  {pname:8s} NDCG={m[f'NDCG@{K}']:.4f}  Recall={m[f'Recall@{K}']:.4f}"
                  f"  Hit={m[f'HitRate@{K}']:.4f}  覆盖率={cov:.4f}")
        out["buckets"][name] = row

    # 低活跃：内容召回 vs LTR 的配对 Bootstrap 差值
    low = buckets["低活跃"]
    vc = per_user_metrics({u: preds["content"][u] for u in low}, gt, K)
    vl = per_user_metrics({u: preds["ltr"][u] for u in low}, gt, K)
    idx = {int(u): i for i, u in enumerate(vl["users"])}
    pos = np.array([idx[int(u)] for u in vc["users"]])
    d = {m: bootstrap_delta_ci(vc[m], vl[m][pos]) for m in ("ndcg", "recall", "hit")}
    out["low_activity_content_minus_ltr"] = {
        m: {"delta": v["delta"], "lo": v["lo"], "hi": v["hi"]} for m, v in d.items()}
    print(f"\n低活跃 内容召回 - LTR: dNDCG={d['ndcg']['delta']:+.4f} "
          f"[{d['ndcg']['lo']:+.4f}, {d['ndcg']['hi']:+.4f}]  "
          f"dHit={d['hit']['delta']:+.4f} "
          f"[{d['hit']['lo']:+.4f}, {d['hit']['hi']:+.4f}]")

    # 各策略在低活跃组内的指标区间（辅助报告）
    out["low_activity_ci"] = {}
    for pname, key in [("content", "content"), ("ltr", "ltr")]:
        v = per_user_metrics({u: preds[key][u] for u in low}, gt, K)
        out["low_activity_ci"][pname] = {
            "NDCG@10": bootstrap_ci(v["ndcg"]),
            "HitRate@10": bootstrap_ci(v["hit"]),
        }

    ver = datetime.now().strftime("%Y%m%d_%H%M%S")
    out.update({"version": ver, "elapsed_sec": round(time.time() - t0, 1),
                "note": "零交互真实用户无法离线评估；低活跃=训练交互数最低的1/3"})
    with open(RECSYS_DIR / f"cold_start_report_{ver}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n已保存: {RECSYS_DIR} (版本 {ver})")


if __name__ == "__main__":
    main()
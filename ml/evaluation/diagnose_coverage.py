# -*- coding: utf-8 -*-
"""
推荐覆盖率诊断

背景：消融实验显示完整模型覆盖率仅 0.0761（2314 个商品中只有 176 个被推荐过），
且 hot_score 的 gain 是第二名的 7 倍。这意味着推荐严重集中于少数热门商品，
长尾商品几乎没有曝光机会——这是真实推荐系统的核心业务指标之一。

本脚本定位根因：
  1. 推荐结果在各商品的分布（是否幂律集中）
  2. hot_score 特征如何主导排序
  3. 用户实际兴趣分布 vs 推荐分布 的偏差
  4. 覆盖率随 K 的变化
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import pickle
from collections import Counter

import numpy as np
import pandas as pd

from config import ARTIFACTS
from features.build_recsys_data import RecSysData

RECSYS_DIR = ARTIFACTS / "recsys"


def main() -> None:
    print("=" * 74)
    print("推荐覆盖率诊断")
    print("=" * 74)

    data = RecSysData()
    ranker_files = sorted(RECSYS_DIR.glob("ranker_preds_*.pkl"))
    with open(ranker_files[-1], "rb") as f:
        rp = pickle.load(f)

    pred = rp["pred"]            # {user: [goods_id,...]}
    val_users = rp["val_users"]
    gt_val = rp["gt_val"]
    meta_all = rp["meta_all"]
    val_idx = rp["val_idx"]
    X_all = rp["X_all"]

    n_items = data.n_items
    print(f"\n商品总数: {n_items:,}  验证用户: {len(val_users):,}")

    # ---- 1. 覆盖率随 K 变化 ----
    print("\n" + "-" * 74)
    print("[1] 覆盖率随 TopK 变化")
    print("-" * 74)
    for k in [10, 20, 50, 100]:
        rec_set = set()
        for u in val_users:
            rec_set.update(pred.get(u, [])[:k])
        print(f"    Top{k:<4} 覆盖商品 {len(rec_set):>5,} / {n_items:,} = {len(rec_set)/n_items:.4f}")

    # ---- 2. 推荐结果的集中度 ----
    print("\n" + "-" * 74)
    print("[2] 推荐商品分布集中度（Top10）")
    print("-" * 74)
    cnt = Counter()
    for u in val_users:
        cnt.update(pred.get(u, [])[:10])
    total_slots = sum(cnt.values())
    top = cnt.most_common(10)
    idx = data.items.set_index("item_id")
    for gid, c in top:
        title = idx.loc[gid]["title"] if gid in idx.index else "?"
        print(f"    {c:>5} 次 ({c/total_slots*100:>5.1f}%)  {title[:42]}")

    # 基尼系数：衡量推荐资源的分配不均程度
    counts = np.array(sorted(cnt.values(), reverse=True), dtype=float)
    all_counts = np.zeros(n_items)
    for i, g in enumerate(data.item_ids):
        all_counts[i] = cnt.get(g, 0)
    s = np.sort(all_counts)
    n = len(s)
    gini = (2 * np.sum((np.arange(1, n + 1)) * s) / (n * np.sum(s))) - (n + 1) / n
    print(f"\n    推荐分配的基尼系数 = {gini:.4f}  (0=完全均匀, 1=完全集中)")

    # ---- 3. 用户兴趣 vs 推荐分布 ----
    print("\n" + "-" * 74)
    print("[3] 用户真实兴趣分布 vs 推荐分布（按品类）")
    print("-" * 74)
    cat = data.item_category

    gt_cat, rec_cat = Counter(), Counter()
    for u in val_users:
        for g in gt_val.get(u, set()):
            if g in cat:
                gt_cat[cat[g]] += 1
        for g in pred.get(u, [])[:10]:
            if g in cat:
                rec_cat[cat[g]] += 1

    gt_tot, rec_tot = sum(gt_cat.values()), sum(rec_cat.values())
    cat_names = {1: "书籍教材", 2: "电子产品", 3: "生活用品",
                 4: "运动器材", 5: "衣物鞋帽", 6: "其他"}
    print(f"    {'品类':<10} {'真实兴趣':>9} {'推荐占比':>9} {'偏差':>8}")
    for c in sorted(cat_names):
        g_pct = gt_cat.get(c, 0) / gt_tot * 100
        r_pct = rec_cat.get(c, 0) / rec_tot * 100
        print(f"    {cat_names[c]:<10} {g_pct:>8.1f}% {r_pct:>8.1f}% {r_pct-g_pct:>+7.1f}%")

    # ---- 4. hot_score 主导性分析 ----
    print("\n" + "-" * 74)
    print("[4] hot_score 主导性分析")
    print("-" * 74)
    meta_val = [meta_all[i] for i in val_idx]
    X_val = X_all[val_idx]

    feat_names = ["hot_score", "itemcf_score", "bpr_score", "content_score",
                  "n_recall_sources", "best_recall_rank", "user_activity",
                  "user_n_items", "user_avg_price_log", "item_price_log",
                  "item_discount_log", "item_retain_ratio", "item_popularity",
                  "item_days_log", "item_condition", "item_use_months",
                  "item_category", "user_cat_pref", "price_ratio_to_user",
                  "price_deviation_log"]

    import joblib
    rk = joblib.load(sorted(RECSYS_DIR.glob("ranker_2*.pkl"))[-1])
    model = rk["model"]
    imp = model.feature_importance("gain")
    top_i = int(np.argmax(imp))
    print(f"    最重要特征: {feat_names[top_i]} (gain={imp[top_i]:,.0f})")
    print(f"    前 5 特征 gain 占比: {np.sort(imp)[::-1][:5].sum()/imp.sum()*100:.1f}%")

    # hot_score 在候选间的方差
    hot_idx = feat_names.index("hot_score")
    hot_vals = X_val[:, hot_idx]
    print(f"\n    hot_score 取值分布: mean={hot_vals.mean():.4f} std={hot_vals.std():.4f}")
    print(f"    非零比例: {(hot_vals>0).mean()*100:.1f}%")
    hot_rank = pd.Series(hot_vals).rank(pct=True)
    print(f"    说明: hot_score 在同一次请求的候选间差异 {hot_vals.std()/max(hot_vals.mean(),1e-9):.2f} (变异系数)")

    # ---- 5. 对照：真实兴趣的商品是否在候选集中 ----
    print("\n" + "-" * 74)
    print("[5] 候选集 vs 推荐结果 的覆盖率差异（判断是召回还是排序的问题）")
    print("-" * 74)
    cands = rp["candidates"]
    rec_set = set()
    cand_set = set()
    for u in val_users:
        rec_set.update(pred.get(u, [])[:10])
        cand_set.update(g for g, _ in cands.get(u, []))
    print(f"    候选集覆盖商品: {len(cand_set):,} / {n_items:,} = {len(cand_set)/n_items:.4f}")
    print(f"    推荐结果覆盖商品: {len(rec_set):,} = {len(rec_set)/n_items:.4f}")
    print(f"    => 覆盖率损失主要发生在: {'排序层' if len(rec_set)/max(len(cand_set),1)<0.3 else '召回层'}")
    print(f"    排序层收缩比: {len(rec_set)/max(len(cand_set),1):.4f}")


if __name__ == "__main__":
    main()

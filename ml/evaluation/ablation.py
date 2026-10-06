# -*- coding: utf-8 -*-
"""
消融实验（Ablation Study）

系统性拆解各组件对最终效果的贡献，回答"哪些设计真正有用"。

实验组：
  A. 召回路径消融：去掉任一召回路径，看召回上限与最终效果的变化
  B. 排序特征消融：去掉各类特征（召回分数/用户侧/商品侧/交叉），看指标变化
  C. 多路融合 vs 单路：验证融合的必要性
  D. 位置偏差消融：已在 debias.py 完成

输出：结构化的消融结果表，可直接用于报告。
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import pickle
import time
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import lightgbm as lgb

from config import ARTIFACTS, RANDOM_SEED
from features.build_recsys_data import RecSysData
from evaluation.recsys_metrics import evaluate_recommendations, catalog_coverage

RECSYS_DIR = ARTIFACTS / "recsys"

# 特征分组（与 ranker.RankerFeatures.feature_names() 对应）
FEATURE_GROUPS = {
    "召回分数": ["hot_score", "itemcf_score", "bpr_score", "content_score"],
    "召回元信息": ["n_recall_sources", "best_recall_rank"],
    "用户侧": ["user_activity", "user_n_items", "user_avg_price_log"],
    "商品侧": ["item_price_log", "item_discount_log", "item_retain_ratio",
             "item_popularity", "item_days_log", "item_condition",
             "item_use_months", "item_category"],
    "交叉特征": ["user_cat_pref", "price_ratio_to_user", "price_deviation_log"],
}


def train_and_eval(X_tr, y_tr, g_tr, X_val, y_val, g_val, meta_val,
                   gt_val, feat_names, seed=RANDOM_SEED):
    """训练 ranker 并返回指标。"""
    params = {
        "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10],
        "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 20,
        "feature_fraction": 0.9, "bagging_fraction": 0.9, "bagging_freq": 5,
        "lambda_l2": 1.0, "lambdarank_truncation_level": 30,
        "verbose": -1, "seed": seed, "num_threads": 6,
    }
    dtrain = lgb.Dataset(X_tr, label=y_tr, group=g_tr, feature_name=feat_names)
    dvalid = lgb.Dataset(X_val, label=y_val, group=g_val, reference=dtrain,
                         feature_name=feat_names)
    model = lgb.train(params, dtrain, num_boost_round=1500, valid_sets=[dvalid],
                      callbacks=[lgb.early_stopping(100, verbose=False),
                                 lgb.log_evaluation(0)])
    scores = model.predict(X_val)
    by_user = defaultdict(list)
    for (u, g), s in zip(meta_val, scores):
        by_user[u].append((g, float(s)))
    pred = {}
    for u, lst in by_user.items():
        lst.sort(key=lambda t: -t[1])
        pred[u] = [g for g, _ in lst[:100]]
    m = evaluate_recommendations(pred, gt_val, (10,))
    m["覆盖率"] = catalog_coverage([pred[u] for u in pred], 2314, 10)
    return m, model, pred


def main() -> None:
    print("=" * 76)
    print("消融实验（Ablation Study）")
    print("=" * 76)

    data = RecSysData()
    ranker_files = sorted(RECSYS_DIR.glob("ranker_preds_*.pkl"))
    with open(ranker_files[-1], "rb") as f:
        rp = pickle.load(f)
    val_users = rp["val_users"]
    gt_val = rp["gt_val"]
    meta_all = rp["meta_all"]
    val_idx = rp["val_idx"]
    X_all = rp["X_all"]
    all_cands = rp["candidates"]

    # 特征名：直接从 ranker 模块导入权威定义
    import importlib.util
    from config import ROOT
    ranker_path = ROOT / "models" / "recsys" / "ranker.py"
    spec = importlib.util.spec_from_file_location("ranker_mod", str(ranker_path))
    rm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rm)
    all_feat_names = rm.RankerFeatures.feature_names()
    feat_names = all_feat_names[: X_all.shape[1]]

    val_user_set = set(val_users)
    tr_idx = np.array([i for i, m in enumerate(meta_all) if m[0] not in val_user_set])
    tr_meta = [meta_all[i] for i in tr_idx]
    X_tr_all = X_all[tr_idx]
    y_tr = np.array([1 if g in data.ground_truth.get(u, set()) else 0
                     for u, g in tr_meta], dtype=np.int32)
    meta_val = [meta_all[i] for i in val_idx]
    X_val_all = X_all[val_idx]
    y_val = np.array([1 if g in gt_val.get(u, set()) else 0 for u, g in meta_val], dtype=np.int32)

    def groups(meta):
        g, cur, cnt = [], meta[0][0], 0
        for u, _ in meta:
            if u == cur:
                cnt += 1
            else:
                g.append(cnt); cur, cnt = u, 1
        g.append(cnt)
        return g

    g_tr, g_val = groups(tr_meta), groups(meta_val)

    rows = []

    # ---------------- 0. 完整模型 ----------------
    print("\n[0] 完整模型（全部特征）...")
    m, _, _ = train_and_eval(X_tr_all, y_tr, g_tr, X_val_all, y_val, g_val,
                             meta_val, gt_val, feat_names)
    rows.append({"实验组": "完整模型", "说明": f"全部 {len(feat_names)} 个特征",
                 **{k: m[k] for k in ("NDCG@10", "Recall@10", "HitRate@10", "覆盖率")}})
    print(f"    NDCG@10={m['NDCG@10']}")

    full_ndcg = m["NDCG@10"]

    # ---------------- A. 特征组消融 ----------------
    print("\n[A] 特征组消融（逐组移除）")
    for grp_name, grp_feats in FEATURE_GROUPS.items():
        keep = [i for i, n in enumerate(feat_names) if n not in grp_feats]
        if not keep:
            continue
        X_tr_sub = X_tr_all[:, keep]
        X_val_sub = X_val_all[:, keep]
        names_sub = [feat_names[i] for i in keep]
        m, _, _ = train_and_eval(X_tr_sub, y_tr, g_tr, X_val_sub, y_val, g_val,
                                 meta_val, gt_val, names_sub)
        drop = (m["NDCG@10"] - full_ndcg) / full_ndcg * 100
        rows.append({
            "实验组": f"移除[{grp_name}]",
            "说明": f"去掉 {len(grp_feats)} 个特征",
            "NDCG@10": m["NDCG@10"], "Recall@10": m["Recall@10"],
            "HitRate@10": m["HitRate@10"], "覆盖率": m["覆盖率"],
            "相对完整模型": f"{drop:+.2f}%",
        })
        print(f"    移除[{grp_name}] -> NDCG@10={m['NDCG@10']} ({drop:+.2f}%)")

    # ---------------- B. 召回路径消融 ----------------
    print("\n[B] 召回路径消融（去掉单路召回后重建候选）")
    with open(RECSYS_DIR / "recall_results.pkl", "rb") as f:
        rc = pickle.load(f)

    from importlib import import_module
    for drop_src in ["hot", "itemcf", "bpr", "content"]:
        sub = {k: v for k, v in {"hot": rc["hot"], "itemcf": rc["itemcf"],
                                 "bpr": rc["bpr"], "content": rc["content"]}.items()
               if k != drop_src}
        cands = rm.merge_candidates(data, sub, 200, 200)

        # 重建特征（需要 RankerFeatures，重新实例化）
        fe = rm.RankerFeatures(data)
        Xa, ya, ga, ma = rm.build_ranking_dataset(data, cands, fe, data.ground_truth)

        tr_i = np.array([i for i, mm in enumerate(ma) if mm[0] not in val_user_set])
        va_i = np.array([i for i, mm in enumerate(ma) if mm[0] in val_user_set])
        if len(va_i) == 0:
            continue
        Xt, yt = Xa[tr_i], ya[tr_i]
        Xv, yv = Xa[va_i], ya[va_i]
        mt, mv = [ma[i] for i in tr_i], [ma[i] for i in va_i]
        gt_, gv_ = groups(mt), groups(mv)
        m, _, _ = train_and_eval(Xt, yt, gt_, Xv, yv, gv_, mv, gt_val,
                                 rm.RankerFeatures.feature_names())

        # 该子集下的召回上限
        rec_hits, rec_tot = 0, 0
        for u, gt_set in gt_val.items():
            rec_tot += len(gt_set)
            rec_hits += len({g for g, _ in cands.get(u, [])} & gt_set)
        upper = rec_hits / rec_tot if rec_tot else 0

        drop = (m["NDCG@10"] - full_ndcg) / full_ndcg * 100
        rows.append({
            "实验组": f"去掉[{drop_src}]召回",
            "说明": f"召回上限 {upper:.3f}",
            "NDCG@10": m["NDCG@10"], "Recall@10": m["Recall@10"],
            "HitRate@10": m["HitRate@10"], "覆盖率": m["覆盖率"],
            "相对完整模型": f"{drop:+.2f}%",
        })
        print(f"    去掉[{drop_src}]召回 -> NDCG@10={m['NDCG@10']} ({drop:+.2f}%), "
              f"召回上限={upper:.3f}")

    # ---------------- C. 单路 vs 多路 ----------------
    print("\n[C] 单路召回直接排序（无融合）")
    for src in ["hot", "bpr", "content"]:
        # 单路召回：只保留该路分数，其余路记为 0
        # （build_ranking_dataset 期望 (item, score_dict) 结构）
        cands = {}
        for u in data.user_ids:
            lst = []
            for rank, (g, sc) in enumerate(rc[src].get(u, [])[:200]):
                lst.append((g, {src: float(sc), "n_sources": 1, "best_rank": rank}))
            cands[u] = lst
        fe = rm.RankerFeatures(data)
        Xa, ya, ga, ma = rm.build_ranking_dataset(data, cands, fe, data.ground_truth)
        tr_i = np.array([i for i, mm in enumerate(ma) if mm[0] not in val_user_set])
        va_i = np.array([i for i, mm in enumerate(ma) if mm[0] in val_user_set])
        if len(va_i) == 0:
            continue
        Xt, yt = Xa[tr_i], ya[tr_i]
        Xv, yv = Xa[va_i], ya[va_i]
        mt, mv = [ma[i] for i in tr_i], [ma[i] for i in va_i]
        m, _, _ = train_and_eval(Xt, yt, groups(mt), Xv, yv, groups(mv), mv, gt_val,
                                 rm.RankerFeatures.feature_names())
        drop = (m["NDCG@10"] - full_ndcg) / full_ndcg * 100
        rows.append({"实验组": f"仅[{src}]单路", "说明": "无多路融合",
                     "NDCG@10": m["NDCG@10"], "Recall@10": m["Recall@10"],
                     "HitRate@10": m["HitRate@10"], "覆盖率": m["覆盖率"],
                     "相对完整模型": f"{drop:+.2f}%"})
        print(f"    仅[{src}] -> NDCG@10={m['NDCG@10']} ({drop:+.2f}%)")

    # ---------------- 汇总 ----------------
    print("\n" + "=" * 76)
    print("消融实验汇总")
    print("=" * 76)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    df.to_csv(RECSYS_DIR / "ablation_results.csv", index=False, encoding="utf-8-sig")
    with open(RECSYS_DIR / "ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"\n消融结果已保存至 {RECSYS_DIR}")


if __name__ == "__main__":
    main()

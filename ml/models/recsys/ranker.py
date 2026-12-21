# -*- coding: utf-8 -*-
"""
排序层（阶段二）：多路召回融合 + LightGBM Ranker（LambdaMART）

流程：
  1. 用多路召回产生候选集（每用户约 500 个）
  2. 为每个 (user, item) 候选构造排序特征：
       - 各路召回分数（hot/itemcf/bpr/content）
       - 用户特征（活跃度、品类偏好匹配度、价格敏感度）
       - 商品特征（价格、品类、流行度、新鲜度）
       - 交叉特征（用户偏好品类 vs 商品品类、价格匹配度）
  3. 用 LightGBM lambdarank 训练，目标 NDCG@10
  4. 评估 NDCG/Recall/MAP/HitRate，并与单路召回、热门基线对比

这是推荐系统的核心提升点：召回负责"别漏"，排序负责"排准"。
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import pickle
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import lightgbm as lgb

from config import ARTIFACTS, RANDOM_SEED
from features.build_recsys_data import RecSysData
from evaluation.recsys_metrics import (
    evaluate_recommendations, catalog_coverage, diversity, novelty,
)

RECSYS_DIR = ARTIFACTS / "recsys"
RECALL_TOP_N = 200      # 每路召回保留数
CANDIDATE_PER_USER = 200  # 每用户最终候选数（送入排序层）


# ------------------------------------------------------------------ 特征工程
class RankerFeatures:
    """排序特征构造器。"""

    def __init__(self, data: RecSysData):
        self.data = data
        items = data.items.set_index("item_id")

        # 商品静态特征
        self.item_price = items["price_clean"].to_dict()
        self.item_orig = items["original_price"].to_dict()
        self.item_cat = items["category_id"].to_dict()
        self.item_cond = items.get("condition_rank", pd.Series(dtype=float)).to_dict()
        self.item_use_months = items.get("use_months", pd.Series(dtype=float)).to_dict()
        self.item_days = items.get("days_ago", pd.Series(dtype=float)).to_dict()
        self.item_views = items.get("view_count", pd.Series(dtype=float)).to_dict()

        # 训练集统计
        self.item_pop = data.item_popularity
        max_pop = max(self.item_pop.values()) if self.item_pop else 1
        self.item_pop_norm = {k: v / max_pop for k, v in self.item_pop.items()}

        # 用户特征
        tr = data.train
        self.user_activity = tr.groupby("user_id")["weight"].sum().to_dict()
        max_act = max(self.user_activity.values()) if self.user_activity else 1
        self.user_activity_norm = {k: v / max_act for k, v in self.user_activity.items()}
        self.user_n_items = tr.groupby("user_id").size().to_dict()

        # 用户品类偏好分布
        tr_cat = tr.copy()
        tr_cat["cat"] = tr_cat["goods_id"].map(self.item_cat)
        cat_pref = tr_cat.groupby(["user_id", "cat"])["weight"].sum().reset_index()
        total = cat_pref.groupby("user_id")["weight"].transform("sum")
        cat_pref["pref"] = cat_pref["weight"] / total
        self.user_cat_pref = {
            (r.user_id, r.cat): r.pref for r in cat_pref.itertuples()
        }
        # 用户平均消费价格
        tr_price = tr.copy()
        tr_price["p"] = tr_price["goods_id"].map(self.item_price)
        self.user_avg_price = tr_price.groupby("user_id")["p"].mean().to_dict()

        # 全局均价（兜底）
        self.global_avg_price = float(np.mean(list(self.item_price.values())))

        # 纯字典上下文：在线服务用同一份构造特征，消除训练-服务偏斜（V3-3）
        self._ctx = {k: getattr(self, k) for k in CTX_KEYS}

    def to_ctx(self) -> dict:
        """导出可 pickle 的上下文（只含普通 dict / float），供 service 在线复用."""
        return dict(self._ctx)

    def build(self, user_id: int, item_id: int, scores: dict) -> list[float]:
        """构造单个候选的特征向量（与在线服务共用同一实现）."""
        return features_from_ctx(self._ctx, user_id, item_id, scores)

    @staticmethod
    def feature_names() -> list[str]:
        return FEATURE_NAMES


# 特征构造依赖的全部状态（RankerFeatures 的实例属性）
CTX_KEYS = ["item_price", "item_orig", "item_cat", "item_cond", "item_use_months",
            "item_days", "item_views", "item_pop_norm", "user_activity_norm",
            "user_n_items", "user_cat_pref", "user_avg_price", "global_avg_price"]

FEATURE_NAMES = [
    "hot_score", "itemcf_score", "bpr_score", "content_score",
    "n_recall_sources", "best_recall_rank",
    "user_activity", "user_n_items", "user_avg_price_log",
    "item_price_log", "item_discount_log", "item_retain_ratio",
    "item_popularity", "item_days_log", "item_condition", "item_use_months",
    "item_category",
    "user_cat_pref", "price_ratio_to_user", "price_deviation_log",
]


def features_from_ctx(ctx: dict, user_id: int, item_id: int, scores: dict) -> list[float]:
    """由上下文字典构造 20 维排序特征.

    训练（RankerFeatures.build）与在线推理（service.main）都调用本函数，
    保证两边特征逐列一致，不会出现"离线 0.078、在线另一套"的偏斜.
    """
    cat = ctx["item_cat"].get(item_id, -1)
    pref = ctx["user_cat_pref"].get((user_id, cat), 0.0)
    price = ctx["item_price"].get(item_id, 0.0)
    uavg = ctx["user_avg_price"].get(user_id, ctx["global_avg_price"])
    days = ctx["item_days"].get(item_id, 180)
    orig = ctx["item_orig"].get(item_id, price)

    return [
        scores.get("hot", 0.0),
        scores.get("itemcf", 0.0),
        scores.get("bpr", 0.0),
        scores.get("content", 0.0),
        scores.get("n_sources", 0),
        scores.get("best_rank", 999),
        # 用户侧
        ctx["user_activity_norm"].get(user_id, 0.0),
        ctx["user_n_items"].get(user_id, 0),
        np.log1p(uavg),
        # 商品侧
        np.log1p(price),
        np.log1p(max(orig - price, 0)),      # 折扣金额
        price / (orig + 1e-6),               # 保值率
        ctx["item_pop_norm"].get(item_id, 0.0),
        np.log1p(days),                      # 上架时长
        ctx["item_cond"].get(item_id, 3),
        ctx["item_use_months"].get(item_id, 0),
        cat,
        # 交叉
        pref,
        price / (uavg + 1e-6),               # 价格相对水平
        abs(np.log1p(price) - np.log1p(uavg)),
    ]


# ------------------------------------------------------------------ 候选构造
def merge_user(recall_dicts: dict, u: int, per_user: int, topk: int) -> list[tuple[int, dict]]:
    """单个用户的多路召回融合（去重 + 按来源数/分数和排序 + 截断）.

    离线 merge_candidates 与在线推荐接口共用，保证两边候选集完全一致.
    """
    pool: dict[int, dict] = {}
    for src_name, rec in recall_dicts.items():
        for rank, (g, s) in enumerate(rec.get(u, [])[:topk]):
            d = pool.setdefault(g, {"n_sources": 0, "best_rank": 999})
            d[src_name] = max(d.get(src_name, 0.0), float(s))
            d["n_sources"] += 1
            d["best_rank"] = min(d["best_rank"], rank)

    def key(g):
        d = pool[g]
        ssum = sum(d.get(s, 0.0) for s in ("hot", "itemcf", "bpr", "content"))
        return (-d["n_sources"], -ssum)
    items = sorted(pool.keys(), key=key)[:per_user]
    return [(g, pool[g]) for g in items]


def merge_candidates(data: RecSysData, recall_dicts: dict, per_user: int, topk: int) -> dict:
    """多路召回融合：合并去重 + 轮询截断，保证各路都有代表。"""
    return {u: merge_user(recall_dicts, u, per_user, topk) for u in data.user_ids}


def build_ranking_dataset(data: RecSysData, candidates: dict, fe: RankerFeatures,
                          ground_truth: dict) -> tuple:
    """构造 LightGBM 排序数据集（group 结构）。"""
    X, y, groups, meta = [], [], [], []
    for u in data.user_ids:
        cands = candidates.get(u, [])
        if not cands:
            continue
        gt = ground_truth.get(u, set())
        n = 0
        for g, sc in cands:
            X.append(fe.build(u, g, sc))
            y.append(1 if g in gt else 0)
            meta.append((u, g))
            n += 1
        groups.append(n)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32), groups, meta


# ------------------------------------------------------------------ 训练
def train_ranker(X_train, y_train, groups_train, X_test, y_test, groups_test,
                 feat_names: list[str]) -> tuple:
    """训练 LightGBM LambdaMART 排序模型。"""
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [5, 10, 20],
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 5,
        "lambda_l2": 1.0,
        "lambdarank_truncation_level": 30,
        "verbose": -1,
        "seed": RANDOM_SEED,
        "num_threads": 6,
    }
    dtrain = lgb.Dataset(X_train, label=y_train, group=groups_train, feature_name=feat_names)
    dvalid = lgb.Dataset(X_test, label=y_test, group=groups_test, reference=dtrain,
                         feature_name=feat_names)

    model = lgb.train(
        params, dtrain, num_boost_round=1500, valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
    )
    return model


def rank_predict(model, X, meta, data: RecSysData, top_k: int = 100) -> dict:
    """按用户分组排序，输出 TopK 推荐。"""
    preds = model.predict(X)
    by_user = defaultdict(list)
    for (u, g), s in zip(meta, preds):
        by_user[u].append((g, float(s)))
    out = {}
    for u, lst in by_user.items():
        lst.sort(key=lambda t: -t[1])
        out[u] = [g for g, _ in lst[:top_k]]
    return out


def main() -> None:
    print("=" * 74)
    print("排序层：LightGBM Ranker（LambdaMART）")
    print("=" * 74)

    data = RecSysData()
    print(f"\n{data.summary()}")

    # ---- 载入召回结果 ----
    with open(RECSYS_DIR / "recall_results.pkl", "rb") as f:
        rc = pickle.load(f)
    recall_dicts = {
        "hot": rc["hot"], "itemcf": rc["itemcf"],
        "bpr": rc["bpr"], "content": rc["content"],
    }

    fe = RankerFeatures(data)
    feat_names = fe.feature_names()

    # ---- 划分排序训练/验证用户（按用户切分，避免同一用户跨集）----
    users = np.array(data.user_ids)
    rng = np.random.default_rng(RANDOM_SEED)
    perm = rng.permutation(len(users))
    n_val = int(len(users) * 0.25)
    val_users = set(users[perm[:n_val]])
    tr_users = set(users[perm[n_val:]])

    gt_train = {u: data.ground_truth[u] for u in data.ground_truth if u in tr_users}
    gt_val = {u: data.ground_truth[u] for u in data.ground_truth if u in val_users}

    print(f"\n排序训练用户 {len(tr_users):,} / 验证用户 {len(val_users):,}")

    # ---- 构造候选与数据集 ----
    t0 = time.time()
    all_cands = merge_candidates(data, recall_dicts, CANDIDATE_PER_USER, RECALL_TOP_N)
    print(f"候选构造 {time.time()-t0:.1f}s，平均候选数 "
          f"{np.mean([len(v) for v in all_cands.values()]):.0f}")

    t0 = time.time()
    X_all, y_all, groups_all, meta_all = build_ranking_dataset(data, all_cands, fe, data.ground_truth)
    print(f"特征构造 {time.time()-t0:.1f}s，样本数 {len(X_all):,}，特征数 {X_all.shape[1]}")

    # 按用户拆分
    tr_mask_users = np.array([m[0] in tr_users for m in meta_all])
    # 需要按 group 完整切分
    tr_idx, val_idx = [], []
    pos = 0
    for u in data.user_ids:
        cands = all_cands.get(u, [])
        if not cands:
            continue
        n = len(cands)
        (tr_idx if u in tr_users else val_idx).extend(range(pos, pos + n))
        pos += n
    tr_idx, val_idx = np.array(tr_idx), np.array(val_idx)

    def regroup(idx):
        """重新按用户计算 group 大小。"""
        sub_meta = [meta_all[i] for i in idx]
        g = []
        cur, cnt = sub_meta[0][0], 0
        for u, _ in sub_meta:
            if u == cur:
                cnt += 1
            else:
                g.append(cnt); cur, cnt = u, 1
        g.append(cnt)
        return g

    X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]
    g_tr, g_val = regroup(tr_idx), regroup(val_idx)
    print(f"训练集 {X_tr.shape}（{len(g_tr)} 用户）/ 验证集 {X_val.shape}（{len(g_val)} 用户）")

    # ---- 训练 ----
    t0 = time.time()
    model = train_ranker(X_tr, y_tr, g_tr, X_val, y_val, g_val, feat_names)
    t_train = time.time() - t0
    print(f"\n训练完成 {t_train:.1f}s, best_iter={model.best_iteration}")

    # ---- 评估 ----
    print("\n" + "=" * 74)
    print("模型对比（在验证用户上评估）")
    print("=" * 74)

    results = {}

    # 基线：热门
    hot_pred = {u: [g for g, _ in rc["hot"].get(u, [])[:100]] for u in val_users}
    results["0_热门基线"] = evaluate_recommendations(hot_pred, gt_val, (5, 10, 20))

    # 基线：单路 BPR
    bpr_pred = {u: [g for g, _ in rc["bpr"].get(u, [])[:100]] for u in val_users}
    results["1_BPR单路"] = evaluate_recommendations(bpr_pred, gt_val, (5, 10, 20))

    # 主力：LTR 排序
    ltr_pred = rank_predict(model, X_val, [meta_all[i] for i in val_idx], data, top_k=100)
    results["2_LightGBM排序"] = evaluate_recommendations(ltr_pred, gt_val, (5, 10, 20))

    for name, m in results.items():
        print(f"\n[{name}]")
        print(f"    " + "  ".join(f"{k}={v}" for k, v in m.items() if k.startswith(("NDCG@10", "Recall@10", "MAP@10", "HitRate@10"))))

    # ---- 业务指标 ----
    print("\n" + "=" * 74)
    print("业务指标对比（Top10）")
    print("=" * 74)
    n_items = data.n_items
    for name, pred in [("BPR单路", bpr_pred), ("LTR排序", ltr_pred)]:
        recs = [pred[u] for u in pred]
        cov = catalog_coverage(recs, n_items, 10)
        div = diversity(recs, data.item_category, 10)
        nov = novelty(recs, data.item_popularity, data.n_users, 10)
        print(f"  {name:10s} 覆盖率={cov:.4f}  多样性={div:.4f}  新颖度={nov:.3f}")

    # ---- 特征重要性 ----
    print("\n" + "=" * 74)
    print("排序特征重要性 Top 15")
    print("=" * 74)
    imp = pd.DataFrame({
        "feature": feat_names,
        "gain": model.feature_importance("gain"),
    }).sort_values("gain", ascending=False)
    print(imp.head(15).to_string(index=False))

    # ---- 保存 ----
    import joblib
    from datetime import datetime
    version = datetime.now().strftime("%Y%m%d_%H%M%S")
    # 注意：不保存 RankerFeatures 实例——该类定义在本文件的 __main__ 作用域，
    # 其他脚本反序列化时会因找不到类而报 AttributeError。
    # 只保存模型与特征名，使用方通过 `from models.recsys.ranker import RankerFeatures`
    # 自行重建特征构造器（其构造只依赖 RecSysData，无状态）。
    joblib.dump({"model": model, "feature_names": feat_names},
                RECSYS_DIR / f"ranker_{version}.pkl")
    with open(RECSYS_DIR / f"ranker_report_{version}.json", "w", encoding="utf-8") as f:
        json.dump({"version": version, "results": results,
                   "train_time": round(t_train, 2),
                   "train_users": len(tr_users), "val_users": len(val_users),
                   "feature_importance": imp.head(30).to_dict("records")},
                  f, ensure_ascii=False, indent=2)

    # 保存推荐结果供去偏实验与上线使用
    with open(RECSYS_DIR / f"ranker_preds_{version}.pkl", "wb") as f:
        pickle.dump({"pred": ltr_pred, "val_users": val_users, "gt_val": gt_val,
                     "candidates": all_cands, "meta_all": meta_all,
                     "val_idx": val_idx, "X_all": X_all, "feature_names": feat_names}, f)

    # ---- 在线服务上下文（V3-3）：纯字典，供 /recommend/home 在线复现同一套特征 ----
    pop_vals = sorted(fe.item_pop.values())
    med = pop_vals[len(pop_vals) // 2]
    ctx = fe.to_ctx()
    ctx.update({
        "feature_names": feat_names,
        "n_items": data.n_items,
        "pop_median": med,
        "tail_items": sorted(g for g in data.item_ids if fe.item_pop.get(g, 0) <= med),
        "ranker_version": version,
    })
    with open(RECSYS_DIR / "ranker_ctx.pkl", "wb") as f:
        pickle.dump(ctx, f)

    base = results["1_BPR单路"]["NDCG@10"]
    ours = results["2_LightGBM排序"]["NDCG@10"]
    print(f"\nNDCG@10 相对 BPR 单路提升: {(ours-base)/base*100:.1f}%")
    print(f"模型已保存至 {RECSYS_DIR} (版本 {version})")


if __name__ == "__main__":
    main()

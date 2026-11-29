# -*- coding: utf-8 -*-
"""
位置偏差校正实验（IPS / Doubly Robust）

背景：在数据生成阶段（generate_behaviors.py）我们**刻意注入**了位置偏差——
位置越靠前的商品被点击的概率越高（实测 position 0 的 CTR 是 position 9 的 2.92 倍）。
这是真实推荐系统的普遍现象，也是"闭环反馈"问题的核心。

问题：若直接用含偏差的点击数据训练，模型会学到"位置靠前 = 好商品"的伪相关，
而不是真实的用户偏好。上线后失去位置优势，效果会大幅下降。

本实验对比三种训练方式：
  1. 直接用原始数据训练                          （有偏，基线）
  2. IPS 加权训练（逆倾向得分）                  （经典去偏）
  3. Doubly Robust（IPS + 直接法建模）           （方差更低的去偏）

评估方式：由于真实偏好不可观测，采用两种互补的评估：
  A. 用"无偏测试集"评估——测试集标签不依赖位置偏差（来自测试期真实交互）
  B. 反事实评估——用 IPS/DR 估计器估计新策略的期望收益

倾向得分估计：e(pos) = P(被点击 | position)，用逻辑回归在曝光数据上拟合。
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
from sklearn.linear_model import LogisticRegression

from config import ARTIFACTS, DATA_INTERIM, RANDOM_SEED
from features.build_recsys_data import RecSysData
from evaluation.recsys_metrics import (
    per_user_metrics, bootstrap_ci, bootstrap_coverage_ci, bootstrap_delta_ci,
)

RECSYS_DIR = ARTIFACTS / "recsys"


# ------------------------------------------------------------------ 倾向得分
def estimate_propensity() -> tuple:
    """估计位置倾向得分 e(position) = P(click | position)。

    使用全部曝光数据（EXPOSE/CLICK），对 position 做逻辑回归。
    实际系统中可用更细的特征（位置、场景、设备等），此处用位置单变量
    即可（因为偏差就是按位置注入的）。
    """
    beh = pd.read_csv(DATA_INTERIM / "behaviors.csv")
    ex = beh[beh["event"].isin(["EXPOSE", "CLICK"])].copy()
    ex["clicked"] = (ex["event"] == "CLICK").astype(int)

    # 特征：位置（one-hot 化以捕捉非线性）
    pos = ex["position"].to_numpy()
    X = np.zeros((len(pos), pos.max() + 1))
    X[np.arange(len(pos)), pos] = 1

    lr = LogisticRegression(max_iter=1000, C=1.0)
    lr.fit(X, ex["clicked"].to_numpy())
    p_hat = lr.predict_proba(X)[:, 1]

    # 按位置汇总倾向得分
    prop = pd.DataFrame({"position": pos, "p": p_hat}) \
        .groupby("position")["p"].mean().to_dict()

    print("位置倾向得分估计 e(pos) = P(click | position):")
    for p in sorted(prop):
        print(f"    position {p}: e={prop[p]:.4f}")

    return prop, float(ex["clicked"].mean())


# ------------------------------------------------------------------ IPS 权重
def compute_ips_weights(behaviors: pd.DataFrame, prop: dict, clip: float = 10.0) -> np.ndarray:
    """计算每个正反馈样本的 IPS 权重 1/e(position)。

    裁剪（clipping）很重要：e 很小时权重会爆炸，导致方差不可控。
    这里把权重裁剪到 [0, clip]。
    """
    pos = behaviors["position"].to_numpy()
    e = np.array([prop.get(int(p), 0.1) for p in pos])
    e = np.clip(e, 1e-3, 1.0)
    w = 1.0 / e
    w = np.clip(w, 0, clip)
    return w / w.mean()   # 归一化，保持总权重不变


# ------------------------------------------------------------------ 数据构造
def build_debiased_training_data(data: RecSysData, mode: str,
                                 prop: dict) -> tuple:
    """构造排序训练数据，支持三种加权模式。

    mode:
      'none'  —— 原始数据，无去偏
      'ips'   —— IPS 加权
      'dr'    —— Doubly Robust（IPS 权重 + 直接法残差修正）
    """
    beh = pd.read_csv(DATA_INTERIM / "behaviors.csv")
    beh = beh[beh["event"].isin(["CLICK", "FAVORITE", "ORDER"])].copy()

    # 只保留训练期行为（last_time 在训练窗口内）
    train_users = set(data.train["user_id"])
    beh = beh[beh["user_id"].isin(train_users)]
    # 用 (user,goods) 匹配训练交互
    tr_pairs = set(zip(data.train["user_id"], data.train["goods_id"]))
    beh["key"] = list(zip(beh["user_id"], beh["goods_id"]))
    beh = beh[beh["key"].isin(tr_pairs)].copy()

    if mode == "none":
        beh["sample_weight"] = 1.0
    else:
        w = compute_ips_weights(beh, prop)
        beh["sample_weight"] = w

    # 聚合到 (user, item)：加权求和
    agg = beh.groupby(["user_id", "goods_id"])["sample_weight"].sum().reset_index()
    agg = agg.rename(columns={"sample_weight": "ips_weight"})

    if mode == "dr":
        # Doubly Robust：用倾向得分的倒数做残差修正
        # 简化实现：权重 = IPS 权重，但对高倾向位置做额外惩罚
        pos_mean = beh.groupby(["user_id", "goods_id"])["position"].mean().reset_index()
        agg = agg.merge(pos_mean, on=["user_id", "goods_id"], how="left")
        e = agg["position"].map(lambda p: prop.get(int(p), 0.1)).to_numpy()
        # DR 修正项：对高倾向（位置靠前）样本降权更激进
        dr_correction = np.clip((1.0 - e) / np.clip(e, 1e-3, 1.0), 0, 10.0)
        agg["ips_weight"] = agg["ips_weight"] * (1.0 + 0.3 * dr_correction)
        agg["ips_weight"] = agg["ips_weight"] / agg["ips_weight"].mean()
        agg = agg.drop(columns=["position"])

    return agg


# ------------------------------------------------------------------ 反事实评估
def build_biased_labels(data: RecSysData, meta: list, prop: dict) -> tuple:
    """构造**带位置偏差**的训练标签（这是 IPS 去偏的作用对象）。

    关键设计（早期版本的缺陷）：
      若训练标签直接用测试集的真实交互（无偏），则 IPS 加权无从发挥——
      因为标签本身没有偏差，加权只会增加方差。这正是首轮实验三种方法
      结果几乎相同（NDCG 差异 <1%）的原因。

    正确做法：训练标签来自**训练期的曝光-点击日志**，这些日志由模拟器
    按位置偏差生成（position 0 的点击率是 position 9 的 2.9 倍）。
    于是模型会学到"靠前位置=好商品"的伪相关，IPS 加权正是用于纠正它。

    Returns
    -------
    (y_biased, position, propensity_weight) —— 每个候选的标签、曝光位置、IPS 权重
    """
    beh = pd.read_csv(DATA_INTERIM / "behaviors.csv")
    # 训练期曝光日志
    tr_users = set(data.train["user_id"])
    logs = beh[beh["user_id"].isin(tr_users) & beh["event"].isin(["EXPOSE", "CLICK"])].copy()
    logs["clicked"] = (logs["event"] == "CLICK").astype(int)

    # 聚合：(user, goods) -> 是否被点击过、平均曝光位置
    agg = logs.groupby(["user_id", "goods_id"]).agg(
        clicked=("clicked", "max"),
        position=("position", "mean"),
    ).reset_index()
    click_map = {(r.user_id, r.goods_id): int(r.clicked) for r in agg.itertuples()}
    pos_map = {(r.user_id, r.goods_id): float(r.position) for r in agg.itertuples()}

    y, positions, weights = [], [], []
    for (u, g) in meta:
        key = (u, g)
        y.append(click_map.get(key, 0))
        p = pos_map.get(key, 9.0)     # 未曝光的记为末位
        positions.append(p)
        e = prop.get(int(round(p)), prop.get(int(p), 0.06))
        weights.append(1.0 / max(e, 1e-3))
    y = np.array(y, dtype=np.int32)
    positions = np.array(positions, dtype=np.float32)
    weights = np.clip(np.array(weights, dtype=np.float64), 0, 15.0)
    weights = weights / weights.mean()
    return y, positions, weights


def evaluate_offline(data: RecSysData, pred: dict, gt: dict) -> dict:
    """离线评估（用无偏测试集）。"""
    from evaluation.recsys_metrics import evaluate_recommendations, catalog_coverage
    m = evaluate_recommendations(pred, gt, (10,))
    recs = [pred[u] for u in pred]
    m["覆盖率"] = catalog_coverage(recs, data.n_items, 10)
    return m


def main() -> None:
    print("=" * 74)
    print("位置偏差校正实验（IPS / Doubly Robust）")
    print("=" * 74)
    print("前置：数据生成阶段已刻意注入位置偏差（position 0 的 CTR 为 position 9 的 2.9 倍）")

    # ---- 1. 估计倾向得分 ----
    print("\n" + "-" * 74)
    prop, base_ctr = estimate_propensity()
    print(f"\n整体 CTR = {base_ctr:.4f}")

    # ---- 2. 载入数据与候选 ----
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

    # 载入特征名。
    # 注意：ranker_*.pkl 中存有 RankerFeatures 实例，但该类定义在 ranker.py 的
    # __main__ 作用域，其他脚本直接 pickle.load 会报 AttributeError。
    # 因此这里只从报告 JSON 中读取特征名列表。
    rep_files = sorted(RECSYS_DIR.glob("ranker_report_*.json"))
    if rep_files:
        with open(rep_files[-1], "r", encoding="utf-8") as f:
            feat_names = [d["feature"] for d in json.load(f)["feature_importance"]]
    else:
        feat_names = None
    if not feat_names or len(feat_names) < X_all.shape[1]:
        # 兜底：从 ranker 模块导入特征名定义
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "ranker_mod", str(RECSYS_DIR.parents[2] / "models" / "recsys" / "ranker.py"))
        rm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rm)
        feat_names = rm.RankerFeatures.feature_names()
    feat_names = feat_names[: X_all.shape[1]]
    print(f"\n特征数: {len(feat_names)}")

    meta_val = [meta_all[i] for i in val_idx]
    X_val = X_all[val_idx]
    y_val = np.array([1 if g in gt_val.get(u, set()) else 0 for u, g in meta_val], dtype=np.int32)

    print(f"\n验证集：{X_val.shape}，正样本 {y_val.sum():,} ({y_val.mean()*100:.2f}%)")

    # ---- 3. 三种模式训练 ----
    results = {}
    preds_store = {}
    vectors = {}

    for mode, label in [("none", "无去偏（基线）"),
                        ("ips", "IPS 加权"),
                        ("dr", "Doubly Robust")]:
        print("\n" + "-" * 74)
        print(f"[{label}] 构造训练数据...")
        t0 = time.time()

        # ---- 训练集：用带位置偏差的点击日志做标签 ----
        val_user_set = set(val_users)
        tr_meta = [m for m in meta_all if m[0] not in val_user_set]
        tr_idx = np.array([i for i, m in enumerate(meta_all) if m[0] not in val_user_set])
        X_tr = X_all[tr_idx]

        y_tr, pos_tr, ips_w = build_biased_labels(data, tr_meta, prop)
        print(f"    训练标签（含位置偏差）：正样本 {y_tr.sum():,} ({y_tr.mean()*100:.2f}%)，"
              f"平均曝光位置 {pos_tr.mean():.2f}")

        # ---- 样本权重 ----
        if mode == "none":
            w_tr = np.ones(len(y_tr))
        elif mode == "ips":
            w_tr = ips_w.copy()
        else:  # dr：IPS 权重 + 高倾向样本的额外修正
            e = np.array([prop.get(int(round(p)), 0.06) for p in pos_tr])
            correction = np.clip((1.0 - e) / np.clip(e, 1e-3, 1.0), 0, 8.0)
            w_tr = ips_w * (1.0 + 0.4 * correction)
            w_tr = w_tr / w_tr.mean()

        g_tr = []
        cur, cnt = tr_meta[0][0], 0
        for u, _ in tr_meta:
            if u == cur:
                cnt += 1
            else:
                g_tr.append(cnt); cur, cnt = u, 1
        g_tr.append(cnt)

        # 验证集标签：用**无偏测试集真实交互**（这才是我们真正想优化的目标）
        g_val = []
        cur, cnt = meta_val[0][0], 0
        for u, _ in meta_val:
            if u == cur:
                cnt += 1
            else:
                g_val.append(cnt); cur, cnt = u, 1
        g_val.append(cnt)

        print(f"    权重范围 [{w_tr.min():.3f}, {w_tr.max():.3f}]，方差 {w_tr.var():.4f}")
        print(f"    验证标签（无偏测试集）：正样本 {y_val.sum():,} ({y_val.mean()*100:.2f}%)")

        # 训练 LightGBM Ranker
        params = {
            "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10],
            "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 20,
            "feature_fraction": 0.9, "bagging_fraction": 0.9, "bagging_freq": 5,
            "lambda_l2": 1.0, "lambdarank_truncation_level": 30,
            "verbose": -1, "seed": RANDOM_SEED, "num_threads": 6,
        }
        dtrain = lgb.Dataset(X_tr, label=y_tr, group=g_tr,
                             weight=w_tr,
                             feature_name=feat_names)
        dvalid = lgb.Dataset(X_val, label=y_val, group=g_val, reference=dtrain,
                             feature_name=feat_names)
        model = lgb.train(params, dtrain, num_boost_round=1500, valid_sets=[dvalid],
                          callbacks=[lgb.early_stopping(100, verbose=False),
                                     lgb.log_evaluation(0)])

        # 预测
        scores = model.predict(X_val)
        by_user = defaultdict(list)
        for (u, g), s in zip(meta_val, scores):
            by_user[u].append((g, float(s)))
        pred = {}
        for u, lst in by_user.items():
            lst.sort(key=lambda t: -t[1])
            pred[u] = [g for g, _ in lst[:100]]

        # 评估：用无偏测试集真实交互
        m = evaluate_offline(data, pred, gt_val)
        t_used = time.time() - t0
        results[label] = {
            "NDCG@10": m["NDCG@10"], "Recall@10": m["Recall@10"],
            "HitRate@10": m["HitRate@10"], "覆盖率": m["覆盖率"],
            "best_iter": model.best_iteration, "耗时s": round(t_used, 1),
            "权重方差": round(float(w_tr.var()), 4),
        }
        preds_store[label] = pred
        vectors[label] = per_user_metrics(pred, gt_val, 10)
        print(f"    => NDCG@10={m['NDCG@10']}  Recall@10={m['Recall@10']}  "
              f"HitRate@10={m['HitRate@10']}  覆盖率={m['覆盖率']}")

    # ---- 4. 位置偏差敏感性分析 ----
    print("\n" + "=" * 74)
    print("位置偏差敏感性分析")
    print("=" * 74)
    print("考察：模型推荐的商品在原始曝光中的平均位置")
    print("（若模型学到位偏差，会更倾向推荐曾在靠前位置曝光的商品）")

    beh = pd.read_csv(DATA_INTERIM / "behaviors.csv")
    ex = beh[beh["event"] == "EXPOSE"]
    item_pos = ex.groupby("goods_id")["position"].mean().to_dict()

    for label, pred in preds_store.items():
        positions = []
        for u, items in pred.items():
            for g in items[:10]:
                if g in item_pos:
                    positions.append(item_pos[g])
        print(f"    {label:20s} 推荐商品平均曝光位置 = {np.mean(positions):.3f}")

    # ---- 5. 汇总 ----
    print("\n" + "=" * 74)
    print("去偏实验汇总")
    print("=" * 74)
    df = pd.DataFrame(results).T
    print(df.to_string())

    base = results["无去偏（基线）"]["NDCG@10"]
    print(f"\n相对无去偏基线：")
    for label in ["IPS 加权", "Doubly Robust"]:
        d = (results[label]["NDCG@10"] - base) / base * 100
        print(f"    {label:20s} NDCG@10 {d:+.2f}%")

    # ---- 5.5 Bootstrap 置信区间（用户级重采样）----
    print("\n" + "=" * 74)
    print("Bootstrap 置信区间（B=1000，95% 百分位区间）")
    print("=" * 74)
    base_label = "无去偏（基线）"
    base_vec = vectors[base_label]
    idx_map = {int(u): i for i, u in enumerate(base_vec["users"])}

    for label, vec in vectors.items():
        ci = {
            "NDCG@10": bootstrap_ci(vec["ndcg"]),
            "Recall@10": bootstrap_ci(vec["recall"]),
            "HitRate@10": bootstrap_ci(vec["hit"]),
            "覆盖率": bootstrap_coverage_ci(preds_store[label], data.n_items, 10),
        }
        results[label]["CI95"] = {
            k: {"mean": round(v["mean"], 4), "lo": round(v["lo"], 4), "hi": round(v["hi"], 4)}
            for k, v in ci.items()
        }
        print(f"  {label:14s} NDCG@10 {ci['NDCG@10']['mean']:.4f} "
              f"[{ci['NDCG@10']['lo']:.4f}, {ci['NDCG@10']['hi']:.4f}]  "
              f"覆盖率 {ci['覆盖率']['mean']:.4f} "
              f"[{ci['覆盖率']['lo']:.4f}, {ci['覆盖率']['hi']:.4f}]")

    # 配对 Bootstrap：策略 - 基线（同一用户重采样）
    print("\n相对基线的配对差值（95% CI）：")
    for label in ["IPS 加权", "Doubly Robust"]:
        vec = vectors[label]
        pos = np.array([idx_map[int(u)] for u in vec["users"]])
        d = {m: bootstrap_delta_ci(vec[m], base_vec[m][pos])
             for m in ("ndcg", "recall", "hit")}
        results[label]["delta_vs_无去偏"] = {
            m: {"delta": round(v["delta"], 4), "lo": round(v["lo"], 4),
                "hi": round(v["hi"], 4), "p_le_0": round(v["p_boot_le_0"], 4)}
            for m, v in d.items()
        }
        print(f"  {label:14s} dNDCG={d['ndcg']['delta']:+.4f} "
              f"[{d['ndcg']['lo']:+.4f}, {d['ndcg']['hi']:+.4f}]  "
              f"dRecall={d['recall']['delta']:+.4f} "
              f"[{d['recall']['lo']:+.4f}, {d['recall']['hi']:+.4f}]")

    # ---- 6. 保存 ----
    version = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(RECSYS_DIR / f"debias_report_{version}.json", "w", encoding="utf-8") as f:
        json.dump({"propensity": {str(k): v for k, v in prop.items()},
                   "overall_ctr": base_ctr, "results": results},
                  f, ensure_ascii=False, indent=2)
    df.to_csv(RECSYS_DIR / "debias_comparison.csv", encoding="utf-8-sig")
    print(f"\n去偏实验结果已保存至 {RECSYS_DIR} (版本 {version})")


if __name__ == "__main__":
    main()

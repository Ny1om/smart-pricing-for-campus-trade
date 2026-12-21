# -*- coding: utf-8 -*-
"""V3-2 多目标排序：点击与成交不是同一个目标.

V2 的排序层把 CLICK / FAVORITE / ORDER 一律当作二值正样本（y ∈ {0,1}），
隐含假设"用户点过的都是好推荐". 但平台真正关心的是成交：一条把商品排到首位
却无人购买的推荐，业务价值为零. 本实验把排序标签从二值升级为分级相关度，回答：

  Q1 分级标签是否让排序器把下单商品排得更靠前？  —— 成交-NDCG@10 的变化
  Q2 为此付出的点击侧代价有多大？                —— 点击-NDCG@10 的变化
  Q3 只用成交样本训练是否可行？                  —— 正样本极度稀疏的后果

标签设计（分级相关度）：
    0 = 未交互   1 = 仅点击   2 = 收藏   3 = 下单
LambdaMART 原生支持分级标签，增益函数由 label_gain 控制：
    二值 (V2)        y ∈ {0,1}，gain = [0,1]
    分级-线性 (V3)   y ∈ {0..3}，gain = [0,1,2,3]
    分级-指数        y ∈ {0..3}，gain = [0,1,3,7]（LightGBM 默认）
    仅成交           y = 1 当且仅当下单

评估：点击相关性（任何正反馈）/ 成交相关性（仅下单）/ 分级 NDCG，均配对 Bootstrap.

用法：ml/.venv/Scripts/python.exe models/recsys/multi_objective.py
产物：artifacts/recsys/multi_objective_report_<ver>.json / fig_multi_objective.png
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import pickle
import time
from datetime import datetime

import numpy as np
import pandas as pd

from config import ARTIFACTS, RANDOM_SEED
from features.build_recsys_data import RecSysData
from evaluation.recsys_metrics import bootstrap_delta_ci, bootstrap_ci
from models.recsys.ranker import train_ranker

RECSYS_DIR = ARTIFACTS / "recsys"
K = 10


# ------------------------------------------------------------------ 指标
def ndcg_graded(rec: list[int], gains: dict[int, float], k: int) -> float:
    """分级 NDCG：gain 为任意非负实数，IDCG 把全部增益从大到小排在前面."""
    g = [gains.get(x, 0.0) for x in rec[:k]]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(np.array(g) * disc))
    ideal = np.sort(list(gains.values()))[::-1][:k]
    idcg = float(np.sum(ideal * disc[:len(ideal)]))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate(pred: dict, grades: dict, users: list[int]) -> dict:
    """同时给出点击侧 / 成交侧 / 分级三套指标."""
    click_rel = {u: {g for g, v in grades.get(u, {}).items() if v >= 1} for u in users}
    order_rel = {u: {g for g, v in grades.get(u, {}).items() if v == 3} for u in users}
    graded = {u: {g: float(v) for g, v in grades.get(u, {}).items()} for u in users}
    rows = []
    for u in users:
        top = pred[u][:K]
        c = len(set(top) & click_rel[u]) / max(len(click_rel[u]), 1)
        dc = sum(1 / np.log2(i + 2) for i, g in enumerate(top) if g in click_rel[u])
        ic = sum(1 / np.log2(i + 2) for i in range(min(len(click_rel[u]), K)))
        o = len(set(top) & order_rel[u])
        do = sum(1 / np.log2(i + 2) for i, g in enumerate(top) if g in order_rel[u])
        io = sum(1 / np.log2(i + 2) for i in range(min(len(order_rel[u]), K)))
        rows.append((c, dc / ic if ic else 0.0, 1.0 if o else 0.0, o,
                     do / io if io else 0.0, ndcg_graded(top, graded[u], K)))
    a = np.array(rows, dtype=float)
    return {
        "click_recall": a[:, 0], "click_ndcg": a[:, 1],
        "order_hit": a[:, 2], "orders_in_top10": a[:, 3], "order_ndcg": a[:, 4],
        "graded_ndcg": a[:, 5],
    }


def regroup(meta: list) -> list[int]:
    g, cur, cnt = [], meta[0][0], 0
    for u, _ in meta:
        if u == cur:
            cnt += 1
        else:
            g.append(cnt); cur, cnt = u, 1
    g.append(cnt)
    return g


def fit(X_tr, y_tr, m_tr, X_val, y_val, m_val, feat_names, label_gain=None):
    params = {
        "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [5, 10, 20],
        "boosting_type": "gbdt", "learning_rate": 0.05, "num_leaves": 31,
        "min_data_in_leaf": 20, "feature_fraction": 0.9, "bagging_fraction": 0.9,
        "bagging_freq": 5, "lambda_l2": 1.0, "lambdarank_truncation_level": 30,
        "verbose": -1, "seed": RANDOM_SEED, "num_threads": 6,
    }
    if label_gain is not None:
        params["label_gain"] = label_gain
    import lightgbm as lgb
    dtr = lgb.Dataset(X_tr, label=y_tr, group=regroup(m_tr), feature_name=feat_names)
    dva = lgb.Dataset(X_val, label=y_val, group=regroup(m_val), reference=dtr, feature_name=feat_names)
    t0 = time.time()
    model = lgb.train(params, dtr, num_boost_round=1500, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    return model, time.time() - t0


def predict(model, X, meta) -> dict:
    scores = model.predict(X)
    by = {}
    for (u, g), s in zip(meta, scores):
        by.setdefault(u, []).append((g, float(s)))
    return {u: [g for g, _ in sorted(v, key=lambda t: -t[1])[:100]] for u, v in by.items()}


def main() -> None:
    t_all = time.time()
    print("=" * 74)
    print("V3-2 多目标排序：点击 vs 成交")
    print("=" * 74)

    data = RecSysData()
    with open(sorted(RECSYS_DIR.glob("ranker_preds_*.pkl"))[-1], "rb") as f:
        rp = pickle.load(f)
    X_all, meta_all, val_idx = rp["X_all"], rp["meta_all"], rp["val_idx"]
    feat_names = rp.get("feature_names") or [
        "hot_score", "itemcf_score", "bpr_score", "content_score", "n_recall_sources",
        "best_recall_rank", "user_activity", "user_n_items", "user_avg_price_log",
        "item_price_log", "item_discount_log", "item_retain_ratio", "item_popularity",
        "item_days_log", "item_condition", "item_use_months", "item_category",
        "user_cat_pref", "price_ratio_to_user", "price_deviation_log"]
    val_users = set(rp["val_users"])

    # ---- 分级标签（测试期行为：与 V2 基线的标签来源一致，只是保留强度）----
    grades: dict[int, dict[int, int]] = {}
    for r in data.test.itertuples():
        lv = 3 if r.n_order > 0 else (2 if r.n_favorite > 0 else 1)
        grades.setdefault(int(r.user_id), {})[int(r.goods_id)] = lv
    n_pos = sum(len(v) for v in grades.values())
    n_click_only = sum(1 for v in grades.values() for x in v.values() if x == 1)
    n_fav = sum(1 for v in grades.values() for x in v.values() if x == 2)
    n_ord = sum(1 for v in grades.values() for x in v.values() if x == 3)
    print(f"\n[标签] 测试期正反馈 {n_pos:,}：仅点击 {n_click_only:,} ({n_click_only/n_pos:.1%})，"
          f"收藏 {n_fav:,} ({n_fav/n_pos:.1%})，下单 {n_ord:,} ({n_ord/n_pos:.1%})")

    y_grade = np.array([grades.get(u, {}).get(g, 0) for u, g in meta_all], dtype=np.int32)
    n_val = len(val_idx)
    tr_mask = np.ones(len(meta_all), dtype=bool); tr_mask[val_idx] = False
    X_tr, m_tr = X_all[tr_mask], [m for m, k in zip(meta_all, tr_mask) if k]
    X_va, m_va = X_all[val_idx], [meta_all[i] for i in val_idx]
    y_bin_tr = (y_grade[tr_mask] > 0).astype(np.int32)
    y_bin_va = (y_grade[val_idx] > 0).astype(np.int32)

    users_eval = sorted(u for u in val_users if u in grades)
    order_users = sorted(u for u in users_eval if any(v == 3 for v in grades[u].values()))
    print(f"[用户] 验证用户 {len(users_eval):,}，其中测试期有下单的 {len(order_users):,}")

    # ---- 四种标签方案 ----
    configs = {
        "二值 (V2 基线)": ("binary", None),
        "分级-线性": ("graded", [0, 1, 2, 3]),
        "分级-指数": ("graded", [0, 1, 3, 7]),
        "仅成交": ("order", None),
    }
    preds, models, times, iters = {}, {}, {}, {}
    for name, (kind, gain) in configs.items():
        if kind == "binary":
            ytr, yva = y_bin_tr, y_bin_va
        elif kind == "graded":
            ytr, yva = y_grade[tr_mask], y_grade[val_idx]
        else:
            ytr, yva = (y_grade[tr_mask] == 3).astype(np.int32), (y_grade[val_idx] == 3).astype(np.int32)
        print(f"\n  训练 [{name}]  正样本 训练 {int(ytr.sum()):,} / 验证 {int(yva.sum()):,}")
        model, dt = fit(X_tr, ytr, m_tr, X_va, yva, m_va, feat_names, gain)
        models[name], times[name], iters[name] = model, round(dt, 1), int(model.best_iteration)
        preds[name] = predict(model, X_va, m_va)
        print(f"    best_iter={model.best_iteration}，耗时 {dt:.1f}s")

    # ---- 评估 ----
    print("\n[结果] 全体验证用户（点击侧）与有下单用户（成交侧）")
    vecs = {name: evaluate(p, grades, users_eval) for name, p in preds.items()}
    vecs_o = {name: evaluate(p, grades, order_users) for name, p in preds.items()}
    base = "二值 (V2 基线)"
    table, deltas = {}, {}
    for name in configs:
        v, vo = vecs[name], vecs_o[name]
        table[name] = {
            "click_ndcg": round(float(v["click_ndcg"].mean()), 4),
            "click_recall": round(float(v["click_recall"].mean()), 4),
            "graded_ndcg": round(float(v["graded_ndcg"].mean()), 4),
            "order_ndcg": round(float(vo["order_ndcg"].mean()), 4),
            "order_hit": round(float(vo["order_hit"].mean()), 4),
            "orders_per_100_users": round(float(vo["orders_in_top10"].mean() * 100), 2),
            "best_iter": iters[name], "train_sec": times[name],
        }
        d = {}
        for key, a, b, us in (("click_ndcg", v["click_ndcg"], vecs[base]["click_ndcg"], users_eval),
                              ("graded_ndcg", v["graded_ndcg"], vecs[base]["graded_ndcg"], users_eval),
                              ("order_ndcg", vo["order_ndcg"], vecs_o[base]["order_ndcg"], order_users),
                              ("order_hit", vo["order_hit"], vecs_o[base]["order_hit"], order_users)):
            r = bootstrap_delta_ci(a, b)
            d[key] = {"delta": round(r["delta"], 4), "lo": round(r["lo"], 4),
                      "hi": round(r["hi"], 4), "p_le_0": round(r["p_boot_le_0"], 3)}
        deltas[name] = d
        print(f"  {name:12s} 点击NDCG={table[name]['click_ndcg']:.4f} 分级NDCG={table[name]['graded_ndcg']:.4f} "
              f"成交NDCG={table[name]['order_ndcg']:.4f} 成交Hit={table[name]['order_hit']:.4f}")
    print("\n[相对 V2 二值基线的配对 Bootstrap 差值]")
    for name in configs:
        if name == base:
            continue
        d = deltas[name]
        print(f"  {name:12s} 点击Δ={d['click_ndcg']['delta']:+.4f} [{d['click_ndcg']['lo']:+.4f}, {d['click_ndcg']['hi']:+.4f}]"
              f"  成交Δ={d['order_ndcg']['delta']:+.4f} [{d['order_ndcg']['lo']:+.4f}, {d['order_ndcg']['hi']:+.4f}]"
              f"  成交HitΔ={d['order_hit']['delta']:+.4f} [{d['order_hit']['lo']:+.4f}, {d['order_hit']['hi']:+.4f}]")

    # ---- 分价位段：成交偏好是否体现在排序结果中 ----
    items = data.items.drop_duplicates("item_id").set_index("item_id")
    price = items["price_clean"].to_dict()
    price_rows = {}
    for name in configs:
        top_prices = [price.get(g, np.nan) for u in users_eval for g in preds[name][u][:K]]
        price_rows[name] = round(float(np.nanmedian(top_prices)), 2)
    print(f"\n[价位] Top10 推荐商品的价格中位数: {price_rows}")

    # ---- 特征重要性对比（二值 vs 分级-线性）----
    imp = pd.DataFrame({
        "feature": feat_names,
        "gain_binary": models[base].feature_importance("gain"),
        "gain_graded": models["分级-线性"].feature_importance("gain"),
    })
    for c in ("gain_binary", "gain_graded"):
        imp[c + "_pct"] = (imp[c] / imp[c].sum() * 100).round(1)
    imp = imp.sort_values("gain_binary", ascending=False)
    print("\n[特征重要性 %] 二值 vs 分级-线性 Top 8")
    print(imp.head(8)[["feature", "gain_binary_pct", "gain_graded_pct"]].to_string(index=False))

    ci = {name: {k: bootstrap_ci(vecs[name][k]) for k in ("click_ndcg", "graded_ndcg")} for name in configs}

    ver = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = {"version": ver, "k": K, "n_users_eval": len(users_eval), "n_order_users": len(order_users),
           "label_counts": {"positive": n_pos, "click_only": n_click_only, "favorite": n_fav, "order": n_ord},
           "table": table, "delta_vs_binary": deltas, "ci": {n: {k: {kk: round(vv, 4) for kk, vv in c.items()}
                                                               for k, c in ci[n].items()} for n in ci},
           "top10_price_median": price_rows,
           "feature_importance": imp.to_dict("records"), "elapsed_sec": round(time.time() - t_all, 1)}
    with open(RECSYS_DIR / f"multi_objective_report_{ver}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5))
    names = list(configs)
    x = np.arange(len(names))
    c = [table[n]["click_ndcg"] for n in names]
    o = [table[n]["order_ndcg"] for n in names]
    axes[0].bar(x - 0.2, c, 0.38, label="点击-NDCG@10", color="#2f6fed")
    axes[0].bar(x + 0.2, o, 0.38, label="成交-NDCG@10（有下单用户）", color="#e8710a")
    axes[0].set_xticks(x); axes[0].set_xticklabels(names, fontsize=8)
    axes[0].set_ylim(min(c + o) * 0.9, max(c + o) * 1.05)
    axes[0].legend(fontsize=8); axes[0].set_title("(a) 两种相关性下的排序质量")
    for i in range(len(names)):
        axes[0].text(x[i] - 0.2, c[i], f"{c[i]:.3f}", ha="center", va="bottom", fontsize=7)
        axes[0].text(x[i] + 0.2, o[i], f"{o[i]:.3f}", ha="center", va="bottom", fontsize=7)
    top = imp.head(8)["feature"].tolist()[::-1]
    yy = np.arange(len(top))
    axes[1].barh(yy + 0.2, [imp.set_index("feature").loc[t, "gain_binary_pct"] for t in top], 0.38,
                 label="二值标签", color="#2f6fed")
    axes[1].barh(yy - 0.2, [imp.set_index("feature").loc[t, "gain_graded_pct"] for t in top], 0.38,
                 label="分级标签", color="#e8710a")
    axes[1].set_yticks(yy); axes[1].set_yticklabels(top, fontsize=8)
    axes[1].set_xlabel("gain 占比 (%)"); axes[1].legend(fontsize=8)
    axes[1].set_title("(b) 标签设计改变了哪些特征重要")
    fig.tight_layout()
    fig.savefig(RECSYS_DIR.parent.parent / "notebooks" / "figures" / "fig_multi_objective.png", dpi=150)
    print(f"\n已保存: multi_objective_report_{ver}.json，耗时 {(time.time()-t_all)/60:.1f} 分钟")


if __name__ == "__main__":
    main()

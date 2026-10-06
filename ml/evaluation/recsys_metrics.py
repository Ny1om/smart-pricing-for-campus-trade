# -*- coding: utf-8 -*-
"""
推荐系统评估指标

涵盖排序质量指标（Recall/Precision/NDCG/MAP/HitRate）与
业务多样性指标（覆盖率/多样性/新颖度）。

设计要点：
- 采用「全量排序评估」：对每个测试用户，把模型对全部候选商品的打分排序，
  取 TopK 与真实交互比对。这比采样评估更严格，也更接近真实场景。
- 支持两种真实标签定义：
    * 宽松：CLICK/FAVORITE/ORDER 均视为正反馈
    * 严格：仅 FAVORITE/ORDER 视为正反馈（更有业务意义）
"""
from __future__ import annotations

import numpy as np


def recall_at_k(recommended: list, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    topk = recommended[:k]
    return len(set(topk) & relevant) / len(relevant)


def precision_at_k(recommended: list, relevant: set, k: int) -> float:
    topk = recommended[:k]
    if not topk:
        return 0.0
    return len(set(topk) & relevant) / len(topk)


def hit_rate_at_k(recommended: list, relevant: set, k: int) -> float:
    """TopK 中是否至少命中一个（0/1）。"""
    return 1.0 if set(recommended[:k]) & relevant else 0.0


def ndcg_at_k(recommended: list, relevant: set, k: int) -> float:
    """归一化折损累计增益（二值相关性）。"""
    topk = recommended[:k]
    dcg = sum(1.0 / np.log2(i + 2) for i, item in enumerate(topk) if item in relevant)
    # 理想 DCG：相关商品全排在最前
    n_ideal = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(n_ideal))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision_at_k(recommended: list, relevant: set, k: int) -> float:
    """AP@K：相关商品在 TopK 中排序位置的精准率均值。"""
    topk = recommended[:k]
    if not relevant:
        return 0.0
    hits, score = 0, 0.0
    for i, item in enumerate(topk):
        if item in relevant:
            hits += 1
            score += hits / (i + 1)
    denom = min(len(relevant), k)
    return score / denom if denom > 0 else 0.0


def evaluate_recommendations(
    predictions: dict[int, list[int]],
    ground_truth: dict[int, set[int]],
    k_values: tuple[int, ...] = (5, 10, 20),
) -> dict:
    """对全体测试用户计算平均指标。

    Parameters
    ----------
    predictions : {user_id: [按分数降序排列的商品ID列表]}
    ground_truth: {user_id: {真实交互的商品ID}}
    """
    metrics: dict[str, float] = {}
    users = [u for u in predictions if u in ground_truth and ground_truth[u]]
    if not users:
        return {f"{m}@{k}": 0.0 for k in k_values
                for m in ("Recall", "Precision", "NDCG", "MAP", "HitRate")}

    for k in k_values:
        rec = np.mean([recall_at_k(predictions[u], ground_truth[u], k) for u in users])
        pre = np.mean([precision_at_k(predictions[u], ground_truth[u], k) for u in users])
        ndcg = np.mean([ndcg_at_k(predictions[u], ground_truth[u], k) for u in users])
        ap = np.mean([average_precision_at_k(predictions[u], ground_truth[u], k) for u in users])
        hr = np.mean([hit_rate_at_k(predictions[u], ground_truth[u], k) for u in users])
        metrics[f"Recall@{k}"] = round(float(rec), 4)
        metrics[f"Precision@{k}"] = round(float(pre), 4)
        metrics[f"NDCG@{k}"] = round(float(ndcg), 4)
        metrics[f"MAP@{k}"] = round(float(ap), 4)
        metrics[f"HitRate@{k}"] = round(float(hr), 4)

    metrics["n_users_evaluated"] = len(users)
    return metrics


def catalog_coverage(all_recommendations: list[list[int]], n_items: int, k: int = 10) -> float:
    """目录覆盖率：被推荐过的商品占全部商品的比例。

    衡量推荐系统是否只盯着少数热门商品（覆盖率过低意味着长尾商品无曝光机会）。
    """
    recommended = set()
    for rec in all_recommendations:
        recommended.update(rec[:k])
    return round(len(recommended) / n_items, 4) if n_items else 0.0


def diversity(all_recommendations: list[list[int]], item_category: dict[int, int], k: int = 10) -> float:
    """列表内多样性：推荐列表中不同品类的占比（1 表示品类完全不重复）。"""
    scores = []
    for rec in all_recommendations:
        topk = rec[:k]
        if not topk:
            continue
        cats = [item_category.get(i) for i in topk]
        scores.append(len(set(cats)) / len(topk))
    return round(float(np.mean(scores)), 4) if scores else 0.0


def novelty(all_recommendations: list[list[int]], item_popularity: dict[int, float],
            n_users: int, k: int = 10) -> float:
    """新颖度：推荐商品的平均自信息 -log2(p(item))，值越高越"不热门"。"""
    scores = []
    for rec in all_recommendations:
        for item in rec[:k]:
            p = item_popularity.get(item, 0) / max(n_users, 1)
            if p > 0:
                scores.append(-np.log2(p))
    return round(float(np.mean(scores)), 4) if scores else 0.0

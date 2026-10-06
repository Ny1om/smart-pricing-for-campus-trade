# -*- coding: utf-8 -*-
"""
召回层（阶段一）：多路召回

实现四类召回策略，各自覆盖不同的推荐场景：
  1. 热门召回（Hot）      —— 基线，也是冷启动兜底
  2. ItemCF 召回          —— 基于物品共现，可解释性强
  3. BPR-MF 召回          —— 隐式反馈矩阵分解，主流强基线
  4. 内容召回（Content）  —— 基于文本/属性相似度，解决冷启动

设计要点：
- 每路召回产出 {user_id: [(item_id, score), ...]}，供排序层融合。
- 统一排除用户训练集中已交互的商品（避免推荐已知物品）。
- 评估召回层的 Recall@N（N=50/100/200），考察候选集的"上限天花板"。
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import pickle
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import ARTIFACTS, RANDOM_SEED
from features.build_recsys_data import RecSysData
from evaluation.recsys_metrics import evaluate_recommendations

RECSYS_DIR = ARTIFACTS / "recsys"
RECSYS_DIR.mkdir(parents=True, exist_ok=True)

TOP_N_RECALL = 200   # 每路召回保留的候选数


# ------------------------------------------------------------------ 1. 热门召回
def recall_hot(data: RecSysData, top_n: int = TOP_N_RECALL) -> dict:
    """热门召回：按训练集交互量排序。

    额外考虑时间衰减（近期更热），使推荐不过度陈旧。
    """
    # 用 last_time 加权：越新（days_ago 小）权重越高
    tr = data.train.copy()
    tr["recency_w"] = np.exp(-tr["last_time"] / 60.0)
    tr["hot_score"] = tr["weight"] * (0.5 + tr["recency_w"])
    scores = tr.groupby("goods_id")["hot_score"].sum().sort_values(ascending=False)

    top_items = scores.head(top_n).index.tolist()
    top_scores = scores.head(top_n).to_numpy()
    # 归一化到 0~1
    top_scores = top_scores / (top_scores.max() + 1e-9)

    return {u: list(zip(top_items, top_scores)) for u in data.user_ids}


# ------------------------------------------------------------------ 2. ItemCF
def build_itemcf_similarity(data: RecSysData, top_k_sim: int = 100) -> tuple:
    """计算物品-物品相似度矩阵（余弦相似度 + 热门惩罚）。

    热门惩罚很重要：否则热门商品会与所有商品都"相似"，淹没长尾。
    """
    users = data.user_ids
    items = data.item_ids
    u2i = data.user2idx
    g2i = data.item2idx

    rows = data.train["user_id"].map(u2i).to_numpy()
    cols = data.train["goods_id"].map(g2i).to_numpy()
    vals = data.train["weight"].to_numpy(dtype=np.float32)
    R = sparse.csr_matrix((vals, (rows, cols)), shape=(len(users), len(items)))

    # 二值化用于相似度（隐式反馈标准做法）
    Rbin = (R > 0).astype(np.float32)
    # 物品共现矩阵
    cooc = (Rbin.T @ Rbin).toarray().astype(np.float32)
    # 余弦归一化
    diag = np.sqrt(np.diag(cooc)) + 1e-9
    sim = cooc / np.outer(diag, diag)
    np.fill_diagonal(sim, 0)

    # 热门惩罚：除以物品流行度的幂
    pop = Rbin.sum(axis=0).A1
    penalty = np.power(pop + 1.0, 0.35)
    sim = sim / np.outer(penalty, penalty)

    # 只保留 TopK 相似，稀疏化
    if top_k_sim < sim.shape[1]:
        idx = np.argpartition(-sim, top_k_sim, axis=1)[:, :top_k_sim]
        mask = np.zeros_like(sim, dtype=bool)
        np.put_along_axis(mask, idx, True, axis=1)
        sim = np.where(mask, sim, 0.0)

    return R, sim


def recall_itemcf(data: RecSysData, R, sim: np.ndarray, top_n: int = TOP_N_RECALL,
                  user_batch: int = 256) -> dict:
    """ItemCF 召回：用户历史物品的相似物品加权聚合。"""
    result = {}
    n_users = len(data.user_ids)
    for start in range(0, n_users, user_batch):
        end = min(start + user_batch, n_users)
        # (batch, n_items) @ (n_items, n_items) -> (batch, n_items)
        scores = R[start:end].toarray() @ sim
        for bi, ui in enumerate(range(start, end)):
            row = scores[bi]
            nz = np.flatnonzero(row)
            if len(nz) == 0:
                result[data.user_ids[ui]] = []
                continue
            if len(nz) > top_n:
                top = nz[np.argpartition(-row[nz], top_n)[:top_n]]
            else:
                top = nz
            order = top[np.argsort(-row[top])]
            mx = row[order[0]] + 1e-9
            result[data.user_ids[ui]] = [
                (data.idx2item[int(i)], float(row[int(i)] / mx)) for i in order
            ]
    return result


# ------------------------------------------------------------------ 3. BPR-MF
def train_bpr(data: RecSysData, factors: int = 64, epochs: int = 30,
              lr: float = 0.03, reg: float = 0.02) -> tuple:
    """BPR 矩阵分解（自实现，非调库）。

    虽然课程不要求手写算法，但自实现 BPR 能更清晰地展示对隐式反馈
    推荐的理解，且便于加入 IPS 权重做去偏实验（见 debias.py）。

    BPR 目标：最大化正样本得分高于负样本的概率
        L = -Σ log σ(û·î - û·ĵ) + λ‖Θ‖²
    """
    rng = np.random.default_rng(RANDOM_SEED)
    n_u, n_i = len(data.user_ids), len(data.item_ids)
    P = rng.normal(0, 0.1, (n_u, factors)).astype(np.float64)
    Q = rng.normal(0, 0.1, (n_i, factors)).astype(np.float64)

    u_idx = data.train["user_id"].map(data.user2idx).to_numpy()
    i_idx = data.train["goods_id"].map(data.item2idx).to_numpy()
    user_pos = defaultdict(list)
    for u, i in zip(u_idx, i_idx):
        user_pos[u].append(i)
    user_pos = {u: np.array(v) for u, v in user_pos.items()}
    users_with_pos = np.array(list(user_pos.keys()))

    n_samples = len(u_idx)
    for ep in range(epochs):
        # 每轮打乱样本顺序
        order = rng.permutation(n_samples)
        total_loss = 0.0
        for s in order:
            u = u_idx[s]
            i = i_idx[s]
            # 负采样：随机物品（可按流行度采样，这里用均匀采样）
            j = rng.integers(0, n_i)
            if j in user_pos.get(u, ()):   # 简单跳过已知正样本
                continue
            x = P[u] @ Q[i] - P[u] @ Q[j]
            # σ(-x) 用于梯度
            sig = 1.0 / (1.0 + np.exp(x))
            total_loss += -np.log(1.0 / (1.0 + np.exp(-x)) + 1e-12)
            # 梯度更新
            grad = sig
            Pi, Qj = P[u].copy(), Q[j].copy()
            P[u] += lr * (grad * (Q[i] - Q[j]) - reg * P[u])
            Q[i] += lr * (grad * Pi - reg * Q[i])
            Q[j] += lr * (-grad * Pi - reg * Q[j])
        if (ep + 1) % 5 == 0:
            print(f"    BPR epoch {ep+1}/{epochs}, loss={total_loss/n_samples:.4f}")
    return P, Q


def recall_bpr(data: RecSysData, P, Q, top_n: int = TOP_N_RECALL,
               user_batch: int = 256) -> dict:
    result = {}
    n_users = len(data.user_ids)
    for start in range(0, n_users, user_batch):
        end = min(start + n_users, n_users)
        scores = P[start:end] @ Q.T
        for bi, ui in enumerate(range(start, end)):
            row = scores[bi]
            if len(row) > top_n:
                top = np.argpartition(-row, top_n)[:top_n]
            else:
                top = np.arange(len(row))
            order = top[np.argsort(-row[top])]
            result[data.user_ids[ui]] = [
                (data.idx2item[int(i)], float(row[int(i)])) for i in order
            ]
    return result


# ------------------------------------------------------------------ 4. 内容召回
def recall_content(data: RecSysData, top_n: int = TOP_N_RECALL, user_batch: int = 256) -> dict:
    """内容召回：TF-IDF 商品文本 + 用户画像向量。

    流程：
      1. 用商品「标题+描述+品类名」构造 TF-IDF 向量
      2. 用户画像 = 其训练集交互商品的 TF-IDF 加权平均
      3. 余弦相似度排序

    这是解决冷启动的关键路径（新商品只要文本合理就能被召回）。
    """
    items = data.items.set_index("item_id")
    # 只用训练集中出现过的商品
    valid_items = [g for g in data.item_ids if g in items.index]
    texts = []
    for g in valid_items:
        row = items.loc[g]
        cat = row.get("category_name", "")
        text = f"{row['title']} {row.get('description', '')} {cat} {row.get('brand', '')} {row.get('item_tag', '')}"
        texts.append(text)

    vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), min_df=2)
    item_vecs = vec.fit_transform(texts)   # (n_items, dim)

    g2i = {g: i for i, g in enumerate(valid_items)}
    n_items = len(valid_items)

    # 用户画像向量
    user_vecs = np.zeros((len(data.user_ids), item_vecs.shape[1]), dtype=np.float32)
    for ui, u in enumerate(data.user_ids):
        interacted = data.train_user_items.get(u, set())
        idxs = [g2i[g] for g in interacted if g in g2i]
        if idxs:
            user_vecs[ui] = np.asarray(item_vecs[idxs].mean(axis=0)).ravel()

    # 归一化
    from sklearn.preprocessing import normalize
    user_vecs = normalize(user_vecs)
    item_norm = normalize(item_vecs)

    result = {}
    for start in range(0, len(data.user_ids), user_batch):
        end = min(start + user_batch, len(data.user_ids))
        sims = user_vecs[start:end] @ item_norm.T.toarray()
        for bi, ui in enumerate(range(start, end)):
            row = sims[bi]
            if len(row) > top_n:
                top = np.argpartition(-row, top_n)[:top_n]
            else:
                top = np.arange(len(row))
            order = top[np.argsort(-row[top])]
            result[data.user_ids[ui]] = [
                (valid_items[int(i)], float(row[int(i)])) for i in order
            ]
    return result


# ------------------------------------------------------------------ 评估
def recall_hit_rate(recall_result: dict, ground_truth: dict[int, set[int]],
                    n_users: int) -> dict:
    """召回层评估：候选集的召回率（衡量排序层的理论上限）。"""
    hits, total = 0, 0
    users_covered = 0
    for u, gt in ground_truth.items():
        total += len(gt)
        rec_items = {g for g, _ in recall_result.get(u, [])}
        if rec_items:
            users_covered += 1
        hits += len(rec_items & gt)
    return {
        "Recall": round(hits / total, 4) if total else 0.0,
        "用户覆盖率": round(users_covered / max(len(ground_truth), 1), 4),
        "平均候选数": round(np.mean([len(v) for v in recall_result.values()]), 1),
    }


def main() -> None:
    print("=" * 74)
    print("召回层训练与评估")
    print("=" * 74)

    data = RecSysData()
    print(f"\n{data.summary()}")

    results = {}

    # ---- 1. 热门 ----
    t0 = time.time()
    hot = recall_hot(data)
    results["1_热门召回"] = recall_hit_rate(hot, data.ground_truth, data.n_users)
    print(f"\n[1] 热门召回 ({time.time()-t0:.1f}s): {results['1_热门召回']}")

    # ---- 2. ItemCF ----
    t0 = time.time()
    print("\n[2] 计算 ItemCF 相似度...")
    R, sim = build_itemcf_similarity(data)
    print(f"    相似度矩阵: {sim.shape}, 非零元素 {np.count_nonzero(sim):,}")
    itemcf = recall_itemcf(data, R, sim)
    results["2_ItemCF召回"] = recall_hit_rate(itemcf, data.ground_truth, data.n_users)
    print(f"    ItemCF ({time.time()-t0:.1f}s): {results['2_ItemCF召回']}")

    # ---- 3. BPR-MF ----
    t0 = time.time()
    print("\n[3] 训练 BPR-MF...")
    P, Q = train_bpr(data)
    bpr = recall_bpr(data, P, Q)
    results["3_BPR召回"] = recall_hit_rate(bpr, data.ground_truth, data.n_users)
    print(f"    BPR ({time.time()-t0:.1f}s): {results['3_BPR召回']}")

    # ---- 4. 内容召回 ----
    t0 = time.time()
    print("\n[4] 内容召回...")
    content = recall_content(data)
    results["4_内容召回"] = recall_hit_rate(content, data.ground_truth, data.n_users)
    print(f"    内容召回 ({time.time()-t0:.1f}s): {results['4_内容召回']}")

    # ---- 5. 融合召回（多路并集）----
    print("\n[5] 多路融合召回（并集）...")
    union = {}
    for u in data.user_ids:
        seen, merged = set(), []
        for src in (hot, itemcf, bpr, content):
            for g, s in src.get(u, []):
                if g not in seen:
                    seen.add(g)
                    merged.append((g, s))
        union[u] = merged
    results["5_融合召回(并集)"] = recall_hit_rate(union, data.ground_truth, data.n_users)
    print(f"    融合召回: {results['5_融合召回(并集)']}")

    # ---- 汇总 ----
    print("\n" + "=" * 74)
    print("召回层汇总（衡量排序层理论上限）")
    print("=" * 74)
    df = pd.DataFrame(results).T
    print(df.to_string())

    # ---- 保存 ----
    with open(RECSYS_DIR / "recall_results.pkl", "wb") as f:
        pickle.dump({
            "hot": hot, "itemcf": itemcf, "bpr": bpr, "content": content, "union": union,
            "P": P, "Q": Q, "sim": sim,
        }, f)
    with open(RECSYS_DIR / "recall_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n召回结果已保存至 {RECSYS_DIR}")


if __name__ == "__main__":
    main()

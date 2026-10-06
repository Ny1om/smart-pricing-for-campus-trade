# -*- coding: utf-8 -*-
"""
多样性重排（MMR）—— 解决推荐覆盖率过低问题

问题诊断（见 diagnose_coverage.py）：
  排序层把 99.5% 的候选集压缩到 6.6% 的商品上（收缩 15 倍），
  基尼系数 0.9754，hot_score 单一特征贡献 55,220 gain（第二名的 7 倍）。
  根因：hot_score 是与用户无关的全局特征，lambdarank 借它给出跨用户一致的
  排序，使推荐退化为"人人相同的热门榜"。

解决方案：在排序分数之后加入**重排阶段**，用 MMR（Maximal Marginal Relevance）
在"相关性"与"多样性"之间做权衡：

    MMR = argmax_{i ∈ R\\S} [ λ · rel(i) - (1-λ) · max_{j ∈ S} sim(i, j) ]

其中 S 是已选集合，rel(i) 是排序分数（归一化），sim(i,j) 是商品相似度。
本实现用「品类 + 价格档位 + 标题字符重叠」构造相似度，避免依赖额外模型。

实验设计：对比不同 λ 下的 精度-覆盖率 权衡曲线，回答"牺牲多少精度能换来多少覆盖率"。
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd

from config import ARTIFACTS, DATA_PROCESSED, RANDOM_SEED
from features.build_recsys_data import RecSysData
from evaluation.recsys_metrics import (
    evaluate_recommendations, catalog_coverage, diversity, novelty,
)

RECSYS_DIR = ARTIFACTS / "recsys"


# ------------------------------------------------------------------ 相似度
class ItemSimilarity:
    """商品相似度：品类 + 价格档位 + 标题字符 Jaccard。

    不依赖额外模型，纯特征工程，保证可解释与低延迟。
    """

    def __init__(self, data: RecSysData):
        items = data.items.set_index("item_id")
        self.cat = items["category_id"].to_dict()
        price = items["price_clean"].to_dict()
        title = items["title"].to_dict()

        # 价格分档（对数分位，10 档）
        vals = np.array(list(price.values()))
        self.price_edges = np.quantile(vals, np.linspace(0, 1, 11))[1:-1]

        self.price_bucket = {}
        for g, p in price.items():
            self.price_bucket[g] = int(np.searchsorted(self.price_edges, p))

        # 标题字符集合（中文无需分词）
        self.title_chars = {g: set(str(t)) for g, t in title.items()}

        max_b = max(self.price_bucket.values()) if self.price_bucket else 1
        self.max_bucket = max(max_b, 1)

    def sim(self, a: int, b: int) -> float:
        """相似度 ∈ [0,1]，加权三项。"""
        s = 0.0
        # 品类相同 +0.5
        if self.cat.get(a) is not None and self.cat.get(a) == self.cat.get(b):
            s += 0.5
        # 价格档位接近（归一化距离）
        pa, pb = self.price_bucket.get(a, 0), self.price_bucket.get(b, 0)
        s += 0.2 * (1.0 - abs(pa - pb) / self.max_bucket)
        # 标题字符 Jaccard
        ca, cb = self.title_chars.get(a, set()), self.title_chars.get(b, set())
        if ca and cb:
            s += 0.3 * (len(ca & cb) / len(ca | cb))
        return s

    def max_sim_to_set(self, item: int, selected: list[int]) -> float:
        if not selected:
            return 0.0
        return max(self.sim(item, j) for j in selected)


# ------------------------------------------------------------------ MMR 重排
def mmr_rerank(candidates: list[tuple], sim: ItemSimilarity, top_k: int,
               lam: float = 0.7) -> list[int]:
    """MMR 重排。

    Parameters
    ----------
    candidates : [(goods_id, score), ...] 已按分数降序，score 越大越相关
    lam        : 相关性权重。1.0 = 纯相关性（等价于不重排）；越小越重多样性
    """
    if not candidates:
        return []

    items = [g for g, _ in candidates]
    scores = np.array([s for _, s in candidates], dtype=float)

    # 归一化到 [0,1]，消除量纲影响
    if scores.max() > scores.min():
        rel = (scores - scores.min()) / (scores.max() - scores.min())
    else:
        rel = np.ones_like(scores)

    # 取候选池的前 N 个参与重排（全量重排 O(k^2) 太慢）
    pool_size = min(len(items), max(top_k * 6, 60))
    pool_items = items[:pool_size]
    pool_rel = rel[:pool_size]

    selected: list[int] = []
    remaining = list(range(pool_size))

    while len(selected) < top_k and remaining:
        best_pos, best_val = None, -1e9
        for pos in remaining:
            i = pool_items[pos]
            penalty = sim.max_sim_to_set(i, [pool_items[j] for j in selected])
            val = lam * pool_rel[pos] - (1 - lam) * penalty
            if val > best_val:
                best_val, best_pos = val, pos
        selected.append(best_pos)
        remaining.remove(best_pos)

    return [pool_items[j] for j in selected]


# ------------------------------------------------------------------ 主实验
def main() -> None:
    print("=" * 74)
    print("多样性重排（MMR）实验：精度 vs 覆盖率的权衡")
    print("=" * 74)

    data = RecSysData()
    ranker_files = sorted(RECSYS_DIR.glob("ranker_preds_*.pkl"))
    with open(ranker_files[-1], "rb") as f:
        rp = pickle.load(f)

    pred = rp["pred"]
    val_users = rp["val_users"]
    gt_val = rp["gt_val"]
    cands = rp["candidates"]

    sim = ItemSimilarity(data)
    n_items = data.n_items

    # ---- 候选按分数排序（rank_predict 已排序，但需带分数） ----
    # pred 只存了 item 列表；用 all_cands 的顺序近似（merge_candidates 的输出顺序
    # 是"来源数+分数和"排序，与 ranker 输出不完全一致）。
    # 为保证 MMR 使用真实排序分数，这里从 ranker 重新打分代价高，
    # 改用 pred 列表顺序作为相关性代理（已是 ranker 排序结果）。
    def get_candidates(u):
        order = pred.get(u, [])
        sc_map = {}
        for g, sc in cands.get(u, []):
            ssum = sum(sc.get(k, 0.0) for k in ("hot", "itemcf", "bpr", "content"))
            sc_map[g] = ssum
        # 用 ranker 顺序 -> 分数单调递减（排名即相关性序）
        n = len(order)
        return [(g, float(n - i)) for i, g in enumerate(order)]

    print(f"\n验证用户 {len(val_users):,}，商品 {n_items:,}")

    # ---- 计算商品的 popularity 分布（gap 分析用） ----
    pop = data.item_popularity
    pop_vals = np.array([pop.get(g, 0) for g in data.item_ids])

    rows = []
    stored = {}

    for lam, label in [(1.0, "λ=1.0（不重排，基线）"), (0.9, "λ=0.9"),
                       (0.8, "λ=0.8"), (0.7, "λ=0.7"), (0.6, "λ=0.6"),
                       (0.5, "λ=0.5"), (0.3, "λ=0.3")]:
        print(f"\n[{label}] 重排中...")
        recs = {}
        for u in val_users:
            cl = get_candidates(u)
            if lam >= 1.0:
                recs[u] = [g for g, _ in cl[:100]]
            else:
                recs[u] = mmr_rerank(cl, sim, 100, lam)

        m = evaluate_recommendations(recs, gt_val, (10,))
        rec_lists = [recs[u] for u in recs]
        cov = catalog_coverage(rec_lists, n_items, 10)
        div = diversity(rec_lists, data.item_category, 10)
        nov = novelty(rec_lists, pop, data.n_users, 10)

        # 长尾曝光率：推荐商品中属于"冷门"（训练集交互数低于中位数）的比例
        median_pop = float(np.median(pop_vals))
        tail_cnt, all_cnt = 0, 0
        for lst in rec_lists:
            for g in lst[:10]:
                all_cnt += 1
                if pop.get(g, 0) <= median_pop:
                    tail_cnt += 1
        tail_rate = tail_cnt / max(all_cnt, 1)

        row = {
            "配置": label,
            "NDCG@10": m["NDCG@10"],
            "Recall@10": m["Recall@10"],
            "HitRate@10": m["HitRate@10"],
            "覆盖率@10": cov,
            "多样性@10": div,
            "新颖度@10": nov,
            "长尾曝光率": round(tail_rate, 4),
        }
        rows.append(row)
        stored[label] = recs
        print(f"    NDCG@10={m['NDCG@10']}  覆盖率={cov}  多样性={div}  "
              f"新颖度={nov}  长尾曝光={tail_rate:.3f}")

    # ---- 汇总 ----
    print("\n" + "=" * 74)
    print("精度-覆盖率权衡表")
    print("=" * 74)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    base = df.iloc[0]
    print(f"\n相对基线（λ=1.0）：")
    for _, r in df.iloc[1:].iterrows():
        d_ndcg = (r["NDCG@10"] - base["NDCG@10"]) / base["NDCG@10"] * 100
        d_cov = (r["覆盖率@10"] - base["覆盖率@10"]) / base["覆盖率@10"] * 100
        print(f"    {r['配置']:<22} NDCG {d_ndcg:+6.2f}%   覆盖率 {d_cov:+7.1f}%")

    df.to_csv(RECSYS_DIR / "mmr_tradeoff.csv", index=False, encoding="utf-8-sig")

    with open(RECSYS_DIR / "mmr_results.pkl", "wb") as f:
        pickle.dump({"stored": stored, "table": rows}, f)

    print(f"\n结果已保存 -> {RECSYS_DIR / 'mmr_tradeoff.csv'}")

    # ---- 给出推荐配置 ----
    print("\n" + "=" * 74)
    print("配置建议")
    print("=" * 74)
    # 寻找 NDCG 损失 <5% 前提下覆盖率最高的配置
    best = None
    for _, r in df.iterrows():
        loss = (base["NDCG@10"] - r["NDCG@10"]) / base["NDCG@10"]
        if loss <= 0.05:
            if best is None or r["覆盖率@10"] > best["覆盖率@10"]:
                best = r
    if best is not None:
        print(f"    在 NDCG 损失 <5% 约束下，最优配置：{best['配置']}")
        print(f"    NDCG@10={best['NDCG@10']}  覆盖率={best['覆盖率@10']}  "
              f"（较基线提升 {(best['覆盖率@10']/base['覆盖率@10']-1)*100:.0f}%）")


if __name__ == "__main__":
    main()

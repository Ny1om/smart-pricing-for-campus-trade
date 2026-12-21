# -*- coding: utf-8 -*-
"""V3-1 序列推荐模型对照：SASRec vs BPR-MF，并作为第 5 路召回接入排序层.

V2 的召回层（热门 / ItemCF / BPR-MF / 内容）全部把用户历史当作一个**无序集合**，
忽略了"先看了什么、后看了什么"的顺序信息. 本实验引入序列推荐模型 SASRec
(Self-Attentive Sequential Recommendation, ICDM 2018) 回答两个问题：

  Q1 序列信息有没有价值？    —— SASRec 单路召回 vs BPR-MF 单路（同一评估协议）
  Q2 价值在谁身上？          —— 按用户活跃度分层，看增益来自哪一类用户
  Q3 接入排序层有没有增益？  —— 5 路召回 + 21 维特征重训 LambdaMART，与 V2 基线配对比较

防泄漏设计：
  * 训练序列只使用 data.train（较早 80% 行为），按时间从旧到新排列；
  * 早停用训练期内的 leave-one-out（每个用户训练序列的最后一个商品），
    **不碰** 测试期标签；测试期行为只用于最终评估；
  * 在线打分时屏蔽用户训练期已交互的商品（与 recall.py 一致）.

用法：ml/.venv/Scripts/python.exe models/recsys/sequential.py
产物：artifacts/recsys/sequential_report_<ver>.json / sasrec_<ver>.pt
      artifacts/recsys/ranker_seq_<ver>.pkl / ranker_seq_preds_<ver>.pkl / fig_sequential.png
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
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ARTIFACTS, RANDOM_SEED
from features.build_recsys_data import RecSysData
from evaluation.recsys_metrics import (
    bootstrap_delta_ci, catalog_coverage, evaluate_recommendations,
    per_user_metrics, recall_at_k,
)

RECSYS_DIR = ARTIFACTS / "recsys"
TOP_N = 200            # 与 recall.py 保持一致
MAX_LEN = 50           # 序列最大长度（取最近的 50 个行为）
K = 10


# ------------------------------------------------------------------ 模型
class SASRec(nn.Module):
    """SASRec：物品嵌入 + 可学习位置嵌入 + 因果自注意力块.

    因果掩码保证位置 t 的表示只依赖 t 及之前的商品；
    输出层与物品嵌入共享（weight tying），打分即隐藏向量与物品嵌入的内积.
    规模受控（CPU 可训）：d=32，2 个块，2 个头，参数量 ≈ 8 万.
    """

    def __init__(self, n_items: int, d: int = 32, n_blocks: int = 2, n_heads: int = 2,
                 max_len: int = MAX_LEN, dropout: float = 0.2):
        super().__init__()
        self.d = d
        self.item_emb = nn.Embedding(n_items + 1, d, padding_idx=0)   # 0 为填充
        self.pos_emb = nn.Embedding(max_len, d)
        self.emb_drop = nn.Dropout(dropout)
        block = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=d * 2, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, num_layers=n_blocks)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, d)
        nn.init.normal_(self.item_emb.weight, 0, 0.02)
        nn.init.normal_(self.pos_emb.weight, 0, 0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: (B, L) 取值 0..n_items（0=填充，右对齐填充在尾部）. 返回 (B, L, d)."""
        B, L = seq.shape
        x = self.item_emb(seq) * (self.d ** 0.5) + self.pos_emb.weight[:L].unsqueeze(0)
        x = self.emb_drop(x)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=seq.device), diagonal=1)
        x = self.encoder(x, mask=causal)
        return self.out(self.norm(x))

    @torch.no_grad()
    def score_all(self, seq: torch.Tensor) -> torch.Tensor:
        """用序列最后一个非填充位置的表示对全部商品打分. 返回 (B, n_items)."""
        self.eval()
        h = self(seq)
        last = (seq != 0).sum(dim=1).clamp(min=1) - 1           # (B,)
        h_last = h[torch.arange(h.size(0)), last]                # (B, d)
        return h_last @ self.item_emb.weight[1:].T               # (B, n_items)


# ------------------------------------------------------------------ 数据
def build_sequences(data: RecSysData, max_len: int = MAX_LEN) -> dict[int, list[int]]:
    """每个用户的训练期序列（按时间从旧到新），元素为商品在 item2idx 中的下标 + 1."""
    tr = data.train.sort_values(["user_id", "last_time"], ascending=[True, False])
    seqs: dict[int, list[int]] = defaultdict(list)
    for u, g in zip(tr["user_id"].to_numpy(), tr["goods_id"].map(data.item2idx).to_numpy()):
        seqs[int(u)].append(int(g) + 1)
    return {u: s[-max_len:] for u, s in seqs.items()}


def pad_batch(seqs: list[list[int]], max_len: int = MAX_LEN) -> torch.Tensor:
    out = torch.zeros(len(seqs), max_len, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def train_sasrec(data: RecSysData, seqs: dict[int, list[int]], epochs: int = 60,
                 batch: int = 128, lr: float = 1e-3, patience: int = 8) -> tuple:
    """按原论文训练：对序列做 next-item 预测，每个正样本配 1 个均匀负样本，BCE 损失.

    早停信号：训练期内 leave-one-out 的 HitRate@10（每个用户用去掉最后一项的序列
    预测被去掉的那一项），完全不使用测试期数据.
    """
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    n_items = data.n_items
    users = sorted(seqs)
    model = SASRec(n_items)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"    SASRec 参数量: {n_params:,}（d={model.d}）")

    # leave-one-out 验证集：序列 >= 3 的用户
    lo_users = [u for u in users if len(seqs[u]) >= 3]
    val_in = pad_batch([seqs[u][:-1] for u in lo_users])
    val_tgt = torch.tensor([seqs[u][-1] for u in lo_users])
    train_mask = torch.zeros(len(lo_users), n_items, dtype=torch.bool)
    for i, u in enumerate(lo_users):
        train_mask[i, torch.tensor(seqs[u][:-1]) - 1] = True   # 嵌入下标比商品下标大 1

    best, best_state, bad, history = 0.0, None, 0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(len(users))
        tot, nb = 0.0, 0
        for s in range(0, len(users), batch):
            bu = [users[i] for i in perm[s:s + batch]]
            seq = pad_batch([seqs[u] for u in bu])                      # (B, L)
            inp, tgt = seq[:, :-1], seq[:, 1:]
            pos_mask = tgt != 0
            neg = torch.randint(1, n_items + 1, tgt.shape)              # 均匀负采样
            neg = torch.where(pos_mask, neg, torch.zeros_like(neg))
            h = model(inp)                                              # (B, L-1, d)
            E = model.item_emb.weight
            pos = (h * E[tgt]).sum(-1)
            negs = (h * E[neg]).sum(-1)
            loss = F.binary_cross_entropy_with_logits(pos[pos_mask], torch.ones_like(pos[pos_mask])) \
                + F.binary_cross_entropy_with_logits(negs[pos_mask], torch.zeros_like(negs[pos_mask]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        # ---- leave-one-out 验证 ----
        sc = model.score_all(val_in)
        sc[train_mask] = -1e9
        top = sc.topk(K, dim=1).indices + 1
        hit = float((top == val_tgt.unsqueeze(1)).any(dim=1).float().mean())
        history.append({"epoch": ep + 1, "loss": round(tot / nb, 4), "loo_hit10": round(hit, 4)})
        if ep == 0 or (ep + 1) % 5 == 0:
            print(f"    epoch {ep+1:>2}/{epochs} loss={tot/nb:.4f} LOO-HitRate@10={hit:.4f}")
        if hit > best + 1e-5:
            best, bad = hit, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print(f"    早停于第 {ep+1} 轮（最佳 LOO-HitRate@10={best:.4f}）")
                break
    if best_state:
        model.load_state_dict(best_state)
    return model, time.time() - t0, n_params, {"best_loo_hit10": round(best, 4), "history": history}


@torch.no_grad()
def sasrec_recall(model: SASRec, data: RecSysData, seqs: dict[int, list[int]],
                  top_n: int = TOP_N, batch: int = 256) -> dict:
    """对每个用户全量打分，屏蔽训练期已交互商品，取 TopN."""
    users = data.user_ids
    result = {}
    for s in range(0, len(users), batch):
        bu = users[s:s + batch]
        sc = model.score_all(pad_batch([seqs.get(u, []) for u in bu])).numpy()
        for bi, u in enumerate(bu):
            row = sc[bi]
            seen = data.train_user_items.get(u, set())
            if seen:
                idx = [data.item2idx[g] for g in seen if g in data.item2idx]
                row[idx] = -np.inf
            n = min(top_n, np.isfinite(row).sum())
            top = np.argpartition(-row, n - 1)[:n]
            order = top[np.argsort(-row[top])]
            mx = row[order[0]] + 1e-9
            result[u] = [(data.idx2item[int(i)], float(row[int(i)] / mx)) for i in order]
    return result


def recall_of(rec: dict, gt: dict) -> float:
    hits = sum(len({g for g, _ in rec.get(u, [])} & g) for u, g in gt.items())
    total = sum(len(g) for g in gt.values())
    return round(hits / total, 4) if total else 0.0


# ------------------------------------------------------------------ 主流程
def main() -> None:
    t_all = time.time()
    torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))
    print("=" * 74)
    print("V3-1 序列推荐模型对照：SASRec vs BPR-MF，以及作为第 5 路召回")
    print("=" * 74)

    data = RecSysData()
    print(f"\n{data.summary()}")
    with open(RECSYS_DIR / "recall_results.pkl", "rb") as f:
        rc = pickle.load(f)
    with open(sorted(RECSYS_DIR.glob("ranker_preds_*.pkl"))[-1], "rb") as f:
        rp = pickle.load(f)
    gt = data.ground_truth

    # ---- 1. 序列统计 ----
    seqs = build_sequences(data)
    lens = np.array([len(s) for s in seqs.values()])
    print(f"\n[序列] 用户 {len(seqs):,}，长度 均值 {lens.mean():.1f} / 中位 {np.median(lens):.0f} / "
          f"P90 {np.percentile(lens, 90):.0f} / 最大 {lens.max()}（截断到 {MAX_LEN}）")

    # ---- 2. 训练 ----
    print("\n[1] 训练 SASRec")
    model, t_train, n_params, train_log = train_sasrec(data, seqs)
    print(f"    训练耗时 {t_train:.1f}s")

    # ---- 3. 召回层对比 ----
    print("\n[2] 召回层对比（Recall@200，全量测试用户）")
    seq_rec = sasrec_recall(model, data, seqs)
    union_bs, union5 = {}, {}
    for u in data.user_ids:
        seen, a, b = set(), [], []
        for src in (rc["bpr"], seq_rec):
            for g, s in src.get(u, []):
                if g not in seen:
                    seen.add(g); a.append((g, s)); b.append((g, s))
        for src in (rc["hot"], rc["itemcf"], rc["content"]):
            for g, s in src.get(u, []):
                if g not in seen:
                    seen.add(g); b.append((g, s))
        union_bs[u], union5[u] = a, b

    recall_tbl = {
        "热门": recall_of(rc["hot"], gt), "ItemCF": recall_of(rc["itemcf"], gt),
        "BPR-MF": recall_of(rc["bpr"], gt), "内容": recall_of(rc["content"], gt),
        "SASRec": recall_of(seq_rec, gt),
        "BPR+SASRec 并集": recall_of(union_bs, gt),
        "四路并集 (V2)": recall_of(rc["union"], gt),
        "五路并集 (V3)": recall_of(union5, gt),
    }
    for k, v in recall_tbl.items():
        print(f"    {k:16s} {v:.4f}")

    # SASRec 与 BPR 的重合度：互补性
    inter = np.mean([len({g for g, _ in seq_rec[u][:50]} & {g for g, _ in rc["bpr"].get(u, [])[:50]})
                     for u in gt])
    print(f"    SASRec/BPR Top50 平均重合商品数: {inter:.1f} / 50")

    # ---- 4. 谁受益：按活跃度分层 ----
    print("\n[3] 分层：SASRec − BPR 的逐用户 Recall@200")
    act = data.train.groupby("user_id").size().to_dict()
    users_eval = [u for u in gt if u in seq_rec]
    vals = np.array([act.get(u, 0) for u in users_eval])
    q1, q2 = np.quantile(vals, [1 / 3, 2 / 3])
    buckets = {"低活跃": vals <= q1, "中活跃": (vals > q1) & (vals <= q2), "高活跃": vals > q2}
    strat = {}
    for name, mask in buckets.items():
        us = [u for u, m in zip(users_eval, mask) if m]
        v_seq = np.array([recall_at_k([g for g, _ in seq_rec[u]], gt[u], TOP_N) for u in us])
        v_bpr = np.array([recall_at_k([g for g, _ in rc["bpr"].get(u, [])], gt[u], TOP_N) for u in us])
        d = bootstrap_delta_ci(v_seq, v_bpr)
        strat[name] = {"n_users": len(us), "seq_len_median": float(np.median([len(seqs[u]) for u in us])),
                       "recall_sasrec": round(float(v_seq.mean()), 4),
                       "recall_bpr": round(float(v_bpr.mean()), 4),
                       "delta": round(d["delta"], 4), "lo": round(d["lo"], 4), "hi": round(d["hi"], 4)}
        print(f"    {name} {len(us):>4} 人  序列中位长 {strat[name]['seq_len_median']:.0f}  "
              f"SASRec {v_seq.mean():.4f} vs BPR {v_bpr.mean():.4f}  Δ={d['delta']:+.4f} "
              f"[{d['lo']:+.4f}, {d['hi']:+.4f}]")
    from scipy.stats import spearmanr
    v_seq_all = np.array([recall_at_k([g for g, _ in seq_rec[u]], gt[u], TOP_N) for u in users_eval])
    v_bpr_all = np.array([recall_at_k([g for g, _ in rc["bpr"].get(u, [])], gt[u], TOP_N) for u in users_eval])
    rho, p_rho = spearmanr(vals, v_seq_all - v_bpr_all)
    print(f"    序列长度 与 (SASRec−BPR) 的 Spearman 相关: ρ={rho:+.3f} (p={p_rho:.2e})")

    # ---- 5. 排序层：直接排序 vs 接入 LTR ----
    print("\n[4] 排序层")
    from models.recsys.ranker import RankerFeatures, merge_candidates, train_ranker, rank_predict
    val_users = sorted(rp["val_users"])
    gt_val = rp["gt_val"]
    seq_direct = {u: [g for g, _ in seq_rec[u][:100]] for u in val_users}
    m_direct = evaluate_recommendations(seq_direct, gt_val, (K,))

    class SeqFeatures(RankerFeatures):
        """在 V2 的 20 维排序特征之后追加第 5 路召回分数."""

        def build(self, user_id: int, item_id: int, scores: dict) -> list[float]:
            return super().build(user_id, item_id, scores) + [scores.get("seq", 0.0)]

        @staticmethod
        def feature_names() -> list[str]:
            return RankerFeatures.feature_names() + ["seq_score"]

    recall_dicts = {"hot": rc["hot"], "itemcf": rc["itemcf"], "bpr": rc["bpr"],
                    "content": rc["content"], "seq": seq_rec}
    fe = SeqFeatures(data)
    feat_names = fe.feature_names()
    all_cands = merge_candidates(data, recall_dicts, 200, TOP_N)

    X, y, groups, meta = [], [], [], []
    from models.recsys.ranker import build_ranking_dataset
    X_all, y_all, groups_all, meta_all = build_ranking_dataset(data, all_cands, fe, data.ground_truth)

    users = np.array(data.user_ids)
    perm = np.random.default_rng(RANDOM_SEED).permutation(len(users))
    n_val = int(len(users) * 0.25)
    val_set = set(users[perm[:n_val]])
    assert val_set == set(val_users), "用户划分与 V2 基线不一致"

    tr_idx, val_idx = [], []
    pos = 0
    for u in data.user_ids:
        n = len(all_cands.get(u, []))
        if n:
            (tr_idx if u not in val_set else val_idx).extend(range(pos, pos + n))
            pos += n
    tr_idx, val_idx = np.array(tr_idx), np.array(val_idx)

    def regroup(idx):
        mu = [meta_all[i][0] for i in idx]
        g, cur, cnt = [], mu[0], 0
        for u in mu:
            if u == cur:
                cnt += 1
            else:
                g.append(cnt); cur, cnt = u, 1
        g.append(cnt)
        return g

    t0 = time.time()
    model_ltr = train_ranker(X_all[tr_idx], y_all[tr_idx], regroup(tr_idx),
                             X_all[val_idx], y_all[val_idx], regroup(val_idx), feat_names)
    t_ltr = time.time() - t0
    print(f"    5 路 LTR 训练 {t_ltr:.1f}s, best_iter={model_ltr.best_iteration}, "
          f"候选平均 {np.mean([len(v) for v in all_cands.values()]):.0f}, 特征 {X_all.shape[1]} 维")
    ltr_seq = rank_predict(model_ltr, X_all[val_idx], [meta_all[i] for i in val_idx], data, top_k=100)
    ltr_base = rp["pred"]
    bpr_direct = {u: [g for g, _ in rc["bpr"].get(u, [])[:100]] for u in val_users}

    rows = {
        "BPR 单路直出": evaluate_recommendations(bpr_direct, gt_val, (K,)),
        "SASRec 单路直出": evaluate_recommendations(seq_direct, gt_val, (K,)),
        "LTR 四路 (V2 基线)": evaluate_recommendations({u: ltr_base[u][:100] for u in val_users}, gt_val, (K,)),
        "LTR 五路 + seq 特征 (V3)": evaluate_recommendations(ltr_seq, gt_val, (K,)),
    }
    for k, v in rows.items():
        print(f"    {k:26s} NDCG@10={v[f'NDCG@{K}']:.4f} Recall@10={v[f'Recall@{K}']:.4f} "
              f"HitRate@10={v[f'HitRate@{K}']:.4f}")

    va = per_user_metrics(ltr_seq, gt_val, K)
    vb = per_user_metrics({u: ltr_base[u][:100] for u in val_users}, gt_val, K)
    idx = {int(u): i for i, u in enumerate(vb["users"])}
    pos_v = np.array([idx[int(u)] for u in va["users"]])
    delta = {m: bootstrap_delta_ci(va[m], vb[m][pos_v]) for m in ("ndcg", "recall", "hit")}
    print(f"    V3 − V2 (配对 Bootstrap): dNDCG@10={delta['ndcg']['delta']:+.4f} "
          f"[{delta['ndcg']['lo']:+.4f}, {delta['ndcg']['hi']:+.4f}], p(Δ≤0)={delta['ndcg']['p_boot_le_0']:.3f}")

    imp = pd.DataFrame({"feature": feat_names, "gain": model_ltr.feature_importance("gain")}
                       ).sort_values("gain", ascending=False)
    print("    特征重要性 Top 8:")
    for r in imp.head(8).itertuples():
        print(f"      {r.feature:22s} {r.gain:10.1f}")
    cov_b = catalog_coverage([ltr_base[u][:K] for u in val_users], data.n_items, K)
    cov_s = catalog_coverage([ltr_seq[u][:K] for u in val_users], data.n_items, K)
    print(f"    覆盖率@10: V2 {cov_b:.4f} → V3 {cov_s:.4f}")

    # ---- 6. 保存 ----
    ver = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = {
        "version": ver,
        "sequence_stats": {"n_users": len(seqs), "len_mean": round(float(lens.mean()), 2),
                           "len_median": float(np.median(lens)), "len_p90": float(np.percentile(lens, 90)),
                           "max_len": MAX_LEN},
        "train": {"time_sec": round(t_train, 1), "n_params": n_params, **train_log},
        "recall": recall_tbl,
        "top50_overlap_with_bpr": round(float(inter), 2),
        "by_activity": strat,
        "len_gain_spearman": {"rho": round(float(rho), 4), "p": float(p_rho)},
        "ranking": rows,
        "ranking_delta_v3_minus_v2": {m: {k: round(v[k], 4) for k in ("delta", "lo", "hi", "p_boot_le_0")}
                                      for m, v in delta.items()},
        "feature_importance_top": imp.head(12).to_dict("records"),
        "coverage_v2": cov_b, "coverage_v3": cov_s,
        "ltr_train_time_sec": round(t_ltr, 1), "best_iter": int(model_ltr.best_iteration),
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    with open(RECSYS_DIR / f"sequential_report_{ver}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    torch.save({"state_dict": model.state_dict(), "n_items": data.n_items, "max_len": MAX_LEN},
               RECSYS_DIR / f"sasrec_{ver}.pt")
    import joblib
    joblib.dump({"model": model_ltr, "feature_names": feat_names}, RECSYS_DIR / f"ranker_seq_{ver}.pkl")

    # ---- 7. 图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    names = ["热门", "ItemCF", "内容", "BPR", "SASRec", "四路\n并集", "五路\n并集"]
    keys = ["热门", "ItemCF", "内容", "BPR-MF", "SASRec", "四路并集 (V2)", "五路并集 (V3)"]
    vals_ = [recall_tbl[k] for k in keys]
    colors = ["#9aa5b1"] * 3 + ["#2f6fed", "#e8710a", "#9aa5b1", "#9aa5b1"]
    axes[0].bar(range(len(names)), vals_, color=colors)
    axes[0].set_xticks(range(len(names))); axes[0].set_xticklabels(names, fontsize=8)
    axes[0].set_ylabel("Recall@200"); axes[0].set_title("(a) 各路召回率")
    for i, v in enumerate(vals_):
        axes[0].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
    axes[0].set_ylim(0, max(vals_) * 1.18)

    hist = train_log["history"]
    axes[1].plot([h["epoch"] for h in hist], [h["loss"] for h in hist], label="训练损失")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("BCE 损失"); axes[1].legend(fontsize=8)
    ax2 = axes[1].twinx()
    ax2.plot([h["epoch"] for h in hist], [h["loo_hit10"] for h in hist], c="#e8710a", label="LOO HitRate@10")
    ax2.set_ylabel("LOO HitRate@10"); ax2.legend(fontsize=8, loc="lower right")
    axes[1].set_title("(b) 训练过程与早停")

    bn = ["低活跃", "中活跃", "高活跃"]
    dm = [strat[b]["delta"] for b in bn]
    lo = [strat[b]["delta"] - strat[b]["lo"] for b in bn]
    hi = [strat[b]["hi"] - strat[b]["delta"] for b in bn]
    axes[2].bar(range(3), dm, yerr=[lo, hi], capsize=4, color=["#9aa5b1", "#5b8def", "#2f6fed"])
    axes[2].axhline(0, c="k", lw=0.8)
    axes[2].set_xticks(range(3)); axes[2].set_xticklabels(
        [f"{b}\n(n={strat[b]['n_users']})" for b in bn], fontsize=8)
    axes[2].set_ylabel("Recall@200 差值 (SASRec − BPR)")
    axes[2].set_title("(c) 增益来自哪类用户")
    fig.tight_layout()
    fig.savefig(RECSYS_DIR.parent.parent / "notebooks" / "figures" / "fig_sequential.png", dpi=150)
    print(f"\n已保存: sequential_report_{ver}.json 等，总耗时 {(time.time()-t_all)/60:.1f} 分钟")


if __name__ == "__main__":
    main()

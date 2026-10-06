# -*- coding: utf-8 -*-
"""
深度学习进阶模块：NCF 与 DeepFM（CPU 训练）

算力约束说明：
  本机 GPU 为 Intel Arc B580，无 CUDA 支持，因此深度学习全部 CPU 训练。
  这决定了模型规模必须受控（参数量 < 2M，训练数据 < 100 万样本，
  单次训练 < 40 分钟）。

两个模型：
  1. NCF（Neural Collaborative Filtering）
     - GMF 分支：广义矩阵分解（用户/物品 Embedding 逐元素积）
     - MLP 分支：多层感知机学习非线性交互
     - 融合两个分支输出预测
     定位：召回层的深度学习替代方案，与 BPR-MF 对比。

  2. DeepFM
     - FM 部分：自动学习二阶特征交叉
     - Deep 部分：学习高阶非线性交叉
     - 共享 Embedding，端到端训练
     定位：排序层的深度学习替代方案，与 LightGBM Ranker 对比。

实验价值：回答"在表格型推荐数据上，深度学习是否值得"这一经典问题。
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import time
from collections import defaultdict
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ARTIFACTS, RANDOM_SEED
from features.build_recsys_data import RecSysData

RECSYS_DIR = ARTIFACTS / "recsys"


def set_seed(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------------ NCF
class NCF(nn.Module):
    """Neural Collaborative Filtering (He et al., WWW 2017)。

    GMF 分支捕获线性交互，MLP 分支捕获非线性交互，最后拼接输出。
    参数量约 n_users*32 + n_items*32 + MLP 隐藏层，约 0.5M。
    """

    def __init__(self, n_users: int, n_items: int, gmf_dim: int = 32,
                 mlp_dim: int = 32, mlp_layers=(64, 32, 16)):
        super().__init__()
        # GMF 分支
        self.gmf_user = nn.Embedding(n_users, gmf_dim)
        self.gmf_item = nn.Embedding(n_items, gmf_dim)
        # MLP 分支
        self.mlp_user = nn.Embedding(n_users, mlp_dim)
        self.mlp_item = nn.Embedding(n_items, mlp_dim)

        layers, prev = [], mlp_dim * 2
        for h in mlp_layers:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.2)]
            prev = h
        self.mlp = nn.Sequential(*layers)

        # 融合层
        self.fuse = nn.Linear(gmf_dim + mlp_layers[-1], 1)

        self._init_weights()

    def _init_weights(self):
        for e in [self.gmf_user, self.gmf_item, self.mlp_user, self.mlp_item]:
            nn.init.normal_(e.weight, 0, 0.05)

    def forward(self, u, i):
        gu = self.gmf_user(u)
        gi = self.gmf_item(i)
        gmf_out = gu * gi                      # 逐元素积

        mu = self.mlp_user(u)
        mi = self.mlp_item(i)
        mlp_out = self.mlp(torch.cat([mu, mi], dim=-1))

        x = torch.cat([gmf_out, mlp_out], dim=-1)
        return self.fuse(x).squeeze(-1)


def train_ncf(data: RecSysData, epochs: int = 12, batch_size: int = 4096,
              lr: float = 1e-3, neg_ratio: int = 4) -> tuple:
    """训练 NCF（BPR pairwise loss，与 BPR-MF 保持一致以公平对比）。"""
    set_seed()
    n_users, n_items = data.n_users, data.n_items

    u_arr = data.train["user_id"].map(data.user2idx).to_numpy()
    i_arr = data.train["goods_id"].map(data.item2idx).to_numpy()

    user_pos = defaultdict(set)
    for u, i in zip(u_arr, i_arr):
        user_pos[u].add(i)

    model = NCF(n_users, n_items)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"    NCF 参数量: {n_params:,}")
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    n = len(u_arr)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(n)
        total_loss = 0.0
        n_batch = 0
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            bu = torch.from_numpy(u_arr[idx]).long()
            bi = torch.from_numpy(i_arr[idx]).long()
            # 负采样
            bj = torch.randint(0, n_items, (len(idx),)).long()

            pos_score = model(bu, bi)
            neg_score = model(bu, bj)
            # BPR loss
            loss = -F.logsigmoid(pos_score - neg_score).mean()

            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            n_batch += 1
        if (ep + 1) % 3 == 0:
            print(f"    NCF epoch {ep+1}/{epochs}, loss={total_loss/max(n_batch,1):.4f}")
    train_time = time.time() - t0
    return model, train_time, n_params


@torch.no_grad()
def ncf_recommend(model, data: RecSysData, top_n: int = 200, batch: int = 512) -> dict:
    """全量打分并取 TopN。"""
    model.eval()
    result = {}
    n_users, n_items = data.n_users, data.n_items
    all_items = torch.arange(n_items).long()
    for start in range(0, n_users, batch):
        end = min(start + batch, n_users)
        bu = torch.arange(start, end).long().unsqueeze(1).expand(-1, n_items).reshape(-1)
        bi = all_items.repeat(end - start)
        scores = model(bu, bi).numpy().reshape(end - start, n_items)
        for bi_idx, ui in enumerate(range(start, end)):
            row = scores[bi_idx]
            top = np.argpartition(-row, top_n)[:top_n] if len(row) > top_n else np.arange(len(row))
            order = top[np.argsort(-row[top])]
            result[data.user_ids[ui]] = [(data.idx2item[int(i)], float(row[int(i)])) for i in order]
    return result


# ------------------------------------------------------------------ DeepFM
class DeepFM(nn.Module):
    """DeepFM (Guo et al., IJCAI 2017)。

    用于排序任务：输入是候选的类别特征（用户ID、商品ID、品类等）。
    FM 部分建模二阶交叉，Deep 部分建模高阶交叉，共享 Embedding。

    参数量受控：Embedding 维度 8，隐藏层 (64, 32)。
    """

    def __init__(self, field_dims: list[int], embed_dim: int = 8,
                 mlp_layers=(64, 32), dropout: float = 0.2):
        super().__init__()
        self.embedding = nn.Embedding(sum(field_dims), embed_dim)
        # 各特征的偏移量，用于在同一个 Embedding 表中索引
        self.offsets = np.array((0, *np.cumsum(field_dims)[:-1]), dtype=np.int64)
        nn.init.normal_(self.embedding.weight, 0, 0.01)

        # FM 一阶项
        self.linear = nn.Embedding(sum(field_dims), 1)

        # Deep 部分
        layers, prev = [], len(field_dims) * embed_dim
        for h in mlp_layers:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(prev + 1, 1)   # +1 为 FM 项

    def forward(self, x):
        """x: (batch, n_fields) 的类别索引。"""
        emb = self.embedding(x + torch.from_numpy(self.offsets).to(x.device))  # (B, F, D)
        # FM 二阶项：(sum e)^2 - sum(e^2) 的 0.5 倍
        sum_sq = emb.sum(dim=1) ** 2
        sq_sum = (emb ** 2).sum(dim=1)
        fm_second = 0.5 * (sum_sq - sq_sum).sum(dim=-1, keepdim=True)
        # 一阶项
        fm_first = self.linear(x + torch.from_numpy(self.offsets).to(x.device)).sum(dim=1)
        # Deep
        deep = self.mlp(emb.reshape(emb.size(0), -1))
        return self.out(torch.cat([fm_second + fm_first, deep], dim=-1)).squeeze(-1)


def build_deepfm_fields(data: RecSysData, candidates: dict, meta: list) -> tuple:
    """为 DeepFM 构造类别特征矩阵（仅用 ID 类特征，与 GBDT 形成对照）。

    字段：user_id, item_id, item_category, item_condition(分箱),
          price_bucket, user_activity_bucket, recall_source_count
    """
    items = data.items.set_index("item_id")
    cat = items["category_id"].to_dict()
    cond = items.get("condition_rank", {}).to_dict() if hasattr(items.get("condition_rank", {}), "to_dict") else {}
    price = items["price_clean"].to_dict()

    price_vals = np.array(list(price.values()))
    price_edges = np.quantile(price_vals, np.linspace(0, 1, 11))

    act = data.train.groupby("user_id").size().to_dict()
    act_vals = np.array(list(act.values()) + [0])
    act_edges = np.quantile(act_vals, np.linspace(0, 1, 6))

    def price_bucket(g):
        return int(np.searchsorted(price_edges[1:-1], price.get(g, 0)))

    def act_bucket(u):
        return int(np.searchsorted(act_edges[1:-1], act.get(u, 0)))

    rows = []
    for (u, g) in meta:
        rows.append([
            data.user2idx[u],
            data.item2idx[g],
            cat.get(g, 0),
            int(cond.get(g, 3)) if cond else 3,
            price_bucket(g),
            act_bucket(u),
        ])
    X = np.array(rows, dtype=np.int64)
    field_dims = [X[:, i].max() + 1 for i in range(X.shape[1])]
    return X, field_dims


def train_deepfm(X_tr, y_tr, g_tr, X_val, y_val, g_val, field_dims,
                 epochs: int = 8, batch_size: int = 8192, lr: float = 1e-3) -> tuple:
    """训练 DeepFM（pointwise BCE，与排序任务对齐）。"""
    set_seed()
    model = DeepFM(
        field_dims,
        embed_dim=8,
        mlp_layers=(64, 32),
        dropout=0.2,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"    DeepFM 参数量: {n_params:,}, field_dims={field_dims}")

    # 标准化 y 到 0/1（BCE 需要）
    y_tr_f = (y_tr > 0).astype(np.float32)
    y_val_f = (y_val > 0).astype(np.float32)

    # 类别不平衡：正样本很少，用 pos_weight
    n_pos = y_tr_f.sum()
    n_neg = len(y_tr_f) - n_pos
    pos_weight = torch.tensor([max(n_neg / max(n_pos, 1), 1.0)], dtype=torch.float32)
    print(f"    正负样本比 1:{n_neg/max(n_pos,1):.1f}, pos_weight={pos_weight.item():.2f}")

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    Xt = torch.from_numpy(X_tr).long()
    yt = torch.from_numpy(y_tr_f)
    Xv = torch.from_numpy(X_val).long()
    yv = torch.from_numpy(y_val_f)

    n = len(Xt)
    best_auc, best_state = 0.0, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(n)
        tot = 0.0
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            xb, yb = Xt[idx], yt[idx]
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        # 验证 AUC
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(Xv)).numpy()
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(yv.numpy(), pv)
        print(f"    DeepFM epoch {ep+1}/{epochs}, loss={tot/max(n//batch_size,1):.4f}, val_auc={auc:.4f}")
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    train_time = time.time() - t0
    if best_state:
        model.load_state_dict(best_state)
    return model, train_time, n_params, best_auc


@torch.no_grad()
def deepfm_predict(model, X, meta, top_k: int = 100) -> dict:
    model.eval()
    scores = model(torch.from_numpy(X).long()).numpy()
    by_user = defaultdict(list)
    for (u, g), s in zip(meta, scores):
        by_user[u].append((g, float(s)))
    out = {}
    for u, lst in by_user.items():
        lst.sort(key=lambda t: -t[1])
        out[u] = [g for g, _ in lst[:top_k]]
    return out


def main() -> None:
    print("=" * 74)
    print("深度学习进阶模块：NCF 与 DeepFM（CPU 训练）")
    print("=" * 74)
    print("算力说明：Intel Arc B580 无 CUDA，全部 CPU 训练，模型规模受控")

    data = RecSysData()
    print(f"\n{data.summary()}")

    from evaluation.recsys_metrics import evaluate_recommendations
    import pickle

    # ============ NCF（召回层对比）============
    print("\n" + "=" * 74)
    print("[1] NCF —— 召回层深度模型（对比 BPR-MF）")
    print("=" * 74)
    ncf_model, t_ncf, p_ncf = train_ncf(data)
    ncf_rec = ncf_recommend(ncf_model, data)
    print(f"    训练耗时 {t_ncf:.1f}s")

    # 召回层评估
    def recall_metric(rec_dict, gt):
        hits, total = 0, 0
        for u, g in gt.items():
            total += len(g)
            hits += len({x for x, _ in rec_dict.get(u, [])} & g)
        return round(hits / total, 4) if total else 0.0

    ncf_recall = recall_metric(ncf_rec, data.ground_truth)
    print(f"    NCF 召回率: {ncf_recall}")

    # 与 BPR 对比
    with open(RECSYS_DIR / "recall_results.pkl", "rb") as f:
        rc = pickle.load(f)
    bpr_recall = recall_metric(rc["bpr"], data.ground_truth)
    print(f"    BPR 召回率: {bpr_recall}（对比）")

    # ============ DeepFM（排序层对比）============
    print("\n" + "=" * 74)
    print("[2] DeepFM —— 排序层深度模型（对比 LightGBM Ranker）")
    print("=" * 74)

    ranker_files = sorted(RECSYS_DIR.glob("ranker_preds_*.pkl"))
    if not ranker_files:
        raise FileNotFoundError(f"未找到 ranker_preds_*.pkl，请先运行 ranker.py")
    with open(ranker_files[-1], "rb") as f:
        rp = pickle.load(f)
    val_users = rp["val_users"]
    gt_val = rp["gt_val"]
    meta_all = rp["meta_all"]
    all_cands = rp["candidates"]
    val_idx = rp["val_idx"]

    # 为验证集构造 DeepFM 特征
    meta_val = [meta_all[i] for i in val_idx]
    X_val_ids, field_dims = build_deepfm_fields(data, all_cands, meta_val)
    y_val = np.array([1 if g in gt_val.get(u, set()) else 0 for u, g in meta_val], dtype=np.int32)
    print(f"    验证集 {X_val_ids.shape}, 字段数 {len(field_dims)}")

    # 训练集：用训练用户构造同样的 ID 特征
    val_user_set = set(val_users)
    tr_meta = [m for m in meta_all if m[0] not in val_user_set]
    X_tr_ids, fd_tr = build_deepfm_fields(data, all_cands, tr_meta)
    # 对齐 field_dims
    fd = [max(a, b) for a, b in zip(field_dims, fd_tr)]
    y_tr = np.array([1 if g in data.ground_truth.get(u, set()) else 0 for u, g in tr_meta], dtype=np.int32)
    print(f"    训练集 {X_tr_ids.shape}, 正样本 {y_tr.sum():,} ({y_tr.mean()*100:.2f}%)")

    g_tr = []
    cur, cnt = tr_meta[0][0], 0
    for u, _ in tr_meta:
        if u == cur:
            cnt += 1
        else:
            g_tr.append(cnt); cur, cnt = u, 1
    g_tr.append(cnt)

    g_val = []
    cur, cnt = meta_val[0][0], 0
    for u, _ in meta_val:
        if u == cur:
            cnt += 1
        else:
            g_val.append(cnt); cur, cnt = u, 1
    g_val.append(cnt)

    deepfm, t_dfm, p_dfm, best_auc = train_deepfm(
        X_tr_ids, y_tr, g_tr, X_val_ids, y_val, g_val, fd)
    print(f"    训练耗时 {t_dfm:.1f}s, 最佳验证 AUC={best_auc:.4f}")

    dfm_pred = deepfm_predict(deepfm, X_val_ids, meta_val, top_k=100)
    res_dfm = evaluate_recommendations(dfm_pred, gt_val, (5, 10, 20))
    print(f"\n    DeepFM 排序: NDCG@10={res_dfm['NDCG@10']}, "
          f"Recall@10={res_dfm['Recall@10']}, HitRate@10={res_dfm['HitRate@10']}")

    # ============ 汇总 ============
    print("\n" + "=" * 74)
    print("深度学习 vs 传统方法 对比汇总")
    print("=" * 74)

    summary = {
        "召回层": {
            "BPR-MF（矩阵分解）": {"Recall": bpr_recall, "训练耗时s": None},
            "NCF（深度学习）": {"Recall": ncf_recall, "训练耗时s": round(t_ncf, 1),
                              "参数量": p_ncf},
        },
        "排序层": {
            "LightGBM Ranker": {"NDCG@10": 0.2072, "训练耗时s": 5.6},
            "DeepFM（深度学习）": {"NDCG@10": res_dfm["NDCG@10"],
                                "训练耗时s": round(t_dfm, 1), "参数量": p_dfm,
                                "val_auc": round(best_auc, 4)},
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # 保存
    version = datetime.now().strftime("%Y%m%d_%H%M%S")
    torch.save({"state_dict": ncf_model.state_dict(),
                "n_users": data.n_users, "n_items": data.n_items},
               RECSYS_DIR / f"ncf_{version}.pt")
    torch.save({"state_dict": deepfm.state_dict(), "field_dims": fd},
               RECSYS_DIR / f"deepfm_{version}.pt")
    with open(RECSYS_DIR / f"deep_models_report_{version}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n深度学习模型已保存至 {RECSYS_DIR} (版本 {version})")


if __name__ == "__main__":
    main()

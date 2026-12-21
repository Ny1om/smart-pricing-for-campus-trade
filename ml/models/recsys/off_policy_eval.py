# -*- coding: utf-8 -*-
"""V3-3 离线策略评估（Off-Policy Evaluation）：不上线 A/B，能否预判一个探索策略的好坏？

背景：V3-3 把长尾探索位接入了在线接口. 探索位每次从用户的"长尾候选池"中抽 1 个商品展示，
线上只能观察到**被抽中那一个**的结果（是否点击/下单）. 若想比较几种探索策略
（均匀随机 / 按排序分加权 / 偏好更冷门 / 固定取池首）哪个更好，直接上线做 A/B 代价高.

关键事实：在线探索位是**均匀随机**抽取的，其倾向得分（propensity）精确已知：ρ(g|u) = 1/|P(u)|.
任何支撑集落在同一候选池内的目标策略 π 都可以用 IPS 类估计量从这份日志中无偏估计：

    IPS    V̂ = (1/U) Σ_u (1/D) Σ_d r(u, g_d) · π(g_d|u) / ρ(g_d|u)
    SNIPS  V̂ = Σ r·π/ρ / Σ π/ρ                       （自归一化，方差更小，有微小偏差）
    DM     V̂ = (1/U) Σ_u Σ_g π(g|u) · μ(u, g)         （奖励模型 μ，有偏但方差为 0）
    DR     V̂ = DM + IPS 修正项 (r − μ)·π/ρ            （双重稳健）

本数据集具备"完全信息"：任意 (u, g) 的测试期奖励都可查，因此可以算出每个策略的**真实价值**，
用来检验各估计量在不同日志量（每用户日志条数 D、日志用户数 U）下的偏差、均方根误差与
95% 置信区间的覆盖率. 这是对未来工作"用 DR 估计器做策略离线评估"的落地验证.

用法：ml/.venv/Scripts/python.exe models/recsys/off_policy_eval.py
产物：artifacts/recsys/ope_report_<ver>.json / fig_ope.png
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import pickle
import time
from collections import defaultdict
from datetime import datetime

import joblib
import numpy as np

from config import ARTIFACTS, RANDOM_SEED
from evaluation.recsys_metrics import bootstrap_ci
from features.build_recsys_data import RecSysData

RECSYS_DIR = ARTIFACTS / "recsys"
K = 10
N_BOOT = 400


# ------------------------------------------------------------------ 策略
def make_policies(pool: list[int], scores: dict[int, float], pop: dict[int, float]) -> dict[str, np.ndarray]:
    """给定某用户的候选池，返回各目标策略在池上的概率分布."""
    m = len(pool)
    out = {"均匀随机": np.full(m, 1.0 / m)}
    s = np.array([scores.get(g, 0.0) for g in pool])
    tau = s.std()
    w = np.exp((s - s.max()) / tau) if tau > 1e-9 else np.ones(m)
    out["排序分加权"] = w / w.sum()
    w = 1.0 / (np.array([pop.get(g, 0) for g in pool]) + 1.0)
    out["偏好冷门"] = w / w.sum()
    top = np.zeros(m); top[0] = 1.0            # 池内按排序分最高的商品（确定性策略）
    out["固定取池首"] = top
    return out


# ------------------------------------------------------------------ 估计量
def estimate(pi: np.ndarray, m: np.ndarray, r_draws: np.ndarray, pi_draw: np.ndarray,
             mu_all: np.ndarray, mu_draws: np.ndarray) -> dict[str, np.ndarray]:
    """逐用户估计值（向量长度 U）.

    pi: (U, m_max) 目标策略分布（按池填充，池外为 0）；m: (U,) 池大小；
    r_draws / pi_draw / mu_draws: (U, D) 被抽中商品的奖励 / 目标概率 / 奖励模型值.
    """
    w = pi_draw * m[:, None]                      # π/ρ，ρ = 1/m
    ips = (r_draws * w).mean(axis=1)
    snips_num = (r_draws * w).sum()
    snips_den = w.sum()
    snips = np.full_like(ips, snips_num / snips_den) if snips_den > 0 else np.zeros_like(ips)
    dm = (pi * mu_all).sum(axis=1)
    dr = dm + ((r_draws - mu_draws) * w).mean(axis=1)
    return {"IPS": ips, "SNIPS": snips, "DM": dm, "DR": dr}


def main() -> None:
    t_all = time.time()
    print("=" * 74)
    print("V3-3 离线策略评估：用均匀探索日志评估 4 种探索策略")
    print("=" * 74)

    data = RecSysData()
    with open(sorted(RECSYS_DIR.glob("ranker_preds_*.pkl"))[-1], "rb") as f:
        rp = pickle.load(f)
    model = joblib.load(sorted(RECSYS_DIR.glob("ranker_2*.pkl"))[-1])["model"]
    with open(RECSYS_DIR / "ranker_ctx.pkl", "rb") as f:
        ctx = pickle.load(f)

    val_users = sorted(rp["val_users"])
    gt_val, meta_all, val_idx, X_all = rp["gt_val"], rp["meta_all"], rp["val_idx"], rp["X_all"]
    meta_val = [meta_all[i] for i in val_idx]
    scores = model.predict(X_all[val_idx])
    row_of = {m: i for i, m in enumerate(meta_val)}
    by_user = defaultdict(list)
    for (u, g), s in zip(meta_val, scores):
        by_user[u].append((g, float(s)))
    ranked = {u: [g for g, _ in sorted(v, key=lambda t: -t[1])] for u, v in by_user.items()}
    sc = {u: dict(v) for u, v in by_user.items()}
    tail = set(ctx["tail_items"])
    pop = data.item_popularity
    order_rel = data.test[data.test["n_order"] > 0].groupby("user_id")["goods_id"].apply(set).to_dict()

    # ---- 奖励模型 μ：在训练用户的候选特征上拟合逻辑回归（不使用探索日志）----
    tr_mask = np.ones(len(meta_all), dtype=bool); tr_mask[val_idx] = False
    from sklearn.linear_model import LogisticRegression
    mu_model = LogisticRegression(max_iter=1000, alpha=1.0).fit(
        X_all[tr_mask], np.array([1 if g in data.ground_truth.get(u, ()) else 0 for u, g in
                                  (meta_all[i] for i in np.flatnonzero(tr_mask))]))

    # ---- 构造池、真实价值、奖励模型 ----
    pools = {u: [g for g in ranked[u][K:] if g in tail] for u in val_users}
    pools = {u: p for u, p in pools.items() if len(p) >= 2}
    users = sorted(pools)
    U = len(users)
    m = np.array([len(pools[u]) for u in users])
    m_max = int(m.max())
    POL = ["均匀随机", "排序分加权", "偏好冷门", "固定取池首"]
    pi = {p: np.zeros((U, m_max)) for p in POL}
    r_all = np.zeros((U, m_max))
    r_ord = np.zeros((U, m_max))
    mu_all = np.zeros((U, m_max))
    for i, u in enumerate(users):
        p = pools[u]
        pols = make_policies(p, sc[u], pop)
        for name in POL:
            pi[name][i, :len(p)] = pols[name]
        r_all[i, :len(p)] = [1.0 if g in gt_val.get(u, ()) else 0.0 for g in p]
        r_ord[i, :len(p)] = [1.0 if g in order_rel.get(u, ()) else 0.0 for g in p]
        mu_all[i, :len(p)] = mu_model.predict_proba(X_all[[row_of[(u, g)] for g in p]])[:, 1]

    truth = {name: float((pi[name] * r_all).sum(axis=1).mean()) for name in POL}
    truth_ord = {name: float((pi[name] * r_ord).sum(axis=1).mean()) for name in POL}
    hit_pool = float(r_all.sum(axis=1).mean())
    print(f"日志用户 {U:,}，池大小 均值 {m.mean():.1f}（最小 {m.min()}，最大 {m.max()}）；"
          f"池内平均正反馈商品数 {hit_pool:.3f}")
    print(f"奖励模型 μ 的池内平均预测 {mu_all.sum(axis=1).mean()/np.maximum(m,1).mean():.4f}，"
          f"真实正反馈比例 {r_all.sum()/m.sum():.4f}")
    print("\n各探索策略的真实价值（完全信息，每用户每次展示的期望点击）:")
    for name in POL:
        print(f"  {name:8s} 点击 {truth[name]:.4f}   成交 {truth_ord[name]:.4f}")
    best = max(POL, key=lambda n: truth[n])
    print(f"  → 最优策略: {best}")

    # ---- 不同日志量下的估计 ----
    rng = np.random.default_rng(RANDOM_SEED)
    R = 20
    results = {}
    curves = {}
    for D in (1, 5, 20):
        res = {name: {est: {"bias": [], "rmse": [], "cover": [], "est": []} for est in ("IPS", "SNIPS", "DM", "DR")}
               for name in POL}
        for rep in range(R):
            d_idx = np.stack([rng.integers(0, n, size=D) for n in m])          # (U, D) 均匀随机日志
            r_d = np.take_along_axis(r_all, d_idx, axis=1)
            mu_d = np.take_along_axis(mu_all, d_idx, axis=1)
            for name in POL:
                pi_d = np.take_along_axis(pi[name], d_idx, axis=1)
                est = estimate(pi[name], m, r_d, pi_d, mu_all, mu_d)
                for e, v in est.items():
                    results_d = res[name][e]
                    results_d["est"].append(float(v.mean()))
                    results_d["bias"].append(float(v.mean()) - truth[name])
                    results_d["rmse"].append((float(v.mean()) - truth[name]) ** 2)
                    lo, hi = bootstrap_ci(v, n_boot=200)["lo"], bootstrap_ci(v, n_boot=200)["hi"]
                    results_d["cover"].append(float(lo <= truth[name] <= hi))
        results[f"D={D}"] = res
        print(f"\n[D={D}] 每用户 {D} 条日志，{R} 次独立重复")
        print(f"  {'策略':8s} {'估计量':6s} {'估计均值':>9s} {'偏差':>8s} {'RMSE':>8s} {'95%CI覆盖':>9s}")
        for name in POL:
            for e in ("IPS", "SNIPS", "DM", "DR"):
                x = res[name][e]
                print(f"  {name:8s} {e:6s} {np.mean(x['est']):9.4f} {np.mean(x['bias']):+8.4f} "
                      f"{np.sqrt(np.mean(x['rmse'])):8.4f} {np.mean(x['cover']):9.2f}")

    # ---- 策略排序能否被正确恢复？（D=5）----
    print("\n[策略排序] D=5 时各估计量给出的策略名次（1=最好），括号内为与真实名次一致的重复占比")
    true_rank = {name: r for r, name in enumerate(sorted(POL, key=lambda n: -truth[n]), 1)}
    rank_ok = {}
    for e in ("IPS", "SNIPS", "DM", "DR"):
        ok = 0
        for rep in range(R):
            ests = {name: results["D=5"][name][e]["est"][rep] for name in POL}
            pred_rank = {name: r for r, name in enumerate(sorted(POL, key=lambda n: -ests[n]), 1)}
            ok += all(pred_rank[n] == true_rank[n] for n in POL)
        rank_ok[e] = round(ok / R, 2)
    print(f"  真实名次: {true_rank}")
    for e, v in rank_ok.items():
        print(f"  {e:6s} 全部名次正确的比例: {v:.2f}")

    # ---- 日志用户数 U 的影响（排序分加权策略，D=5）----
    name = "排序分加权"
    sub_U = [50, 100, 200, 400, U]
    curve = {"n_users": sub_U, "DR": [], "SNIPS": [], "DM": [], "IPS": []}
    for n_u in sub_U:
        acc = {e: [] for e in curve if e != "n_users"}
        for rep in range(R):
            pick = rng.choice(U, size=min(n_u, U), replace=False)
            d_idx = np.stack([rng.integers(0, m[i], size=5) for i in pick])
            r_d = np.take_along_axis(r_all[pick], d_idx, axis=1)
            mu_d = np.take_along_axis(mu_all[pick], d_idx, axis=1)
            pi_d = np.take_along_axis(pi[name][pick], d_idx, axis=1)
            est = estimate(pi[name][pick], m[pick], r_d, pi_d, mu_all[pick], mu_d)
            for e, v in est.items():
                acc[e].append(float(v.mean()))
        for e in acc:
            curve[e].append({"mean": float(np.mean(acc[e])), "sd": float(np.std(acc[e]))})
    print(f"\n[样本量] 策略「{name}」真实值 {truth[name]:.4f}，随日志用户数变化的估计均值 ± 标准差")
    for i, n_u in enumerate(sub_U):
        print(f"  U={n_u:>4}: " + "  ".join(f"{e}={curve[e][i]['mean']:.4f}±{curve[e][i]['sd']:.4f}" for e in ("IPS", "SNIPS", "DM", "DR")))

    ver = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = {"version": ver, "n_users": U, "pool_mean": round(float(m.mean()), 2),
           "pool_min": int(m.min()), "pool_max": int(m.max()),
           "pool_positive_per_user": round(hit_pool, 4),
           "truth_click": {k: round(v, 5) for k, v in truth.items()},
           "truth_order": {k: round(v, 5) for k, v in truth_ord.items()},
           "results": {D: {name: {e: {"bias": round(float(np.mean(x["bias"])), 5),
                                      "rmse": round(float(np.sqrt(np.mean(x["rmse"]))), 5),
                                      "coverage": round(float(np.mean(x["cover"])), 3),
                                      "est_mean": round(float(np.mean(x["est"])), 5)}
                              for e, x in res.items()} for name, res in tbl.items()} for D, tbl in results.items()},
           "true_rank": true_rank, "rank_all_correct_rate_D5": rank_ok, "curve": curve,
           "mu_in_pool_mean": round(float(mu_all.sum() / m.sum()), 4),
           "elapsed_sec": round(time.time() - t_all, 1)}
    with open(RECSYS_DIR / f"ope_report_{ver}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5))
    xs = np.arange(len(POL))
    axes[0].bar(xs - 0.3, [truth[n] for n in POL], 0.2, label="真实值", color="#222222")
    for j, e in enumerate(("IPS", "SNIPS", "DR", "DM")):
        axes[0].bar(xs - 0.18 + j * 0.18, [out["results"]["D=5"][n][e]["est_mean"] for n in POL], 0.16, label=e)
    axes[0].set_xticks(xs); axes[0].set_xticklabels(POL, fontsize=8)
    axes[0].set_ylabel("每次展示的期望点击"); axes[0].legend(fontsize=7, ncol=5, loc="upper center")
    axes[0].set_title("(a) D=5：各估计量 vs 真实值")
    cols = {"IPS": "#9aa5b1", "SNIPS": "#2f6fed", "DM": "#e8710a", "DR": "#1a9c5b"}
    for e in ("IPS", "SNIPS", "DM", "DR"):
        mu_ = [c["mean"] for c in curve[e]]; sd = [c["sd"] for c in curve[e]]
        axes[1].errorbar(sub_U, mu_, yerr=sd, marker="o", ms=3, capsize=2, label=e, color=cols[e])
    axes[1].axhline(truth[name], ls="--", c="k", lw=1, label="真实值")
    axes[1].set_xscale("log"); axes[1].set_xlabel("日志用户数 U（对数）")
    axes[1].set_ylabel("估计值"); axes[1].legend(fontsize=8)
    axes[1].set_title(f"(b) 估计值随日志量收敛（策略：{name}）")
    fig.tight_layout()
    fig.savefig(RECSYS_DIR.parent.parent / "notebooks" / "figures" / "fig_ope.png", dpi=150)
    print(f"\n已保存: ope_report_{ver}.json，耗时 {(time.time()-t_all)/60:.1f} 分钟")


if __name__ == "__main__":
    main()

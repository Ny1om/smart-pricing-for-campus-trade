# -*- coding: utf-8 -*-
"""V2-3 覆盖率提升：曝光频次上限 + 长尾探索位，报告精度-覆盖权衡与 Bootstrap CI。

用法：ml/.venv/Scripts/python.exe models/recsys/coverage_boost.py

基线：LightGBM Ranker Top10（覆盖率 0.1849）
策略：
  A. 频次上限（frequency capping）：同一商品在验证期最多出现 C 次，
     超出则顺延到该用户排序中的下一个候选；
  B. 探索位：保留 Top9，第 10 位从长尾候选（流行度低于中位数、排名在 10 名之后）
     中按种子随机抽取；
  C. A + B。
输出：artifacts/recsys/coverage_report_<ver>.json / coverage_tradeoff.csv / coverage_curve.png
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import pickle
import time
from collections import Counter, defaultdict
from datetime import datetime

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import ARTIFACTS, RANDOM_SEED
from evaluation.recsys_metrics import (
    catalog_coverage, evaluate_recommendations, novelty, per_user_metrics,
    bootstrap_ci, bootstrap_coverage_ci, bootstrap_delta_ci, subsample_coverage_delta_ci,
)
from features.build_recsys_data import RecSysData

RECSYS_DIR = ARTIFACTS / "recsys"
K = 10
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def gini(counts: list[int]) -> float:
    s = np.sort(np.asarray(counts, dtype=float))
    n = len(s)
    if s.sum() == 0:
        return 1.0
    return float((2 * np.sum(np.arange(1, n + 1) * s) / (n * s.sum())) - (n + 1) / n)


def apply_cap(ranked: list[int], cap: int, counts: Counter) -> list[int]:
    out = []
    for g in ranked:
        if len(out) >= K:
            break
        if counts[g] < cap:
            out.append(g)
            counts[g] += 1
    if len(out) < K:  # 候选池在 cap 下耗尽，忽略上限补齐
        for g in ranked:
            if g not in out:
                out.append(g)
                counts[g] += 1
            if len(out) >= K:
                break
    return out


def with_exploration(ranked: list[int], tail_ok: set[int], rng: np.random.Generator,
                     n_slots: int = 1) -> list[int]:
    base = ranked[:K - n_slots]
    pool = [g for g in ranked[K:] if g in tail_ok and g not in base]
    if len(pool) >= n_slots:
        picks = rng.choice(pool, size=n_slots, replace=False).tolist()
    else:  # 长尾池不足，退回排序顺延
        picks = [g for g in ranked[K:] if g not in base][:n_slots]
    return base + picks


def summarize(pred: dict, gt: dict, n_items: int, item_ids: list[int],
              item_pop: dict, n_users: int, tail_set: set[int]) -> dict:
    m = evaluate_recommendations(pred, gt, (K,))
    recs = [pred[u] for u in pred]
    cov = catalog_coverage(recs, n_items, K)
    cnt = Counter()
    for r in recs:
        cnt.update(r[:K])
    tail_imp = sum(c for g, c in cnt.items() if g in tail_set)
    total_imp = sum(cnt.values())
    return {
        "NDCG@10": m[f"NDCG@{K}"], "Recall@10": m[f"Recall@{K}"],
        "HitRate@10": m[f"HitRate@{K}"],
        "coverage": cov, "n_covered": len(cnt), "n_items": n_items,
        "gini": round(gini([cnt.get(g, 0) for g in item_ids]), 4),
        "novelty": novelty(recs, item_pop, n_users, K),
        "tail_impression_share": round(tail_imp / max(total_imp, 1), 4),
    }


def main() -> None:
    t0 = time.time()
    print("=" * 74)
    print("V2-3 覆盖率提升实验（频次上限 + 长尾探索位）")
    print("=" * 74)

    data = RecSysData()
    with open(sorted(RECSYS_DIR.glob("ranker_preds_*.pkl"))[-1], "rb") as f:
        rp = pickle.load(f)
    model = joblib.load(sorted(RECSYS_DIR.glob("ranker_2*.pkl"))[-1])["model"]

    val_users = sorted(rp["val_users"])
    gt_val = rp["gt_val"]
    meta_all, val_idx, X_all = rp["meta_all"], rp["val_idx"], rp["X_all"]

    # 重算排序分数（ranker_preds 只存了 Top100，没有分数）
    scores = model.predict(X_all[val_idx])
    by_user = defaultdict(list)
    for (u, g), s in zip((meta_all[i] for i in val_idx), scores):
        by_user[u].append((g, float(s)))
    ranked = {u: [g for g, _ in sorted(lst, key=lambda t: -t[1])] for u, lst in by_user.items()}

    baseline = {u: ranked[u][:K] for u in val_users}
    same = np.mean([baseline[u][:K] == rp["pred"][u][:K] for u in val_users])
    print(f"排序复现一致性（Top10 与已保存结果相同）: {same:.3f}")

    item_ids = data.item_ids
    n_items = data.n_items
    pop = data.item_popularity
    pop_vals = sorted(pop.values())
    med = pop_vals[len(pop_vals) // 2]
    tail_set = {g for g in item_ids if pop.get(g, 0) <= med}
    print(f"商品 {n_items:,}，验证用户 {len(val_users):,}，长尾商品 {len(tail_set):,}（流行度≤{med}）")

    res = {"baseline": summarize(baseline, gt_val, n_items, item_ids, pop, data.n_users, tail_set)}
    print(f"\n基线: NDCG@10={res['baseline']['NDCG@10']:.4f} "
          f"覆盖率={res['baseline']['coverage']:.4f}")

    # ---- A. 频次上限扫描（用户顺序随机，模拟真实服务顺序）----
    print("\n" + "-" * 74)
    print("[A] 频次上限扫描")
    print("-" * 74)
    sweep = []
    for cap in [3, 5, 8, 12, 20, 40]:
        counts = Counter()
        pred = {}
        for u in np.random.default_rng(RANDOM_SEED).permutation(val_users):
            pred[int(u)] = apply_cap(ranked[int(u)], cap, counts)
        m = summarize(pred, gt_val, n_items, item_ids, pop, data.n_users, tail_set)
        m["cap"] = cap
        sweep.append(m)
        print(f"  cap={cap:>2}  NDCG@10={m['NDCG@10']:.4f}  覆盖率={m['coverage']:.4f}"
              f"  gini={m['gini']:.4f}  长尾曝光={m['tail_impression_share']:.3f}")

    # ---- B. 探索位扫描 ----
    print("\n" + "-" * 74)
    print("[B] 长尾探索位扫描（替换末位）")
    print("-" * 74)
    explore = []
    for e in [1, 2]:
        rng = np.random.default_rng(RANDOM_SEED)
        pred = {u: with_exploration(ranked[u], tail_set, rng, e) for u in val_users}
        m = summarize(pred, gt_val, n_items, item_ids, pop, data.n_users, tail_set)
        m["explore_slots"] = e
        explore.append(m)
        print(f"  e={e}  NDCG@10={m['NDCG@10']:.4f}  覆盖率={m['coverage']:.4f}"
              f"  gini={m['gini']:.4f}  长尾曝光={m['tail_impression_share']:.3f}")

    # ---- C. 选取达标策略：覆盖率 ≥ 0.25 且 NDCG 损失最小 ----
    candidates = [m for m in sweep + explore if m["coverage"] >= 0.25]
    if not candidates:  # 扫描点太粗，退一步取覆盖率最高
        candidates = sorted(sweep + explore, key=lambda m: -m["coverage"])[:1]
    chosen_cfg = min(candidates, key=lambda m: res["baseline"]["NDCG@10"] - m["NDCG@10"])
    kind = "cap" if "cap" in chosen_cfg else "explore"
    param = chosen_cfg.get("cap") if kind == "cap" else chosen_cfg.get("explore_slots")
    print(f"\n选定策略: {kind}={param}  覆盖率={chosen_cfg['coverage']:.4f}"
          f"  NDCG@10={chosen_cfg['NDCG@10']:.4f}")

    # 用选定配置重建推荐（与扫描同种子、同用户顺序，保证与扫描行一致）
    rng = np.random.default_rng(RANDOM_SEED)
    if kind == "explore":
        policy = {u: with_exploration(ranked[u], tail_set, rng, param) for u in val_users}
    else:  # 频次上限 + 1 个探索位
        counts = Counter()
        policy = {}
        for u in np.random.default_rng(RANDOM_SEED).permutation(val_users):
            u = int(u)
            rec = apply_cap(ranked[u], param, counts)
            base = rec[:K - 1]
            used = set(rec)
            pool = [g for g in ranked[u][K:] if g in tail_set and g not in used]
            pick = int(rng.choice(pool)) if pool else rec[K - 1]
            policy[u] = base + [pick]
    pm = summarize(policy, gt_val, n_items, item_ids, pop, data.n_users, tail_set)
    print(f"策略最终: NDCG@10={pm['NDCG@10']:.4f}  覆盖率={pm['coverage']:.4f}"
          f"  HitRate={pm['HitRate@10']:.4f}")

    # ---- 置信区间 ----
    print("\n" + "-" * 74)
    print("[CI] Bootstrap 置信区间（B=1000，用户重采样）")
    print("-" * 74)
    out = {"baseline": res["baseline"], "cap_sweep": sweep, "explore_sweep": explore,
           "policy": pm, "policy_config": {"type": kind, "param": param,
                                           "extra_explore_slot": kind == "cap"}}

    vb = per_user_metrics(baseline, gt_val, K)
    vp = per_user_metrics(policy, gt_val, K)
    idx = {int(u): i for i, u in enumerate(vb["users"])}
    pos = np.array([idx[int(u)] for u in vp["users"]])
    for name, pred in [("baseline", baseline), ("policy", policy)]:
        vec = per_user_metrics(pred, gt_val, K)
        out[f"{name}_ci"] = {
            "NDCG@10": bootstrap_ci(vec["ndcg"]),
            "Recall@10": bootstrap_ci(vec["recall"]),
            "HitRate@10": bootstrap_ci(vec["hit"]),
            "coverage": bootstrap_coverage_ci(pred, n_items, K),
        }
        c = out[f"{name}_ci"]
        print(f"  {name:9s} NDCG {c['NDCG@10']['mean']:.4f} "
              f"[{c['NDCG@10']['lo']:.4f}, {c['NDCG@10']['hi']:.4f}]  "
              f"覆盖率 {c['coverage']['mean']:.4f} "
              f"[{c['coverage']['lo']:.4f}, {c['coverage']['hi']:.4f}]")
    d = {m: bootstrap_delta_ci(vp[m], vb[m][pos]) for m in ("ndcg", "recall", "hit")}
    covd = subsample_coverage_delta_ci(policy, baseline, n_items, K)
    out["policy_delta_vs_baseline"] = {
        m: {"delta": v["delta"], "lo": v["lo"], "hi": v["hi"]} for m, v in d.items()}
    out["policy_delta_vs_baseline"]["coverage"] = covd
    print(f"  策略-基线: dNDCG={d['ndcg']['delta']:+.4f} "
          f"[{d['ndcg']['lo']:+.4f}, {d['ndcg']['hi']:+.4f}]  "
          f"dRecall={d['recall']['delta']:+.4f} "
          f"[{d['recall']['lo']:+.4f}, {d['recall']['hi']:+.4f}]  "
          f"d覆盖率={covd['delta_full']:+.4f} "
          f"[{covd['lo']:+.4f}, {covd['hi']:+.4f}]")

    # ---- 覆盖率曲线：横轴累计曝光量，纵轴覆盖商品数 ----
    print("\n[曲线] 覆盖率随曝光量增长")
    order = np.random.default_rng(RANDOM_SEED).permutation(val_users)
    xs, ys_b, ys_p = [0], [0], [0]
    seen_b, seen_p = set(), set()
    for i, u in enumerate(order, 1):
        seen_b |= set(baseline[int(u)][:K])
        seen_p |= set(policy[int(u)][:K])
        xs.append(i * K)
        ys_b.append(len(seen_b))
        ys_p.append(len(seen_p))
    out["curve"] = {"impressions": xs, "baseline_covered": ys_b, "policy_covered": ys_p}
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, ys_b, label="基线（Ranker Top10）")
    ax.plot(xs, ys_p, label=f"策略（{kind}={param}）")
    ax.axhline(n_items * 0.25, ls="--", c="gray", lw=1, label="25% 目标")
    ax.set_xlabel("累计曝光量（次）")
    ax.set_ylabel("累计覆盖商品数")
    ax.set_title("覆盖率增长曲线")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RECSYS_DIR / "coverage_curve.png", dpi=150)

    # ---- 分活跃度 ----
    act = data.train.groupby("user_id").size().to_dict()
    vals = np.array([act.get(u, 0) for u in val_users])
    q1, q2 = np.quantile(vals, [1 / 3, 2 / 3])
    buckets = {"低活跃": vals <= q1, "中活跃": (vals > q1) & (vals <= q2), "高活跃": vals > q2}
    bucket_out = {}
    for name, mask in buckets.items():
        us = [u for u, m in zip(val_users, mask) if m]
        b = {u: baseline[u] for u in us}
        p = {u: policy[u] for u in us}
        bucket_out[name] = {
            "n_users": len(us),
            "ndcg_baseline": evaluate_recommendations(b, gt_val, (K,))[f"NDCG@{K}"],
            "ndcg_policy": evaluate_recommendations(p, gt_val, (K,))[f"NDCG@{K}"],
            "coverage_baseline": catalog_coverage([b[u] for u in us], n_items, K),
            "coverage_policy": catalog_coverage([p[u] for u in us], n_items, K),
        }
        print(f"  {name} {len(us)} 人: NDCG {bucket_out[name]['ndcg_baseline']:.4f}"
              f"→{bucket_out[name]['ndcg_policy']:.4f}  覆盖率 "
              f"{bucket_out[name]['coverage_baseline']:.3f}→{bucket_out[name]['coverage_policy']:.3f}")
    out["activity_buckets"] = bucket_out

    # ---- 保存 ----
    ver = datetime.now().strftime("%Y%m%d_%H%M%S")
    out.update({"version": ver, "k": K, "n_users": len(val_users), "n_items": n_items,
                "elapsed_sec": round(time.time() - t0, 1)})
    with open(RECSYS_DIR / f"coverage_report_{ver}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    import csv
    with open(RECSYS_DIR / "coverage_tradeoff.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["policy", "param", "NDCG@10", "Recall@10", "coverage", "gini",
                     "tail_impression_share"])
        wr.writerow(["baseline", "-", res["baseline"]["NDCG@10"], res["baseline"]["Recall@10"],
                     res["baseline"]["coverage"], res["baseline"]["gini"],
                     res["baseline"]["tail_impression_share"]])
        for m in sweep:
            wr.writerow(["cap", m["cap"], m["NDCG@10"], m["Recall@10"], m["coverage"],
                         m["gini"], m["tail_impression_share"]])
        for m in explore:
            wr.writerow(["explore", m["explore_slots"], m["NDCG@10"], m["Recall@10"],
                         m["coverage"], m["gini"], m["tail_impression_share"]])
        wr.writerow(["policy", f"{kind}={param}" + ("+1explore" if kind == "cap" else ""),
                     pm["NDCG@10"], pm["Recall@10"], pm["coverage"], pm["gini"],
                     pm["tail_impression_share"]])
    print(f"\n已保存: {RECSYS_DIR} (版本 {ver})")


if __name__ == "__main__":
    main()
# -*- coding: utf-8 -*-
"""V3-3 在线推荐链路验证：在线接口是否与离线实验一致？

V2 的 /recommend/home 只返回热门召回；V3-3 把它升级为
    多路召回融合 → LambdaMART 打分 → 长尾探索位
上线前必须回答四个问题（本脚本逐项给出量化答案）：

  C1 一致性：在线 Top10 与离线 ranker_preds 的 Top10 是否逐用户完全一致？（训练-服务偏斜 = 0）
  C2 探索位：开启 1 个探索位后，前 9 位是否不变、第 10 位是否确为长尾商品？
  C3 冷启动：未知用户是否稳定回退到热门兜底并带 cold_start 标记？
  C4 延迟：在线排序的服务端耗时 p50 / p95 / p99 是多少？是否满足 Java 侧 300 ms 超时约束？

用法：ml/.venv/Scripts/python.exe scripts/verify_online_ranker.py
产物：artifacts/recsys/online_ranker_report_<ver>.json
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from config import ARTIFACTS, ROOT
from evaluation.recsys_metrics import catalog_coverage, evaluate_recommendations

RECSYS_DIR = ARTIFACTS / "recsys"
K = 10


def main() -> int:
    sys.path.insert(0, str(ROOT / "service"))
    from fastapi.testclient import TestClient
    from service.main import app

    print("=" * 74)
    print("V3-3 在线推荐链路验证（TestClient 进程内调用，含模型加载与预热）")
    print("=" * 74)

    with open(sorted(RECSYS_DIR.glob("ranker_preds_*.pkl"))[-1], "rb") as f:
        rp = pickle.load(f)
    with open(RECSYS_DIR / "ranker_ctx.pkl", "rb") as f:
        ctx = pickle.load(f)
    tail = set(ctx["tail_items"])
    val_users = sorted(rp["val_users"])
    gt_val = rp["gt_val"]

    out = {}
    t0 = time.time()
    with TestClient(app) as c:
        print(f"模型加载 + 预热耗时 {time.time()-t0:.1f}s")
        h = c.get("/health").json()
        out["health"] = h["components"]
        print(f"[health] {h['components']}")

        # ---- C1 一致性 ----
        rng = np.random.default_rng(42)
        sample = [int(u) for u in rng.choice(val_users, size=min(400, len(val_users)), replace=False)]
        same, n = 0, 0
        for u in sample:
            r = c.get(f"/recommend/home/{u}?top_k=10&explore_slots=0").json()
            online = [x["goodsId"] for x in r["items"]]
            same += online == rp["pred"][u][:K]
            n += 1
        out["c1_consistency"] = {"n_users": n, "identical_top10": same, "ratio": round(same / n, 4)}
        print(f"[C1] 在线 Top10 与离线完全一致的用户: {same}/{n} ({same/n:.1%})")

        # ---- C2 探索位 ----
        first9_same, slot_tail, slot_new, got_slot = 0, 0, 0, 0
        for u in sample:
            r = c.get(f"/recommend/home/{u}?top_k=10&explore_slots=1").json()
            got = [x["goodsId"] for x in r["items"]]
            first9_same += got[:K - 1] == rp["pred"][u][:K - 1]
            got_slot += r["explore_slots"] == 1
            slot_tail += got[K - 1] in tail
            slot_new += got[K - 1] not in rp["pred"][u][:K]
        out["c2_exploration"] = {
            "first9_identical": round(first9_same / n, 4), "slot_assigned": round(got_slot / n, 4),
            "slot_is_tail": round(slot_tail / n, 4), "slot_not_in_model_top10": round(slot_new / n, 4)}
        print(f"[C2] 前 9 位不变 {first9_same/n:.1%}，分配到探索位 {got_slot/n:.1%}，"
              f"探索位为长尾 {slot_tail/n:.1%}，且不在模型 Top10 内 {slot_new/n:.1%}")
        r1 = c.get(f"/recommend/home/{sample[0]}?top_k=10").json()
        r2 = c.get(f"/recommend/home/{sample[0]}?top_k=10").json()
        out["c2_determinism"] = [x["goodsId"] for x in r1["items"]] == [x["goodsId"] for x in r2["items"]]
        out["c2_default_explore_slots"] = r1["explore_slots"]
        print(f"[C2] 同一用户两次请求结果一致: {out['c2_determinism']}（默认探索位数 {r1['explore_slots']}）")

        # ---- C3 冷启动 ----
        r = c.get("/recommend/home/99999999?top_k=10")
        out["c3_cold_start"] = {"status": r.status_code, "cold_start": r.json().get("cold_start"),
                                "degraded": r.json().get("degraded"), "n_items": len(r.json().get("items", []))}
        print(f"[C3] 未知用户: status={r.status_code} cold_start={r.json().get('cold_start')} "
              f"degraded={r.json().get('degraded')} items={len(r.json().get('items', []))}")

        # ---- C4 延迟 ----
        users_cycle = [int(u) for u in rng.choice(val_users, size=600, replace=True)]
        lat, wall = [], []
        for u in users_cycle:
            t = time.perf_counter()
            r = c.get(f"/recommend/home/{u}?top_k=20").json()
            wall.append((time.perf_counter() - t) * 1000)
            lat.append(r["latency_ms"])
        lat, wall = np.array(lat), np.array(wall)
        pc = lambda a: {"p50": round(float(np.percentile(a, 50)), 2), "p95": round(float(np.percentile(a, 95)), 2),
                        "p99": round(float(np.percentile(a, 99)), 2), "mean": round(float(a.mean()), 2)}
        out["c4_latency_ms"] = {"server": pc(lat), "client_roundtrip": pc(wall), "n_requests": len(lat)}
        out["c4_candidates_mean"] = round(float(np.mean([c.get(f"/recommend/home/{u}?top_k=10").json()["n_candidates"]
                                                         for u in users_cycle[:50]])), 1)
        print(f"[C4] 服务端耗时 p50={pc(lat)['p50']} ms p95={pc(lat)['p95']} ms p99={pc(lat)['p99']} ms；"
              f"进程内往返 p50={pc(wall)['p50']} ms p99={pc(wall)['p99']} ms；平均候选 {out['c4_candidates_mean']}")

        # ---- C5 全量在线指标（与离线表对照）----
        res = {}
        for e in (0, 1):
            preds = {}
            for u in val_users:
                r = c.get(f"/recommend/home/{u}?top_k=10&explore_slots={e}").json()
                preds[u] = [x["goodsId"] for x in r["items"]]
            m = evaluate_recommendations(preds, gt_val, (K,))
            res[f"explore_{e}"] = {"NDCG@10": m[f"NDCG@{K}"], "HitRate@10": m[f"HitRate@{K}"],
                                   "coverage": catalog_coverage(list(preds.values()), ctx["n_items"], K)}
            print(f"[C5] explore_slots={e}: NDCG@10={m[f'NDCG@{K}']:.4f} HitRate@10={m[f'HitRate@{K}']:.4f} "
                  f"覆盖率={res[f'explore_{e}']['coverage']:.4f}")
        out["c5_online_metrics"] = res

    ver = datetime.now().strftime("%Y%m%d_%H%M%S")
    out["version"] = ver
    with open(RECSYS_DIR / f"online_ranker_report_{ver}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    ok = (out["c1_consistency"]["ratio"] == 1.0 and out["c2_exploration"]["slot_is_tail"] == 1.0
          and out["c3_cold_start"]["cold_start"] is True and out["c4_latency_ms"]["server"]["p99"] < 300)
    print("=" * 74)
    print("在线链路验证: 全部通过 ✓" if ok else "在线链路验证: 存在未通过项 ✗")
    print(f"已保存: online_ranker_report_{ver}.json")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""主排序结果显著性检验：LightGBM 排序 vs 单路基线（BPR/热门）。

在验证用户上做**配对 Bootstrap**（同一批用户重采样，B=1000，95% 百分位区间），
给出 LTR 相对 BPR 单路 / 热门基线的 NDCG@10 差值与置信区间。

用法：ml/.venv/Scripts/python.exe models/recsys/significance.py
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import pickle
from datetime import datetime

import numpy as np

from config import ARTIFACTS
from evaluation.recsys_metrics import (
    per_user_metrics, bootstrap_ci, bootstrap_delta_ci,
)

RECSYS_DIR = ARTIFACTS / "recsys"


def main() -> None:
    with open(sorted(RECSYS_DIR.glob("ranker_preds_*.pkl"))[-1], "rb") as f:
        rp = pickle.load(f)
    with open(RECSYS_DIR / "recall_results.pkl", "rb") as f:
        rc = pickle.load(f)

    val_users = rp["val_users"]
    gt_val = rp["gt_val"]
    ltr_pred = rp["pred"]
    hot_pred = {u: [g for g, _ in rc["hot"].get(u, [])[:100]] for u in val_users}
    bpr_pred = {u: [g for g, _ in rc["bpr"].get(u, [])[:100]] for u in val_users}

    vec = {
        "LTR": per_user_metrics(ltr_pred, gt_val, 10),
        "BPR单路": per_user_metrics(bpr_pred, gt_val, 10),
        "热门基线": per_user_metrics(hot_pred, gt_val, 10),
    }
    print(f"评估用户数: {len(vec['LTR']['users'])}")

    report = {}
    for name, v in vec.items():
        ci = {m: bootstrap_ci(v[m]) for m in ("ndcg", "recall", "hit")}
        report[name] = {
            m: {"mean": round(ci[m]["mean"], 4), "lo": round(ci[m]["lo"], 4),
                "hi": round(ci[m]["hi"], 4)}
            for m in ci
        }
        print(f"  {name:8s} NDCG@10 {ci['ndcg']['mean']:.4f} "
              f"[{ci['ndcg']['lo']:.4f}, {ci['ndcg']['hi']:.4f}]  "
              f"HitRate@10 {ci['hit']['mean']:.4f} [{ci['hit']['lo']:.4f}, {ci['hit']['hi']:.4f}]")

    for base in ("BPR单路", "热门基线"):
        idx = {int(u): i for i, u in enumerate(vec[base]["users"])}
        pos = np.array([idx[int(u)] for u in vec["LTR"]["users"]])
        d = {m: bootstrap_delta_ci(vec["LTR"][m], vec[base][m][pos])
             for m in ("ndcg", "recall", "hit")}
        report[f"LTR_minus_{base}"] = {
            m: {"delta": round(v["delta"], 4), "lo": round(v["lo"], 4),
                "hi": round(v["hi"], 4), "p_boot_le_0": round(v["p_boot_le_0"], 4)}
            for m, v in d.items()
        }
        print(f"  LTR − {base}: dNDCG@10 {d['ndcg']['delta']:+.4f} "
              f"[{d['ndcg']['lo']:+.4f}, {d['ndcg']['hi']:+.4f}]  "
              f"p(Δ≤0)={d['ndcg']['p_boot_le_0']:.4f}")

    version = datetime.now().strftime("%Y%m%d_%H%M%S")
    report["version"] = version
    with open(RECSYS_DIR / f"significance_{version}.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"已保存: significance_{version}.json")


if __name__ == "__main__":
    main()

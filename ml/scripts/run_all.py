# -*- coding: utf-8 -*-
"""
一键复现脚本

按阶段执行整个机器学习流水线，方便助教/评委验证复现。

用法：
    python run_all.py                # 执行全部阶段
    python run_all.py --stage data   # 仅数据生成
    python run_all.py --stage train  # 仅模型训练
    python run_all.py --stage score  # 仅离线打分与落库
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import subprocess
import sys
import time
from pathlib import Path

from config import ROOT

GEN = ROOT / "generators"
FEAT = ROOT / "features"
MODELS = ROOT / "models"
EVAL = ROOT / "evaluation"
SCRIPTS = ROOT / "scripts"


def run(script: Path, args: list[str] | None = None, desc: str = "") -> bool:
    print(f"\n{'='*74}")
    print(f"▶ {desc or script.name}")
    print(f"{'='*74}")
    t0 = time.time()
    cmd = [sys.executable, str(script)] + (args or [])
    r = subprocess.run(cmd, cwd=str(script.parent))
    dt = time.time() - t0
    if r.returncode != 0:
        print(f"✗ 失败（退出码 {r.returncode}，耗时 {dt:.1f}s）")
        return False
    print(f"✓ 完成（耗时 {dt:.1f}s）")
    return True


STAGES = {
    "data": [
        (GEN / "generate_items.py", None, "L1 商品池生成"),
        (GEN / "generate_price.py", None, "L2 价格标签生成（折旧模型）"),
        (GEN / "generate_behaviors.py", None, "L3 用户行为模拟（含位置偏差）"),
        (FEAT / "clean_data.py", None, "数据清洗"),
        (FEAT / "build_pricing_features.py", None, "定价特征工程"),
        (FEAT / "build_recsys_data.py", None, "推荐数据集构建"),
    ],
    "validate": [
        (EVAL / "validate_data.py", None, "数据合理性验证（防质疑实验）"),
    ],
    "train": [
        (MODELS / "pricing" / "train_pricing.py", None, "定价模型训练"),
        (MODELS / "pricing" / "compare_intervals.py", None, "区间预测方法对比"),
        (MODELS / "pricing" / "explain_pricing.py", None, "SHAP 可解释性分析"),
        (MODELS / "recsys" / "recall.py", None, "召回层训练与评估"),
        (MODELS / "recsys" / "ranker.py", None, "排序层 LightGBM Ranker"),
        (MODELS / "recsys" / "deep_models.py", None, "深度学习 NCF/DeepFM"),
        (MODELS / "recsys" / "debias.py", None, "位置偏差校正（IPS/DR）"),
        (EVAL / "ablation.py", None, "消融实验"),
    ],
    # 诊断与验证（第二轮迭代新增）：无需重训，快速自检
    "diagnose": [
        (EVAL / "verify_skew.py", None, "训练-服务特征一致性验证"),
        (EVAL / "diagnose_coverage.py", None, "推荐覆盖率诊断"),
        (EVAL / "diagnose_longtail.py", None, "长尾曝光根因分析"),
        (MODELS / "recsys" / "rerank_mmr.py", None, "多样性重排（MMR）实验"),
    ],
    "score": [
        (SCRIPTS / "score_and_export.py", None, "离线打分与导出"),
        (SCRIPTS / "import_seed_data.py", None, "业务种子数据导入"),
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "data", "validate", "train", "diagnose", "score"])
    ap.add_argument("--db-password", default="", help="MySQL 密码（score 阶段需要）")
    args = ap.parse_args()

    print("=" * 74)
    print("校园二手智能定价与推荐 — 一键复现流水线")
    print("=" * 74)
    print(f"Python: {sys.version.split()[0]}")
    print(f"工作目录: {ROOT}")

    if args.stage == "all":
        # 默认不含 diagnose（MMR 较慢），需要时单独跑 --stage diagnose
        stages = ["data", "validate", "train", "score"]
    else:
        stages = [args.stage]

    failed = []
    t_all = time.time()

    for st in stages:
        print(f"\n\n{'#'*74}")
        print(f"# 阶段: {st}")
        print(f"{'#'*74}")
        for script, sargs, desc in STAGES[st]:
            extra = list(sargs or [])
            if st == "score" and args.db_password:
                extra += ["--password", args.db_password]
            if not run(script, extra, desc):
                failed.append(desc)

    total = time.time() - t_all
    print(f"\n\n{'='*74}")
    print(f"流水线结束，总耗时 {total/60:.1f} 分钟")
    if failed:
        print(f"失败 {len(failed)} 项：")
        for f in failed:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("全部阶段成功完成 ✓")


if __name__ == "__main__":
    main()

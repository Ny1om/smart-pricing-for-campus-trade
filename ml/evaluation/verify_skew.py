# -*- coding: utf-8 -*-
"""
训练-服务一致性验证（Training-Serving Skew Test）

背景：定价模型训练时使用 363 维特征（数值+类别 one-hot+TF-IDF）。
早期在线推理无法复现这套特征，只能补零，导致离线/在线不一致。

本脚本验证修复效果：
  取训练集中的真实商品，分别用
    (A) 训练时的 prepare_dataset 流程
    (B) 在线推理的 build_price_features 流程
  构造特征并预测，比较两者差异。

判定标准：
  - 特征向量最大绝对误差应接近 0
  - 预测值差异应 < 1%
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ML_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_ROOT))
sys.path.insert(0, str(ML_ROOT / "generators"))

from config import ARTIFACTS, DATA_PROCESSED  # noqa: E402
from features.build_pricing_features import prepare_dataset  # noqa: E402

PRICING_DIR = ARTIFACTS / "pricing"


def main() -> None:
    print("=" * 74)
    print("训练-服务一致性验证")
    print("=" * 74)

    import joblib
    from service.main import STATE, load_models, build_price_features, PriceRequest

    # 载入服务侧模型与 schema
    STATE.update(load_models())
    errs = STATE.get("errors", [])
    print(f"\n服务侧加载错误: {errs if errs else '无'}")
    print(f"feature_schema: {'已加载' if STATE.get('feature_schema') else '缺失'}")
    print(f"tfidf_vectorizer: {'已加载' if STATE.get('tfidf_vectorizer') else '缺失'}")

    schema = STATE.get("feature_schema")
    if schema is None:
        print("\n[失败] feature_schema 缺失，无法验证。请先运行 build_pricing_features.py")
        return

    n_expected = schema["n_features"]
    print(f"训练特征维度: {n_expected}")

    # ---- 训练侧：取测试集样本 ----
    data = prepare_dataset(use_text=True)
    test_df = data["test_df"]
    X_train_side = data["X_test"]
    print(f"训练侧测试集: {X_train_side.shape}")

    # ---- 服务侧：用同样的原始字段构造特征 ----
    n_samples = 30
    idx = np.linspace(0, len(test_df) - 1, n_samples).astype(int)

    X_serve = []
    for i in idx:
        row = test_df.iloc[i]
        # 构造在线请求（模拟前端只传这些字段）
        req = PriceRequest(
            category_id=int(row["category_id"]),
            original_price=float(row["original_price"]),
            use_months=int(row["use_months"]),
            condition_rank=int(row["condition_rank"]),
            brand_known=int(row["brand_known"]),
            has_accessory=int(row["has_accessory"]),
            image_count=int(row["image_count"]),
            seller_credit=int(row["seller_credit"]),
            publish_month=int(row["publish_month"]),
            title=str(row["title"]) if pd.notna(row["title"]) else "",
            # 必须传描述：desc_len 是训练特征之一，缺失会导致 2~5% 的预测偏移
            description=str(row["description"]) if pd.notna(row["description"]) else "",
        )
        X_serve.append(build_price_features(req).ravel())
    X_serve = np.array(X_serve)

    print(f"服务侧构造: {X_serve.shape}")

    # ---- 比较 ----
    print("\n" + "-" * 74)
    print("特征向量对比")
    print("-" * 74)

    # 逐特征类型统计误差
    num_features = schema["numeric_features"]
    cat_cols = schema["categorical_columns"]
    n_num = len(num_features)
    n_cat = len(cat_cols)

    Xt = X_train_side[idx]

    seg = {
        "数值+派生": (0, n_num),
        "类别 one-hot": (n_num, n_num + n_cat),
        "文本 TF-IDF": (n_num + n_cat, n_expected),
    }
    for name, (a, b) in seg.items():
        diff = np.abs(Xt[:, a:b] - X_serve[:, a:b])
        print(f"  {name:<14} 维度[{a}:{b}]  最大误差={diff.max():.6f}  "
              f"平均误差={diff.mean():.6f}  非零差异占比={(diff>1e-6).mean()*100:.1f}%")

    overall = np.abs(Xt - X_serve)
    print(f"\n  整体最大绝对误差 = {overall.max():.6f}")

    # ---- 预测值比较 ----
    print("\n" + "-" * 74)
    print("预测值对比")
    print("-" * 74)
    cf = STATE["conformal"]
    model = cf["model"]

    p_train_side = np.expm1(model.predict(Xt))
    p_serve = np.expm1(model.predict(X_serve))

    rel = np.abs(p_train_side - p_serve) / np.maximum(p_train_side, 1e-6) * 100
    print(f"  训练侧预测均值 = {p_train_side.mean():.2f}")
    print(f"  服务侧预测均值 = {p_serve.mean():.2f}")
    print(f"  相对误差: 平均 {rel.mean():.4f}%  最大 {rel.max():.4f}%")

    print("\n" + "=" * 74)
    if overall.max() < 1e-6:
        print("结论：特征完全一致，训练-服务偏斜已消除 ✓")
    elif rel.max() < 1.0:
        print(f"结论：特征存在微小差异（最大 {overall.max():.6f}），"
              f"但预测相对误差 < 1%，可接受 ✓")
    else:
        print(f"结论：仍存在显著偏斜（最大预测误差 {rel.max():.2f}%），需排查 ✗")
    print("=" * 74)

    # 保存验证报告
    report = {
        "n_features": int(n_expected),
        "n_samples": int(n_samples),
        "max_abs_feature_diff": float(overall.max()),
        "max_rel_pred_diff_pct": float(rel.max()),
        "mean_rel_pred_diff_pct": float(rel.mean()),
        "skew_eliminated": bool(overall.max() < 1e-6 or rel.max() < 1.0),
        "schema_loaded": True,
        "vectorizer_loaded": STATE.get("tfidf_vectorizer") is not None,
    }
    out = PRICING_DIR / "skew_check.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n验证报告已保存 -> {out}")


if __name__ == "__main__":
    main()

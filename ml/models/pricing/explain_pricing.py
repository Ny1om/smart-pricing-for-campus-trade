# -*- coding: utf-8 -*-
"""
定价模型可解释性分析（模块 A 的 A3 功能）

产出：
  1. 全局特征重要性（SHAP + LightGBM 内置）
  2. SHAP 摘要图（哪些特征推高/拉低价格）
  3. 单样本解释（供前端"为什么是这个价"使用）
  4. 导出 SHAP 解释 JSON，供 price_suggestion.reason_json 落库

产品价值：卖家看到的不只是"建议价 120 元"，还有"因为成色九成新(+15)、
使用 6 个月(-8)、教材类保值性好(+5)"，显著提升可信度与可用性。
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from config import ARTIFACTS, NOTEBOOKS, RANDOM_SEED
from features.build_pricing_features import prepare_dataset, NUM_FEATURES, DERIVED_FEATURES

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120

PRICING_DIR = ARTIFACTS / "pricing"
FIG_DIR = NOTEBOOKS / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 人类可读的特征名映射
FEATURE_LABELS = {
    "original_price": "原价",
    "use_months": "已使用月数",
    "image_count": "图片数量",
    "seller_credit": "卖家信用分",
    "publish_month": "发布月份",
    "has_accessory": "配件完整",
    "title_len": "标题长度",
    "desc_len": "描述长度",
    "log_original_price": "原价(对数)",
    "price_ratio_in_cat": "相对品类价格水平",
    "monthly_depr_rate": "月折旧率代理",
    "cond_x_months": "成色×使用时长",
    "is_new": "是否全新",
    "brand_known": "品牌是否知名",
}


def label_of(name: str) -> str:
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    if name.startswith("tfidf_"):
        return "标题文本特征"
    # one-hot 列
    for prefix, cn in [("category_id_", "品类="), ("condition_rank_", "成色等级="),
                       ("item_tag_", "商品标签=")]:
        if name.startswith(prefix):
            return cn + name[len(prefix):]
    return name


def main() -> None:
    import lightgbm as lgb

    print("=" * 74)
    print("定价模型可解释性分析（SHAP）")
    print("=" * 74)

    data = prepare_dataset(use_text=True)
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]
    feat_names = data["feature_names"]

    # 训练主力模型（与 train_pricing 保持一致）
    # 注意：目标必须用 log1p 变换（价格长尾），预测时再用 expm1 还原。
    # 若此处误用原始尺度训练、又做 expm1 还原，会得到 inf/天文数字的预测值。
    params = {
        "objective": "regression_l1", "metric": "mae",
        "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 20,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
        "lambda_l2": 1.0, "verbose": -1, "seed": RANDOM_SEED, "num_threads": 6,
    }
    model = lgb.train(params, lgb.Dataset(X_train, label=np.log1p(y_train)), num_boost_round=900)

    def predict_price(X):
        """权威预测接口：对数域预测 -> 价格尺度还原。"""
        return np.maximum(np.expm1(model.predict(X)), 0.01)

    print(f"模型训练完成，特征数 {len(feat_names)}")

    # ---------------- 1. LightGBM 内置重要性 ----------------
    gain_imp = pd.DataFrame({
        "feature": feat_names,
        "gain": model.feature_importance("gain"),
        "split": model.feature_importance("split"),
    }).sort_values("gain", ascending=False)
    gain_imp["label"] = gain_imp["feature"].map(label_of)
    gain_imp.to_csv(PRICING_DIR / "feature_importance_gain.csv", index=False, encoding="utf-8-sig")
    print("\n【LightGBM Gain 重要性 Top 15】")
    print(gain_imp.head(15)[["label", "feature", "gain"]].to_string(index=False))

    # ---------------- 2. SHAP ----------------
    print("\n计算 SHAP 值（这可能需要一会儿）...")
    explainer = shap.TreeExplainer(model)
    # 用测试集计算（体现模型在未见数据上的行为）
    shap_values = explainer.shap_values(X_test)
    print(f"SHAP 值计算完成，形状 {shap_values.shape}")

    # ---- 聚合文本特征（349 维 TF-IDF 会淹没其他特征）----
    tfidf_idx = [i for i, n in enumerate(feat_names) if n.startswith("tfidf_")]
    other_idx = [i for i, n in enumerate(feat_names) if not n.startswith("tfidf_")]

    shap_agg = shap_values[:, other_idx]
    feat_agg = [feat_names[i] for i in other_idx]
    if tfidf_idx:
        shap_agg = np.hstack([shap_agg, shap_values[:, tfidf_idx].sum(axis=1, keepdims=True)])
        feat_agg = feat_agg + ["tfidf_all"]
    labels_agg = [label_of(f) if f != "tfidf_all" else "标题文本特征" for f in feat_agg]

    # ---- 全局重要性（平均绝对 SHAP）----
    mean_abs = np.abs(shap_agg).mean(axis=0)
    imp = pd.DataFrame({"feature": feat_agg, "label": labels_agg, "mean_abs_shap": mean_abs}) \
        .sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(PRICING_DIR / "shap_importance.csv", index=False, encoding="utf-8-sig")
    print("\n【SHAP 平均绝对贡献 Top 15】")
    print(imp.head(15)[["label", "mean_abs_shap"]].round(3).to_string(index=False))

    # ---- 图：SHAP 重要性条形图 ----
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["label"], top["mean_abs_shap"], color="#4C72B0")
    ax.set_xlabel("平均 |SHAP值|（对预测价格的影响，单位：元）")
    ax.set_title("定价模型特征重要性（SHAP，Top 15）")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_shap_importance.png")
    plt.close()

    # ---- 图：SHAP 摘要图（蜂群图）----
    top_idx = [feat_agg.index(f) for f in imp.head(12)["feature"]]
    fig = plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_agg[:, top_idx], X_test[:, top_idx],
                      feature_names=[labels_agg[i] for i in top_idx],
                      show=False, max_display=12)
    plt.title("SHAP 摘要图：特征取值如何影响定价", fontsize=12)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_shap_summary.png", bbox_inches="tight")
    plt.close()
    print(f"\nSHAP 图表已保存至 {FIG_DIR}")

    # ---------------- 3. 方向性解读 ----------------
    print("\n" + "=" * 74)
    print("特征影响方向解读（基于 SHAP 相关性）")
    print("=" * 74)
    directions = []
    # 只分析连续型特征：one-hot 二值特征与 SHAP 的相关性会退化为 ±1，
    # 没有解读意义（如"品类=6"永远是 0 或 1，相关系数必然是极端值）。
    continuous = set(NUM_FEATURES + DERIVED_FEATURES)
    for i, f in enumerate(feat_agg):
        if f not in continuous:
            continue
        xv = X_test[:, other_idx[i]]
        if np.std(xv) == 0:
            continue
        corr = np.corrcoef(xv, shap_agg[:, i])[0, 1]
        if not np.isfinite(corr):
            continue
        directions.append({
            "特征": labels_agg[i], "feature": f,
            "相关系数": round(float(corr), 3),
            "影响方向": "↑推高价格" if corr > 0.1 else ("↓拉低价格" if corr < -0.1 else "影响不单调"),
        })
    dir_df = pd.DataFrame(directions).sort_values("相关系数", key=abs, ascending=False)
    print(dir_df.head(15).to_string(index=False))
    dir_df.to_csv(PRICING_DIR / "shap_direction.csv", index=False, encoding="utf-8-sig")

    # ---------------- 4. 单样本解释（供前端使用）----------------
    print("\n" + "=" * 74)
    print("单样本解释示例（前端'为什么是这个价'的数据结构）")
    print("=" * 74)

    # 保存解释器所需的元数据
    meta = {
        "feature_names": feat_names,
        "base_value": float(explainer.expected_value),
        "feature_labels": {f: label_of(f) for f in feat_names},
    }
    with open(PRICING_DIR / "shap_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)

    # 构造 3 个示例解释
    # 说明：SHAP 值在对数域计算，直接展示"元"会得到很小的数字（如 0.8 元），
    # 对用户不直观。因此同时给出「乘性影响百分比」：
    #     价格影响% = (exp(shap_value) - 1) × 100
    # 表示该因素使建议价相对基准上浮/下调了多少百分比，更符合直觉。
    examples = []
    for idx in [0, 1, 2]:
        sv = shap_values[idx]
        contrib = [(feat_names[i], float(sv[i])) for i in other_idx]
        contrib.sort(key=lambda t: abs(t[1]), reverse=True)
        top_contrib = []
        for f, v in contrib[:5]:
            pct = (np.exp(v) - 1) * 100
            top_contrib.append({
                "feature": label_of(f), "raw": f,
                "log_contribution": round(v, 4),
                "impact_pct": round(float(pct), 1),
                "direction": "推高" if v > 0 else "拉低",
            })
        examples.append({
            "sample_index": idx,
            "predicted_price": round(float(predict_price(X_test[idx:idx+1])[0]), 2),
            "actual_price": round(float(y_test[idx]), 2),
            "base_value_log": round(float(explainer.expected_value), 4),
            "base_price": round(float(np.expm1(explainer.expected_value)), 2),
            "top_contributions": top_contrib,
        })
        print(f"\n样本 {idx}: 预测 {examples[-1]['predicted_price']} 元 / "
              f"实际 {examples[-1]['actual_price']} 元 (基准价 {examples[-1]['base_price']} 元)")
        for c in top_contrib:
            sign = "+" if c["impact_pct"] > 0 else ""
            print(f"    {c['feature']:16s} {sign}{c['impact_pct']:>6.1f}%  ({c['direction']}价格)")

    with open(PRICING_DIR / "shap_examples.json", "w", encoding="utf-8") as fh:
        json.dump(examples, fh, ensure_ascii=False, indent=2)

    print(f"\n解释数据已保存至 {PRICING_DIR}")


if __name__ == "__main__":
    main()

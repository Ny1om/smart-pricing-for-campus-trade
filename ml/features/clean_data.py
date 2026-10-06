# -*- coding: utf-8 -*-
"""
数据清洗（P1 收尾）

把 L2 产出的"脏数据"清洗成可用于建模的数据集。
清洗策略必须可解释、可复现，并记录每一步的丢弃量（写入报告）。

清洗步骤：
  1. 剔除异常价格（极端高价/低价）
  2. 剔除重复标题（保留首次发布）
  3. 处理缺失原价（用同品类同成色中位数填充）
  4. 价格合理性约束（二手价不应超过原价过多）
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd

from config import DATA_INTERIM, DATA_PROCESSED


def clean(items: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """返回 (清洗后数据, 清洗日志)"""
    log: list[dict] = []
    df = items.copy()
    n0 = len(df)

    # ---- 1. 剔除异常价格 ----
    # 判据：标记的异常值 + 价格超出 [1, 品类原价上限×1.5] 的记录
    cat_price_max = df.groupby("category_id")["original_price"].transform("max")
    outlier_mask = df["is_outlier"] | (df["price"] > cat_price_max * 1.5) | (df["price"] < 1.0)
    n_out = int(outlier_mask.sum())
    df = df[~outlier_mask].copy()
    log.append({"step": "剔除异常价格", "removed": n_out, "remaining": len(df),
                "reason": "极端高价(误标)/极端低价(1元甩卖)，会严重干扰回归模型"})

    # ---- 2. 剔除重复记录 ----
    # 注意：真实二手平台存在大量"同名商品"（多本《高等数学 同济第七版》），
    # 因此不能按标题去重，只剔除「标题+价格+成色」完全一致的记录
    # （这类才是真正的重复发布/搬运）。
    before = len(df)
    df = df.drop_duplicates(subset=["title", "price", "condition"], keep="first").copy()
    log.append({"step": "剔除完全重复记录", "removed": before - len(df), "remaining": len(df),
                "reason": "标题+价格+成色完全一致者视为重复发布；同名不同价的商品予以保留"})

    # ---- 3. 缺失原价处理 ----
    n_missing = int(df["original_price"].isna().sum())
    if n_missing > 0:
        # 用「同品类 + 同成色」的中位数填充；若仍缺失则用同品类中位数
        df["original_price"] = df.groupby(["category_id", "condition"])["original_price"] \
            .transform(lambda s: s.fillna(s.median()))
        df["original_price"] = df.groupby("category_id")["original_price"] \
            .transform(lambda s: s.fillna(s.median()))
        df["original_price"] = df["original_price"].fillna(df["price_clean"].median())
    log.append({"step": "填充缺失原价", "removed": 0, "filled": n_missing, "remaining": len(df),
                "reason": "按同品类同成色中位数填充，保留样本量"})

    # ---- 4. 描述缺失处理 ----
    n_desc_missing = int(df["description"].isna().sum())
    df["description"] = df["description"].fillna("")
    log.append({"step": "填充缺失描述", "removed": 0, "filled": n_desc_missing, "remaining": len(df),
                "reason": "文本特征缺失填为空串，由 TF-IDF 自然忽略"})

    # ---- 5. 价格合理性约束 ----
    # 全新商品保值率理论上接近 1，允许一定上限（如 1.4，考虑稀缺溢价）
    before = len(df)
    ratio = df["price_clean"] / df["original_price"]
    bad = (ratio > 1.6) | (ratio < 0.02)
    df = df[~bad].copy()
    log.append({"step": "价格合理性约束", "removed": before - len(df), "remaining": len(df),
                "reason": "剔除保值率异常(>160% 或 <2%)的记录"})

    df = df.reset_index(drop=True)
    log.append({"step": "总计", "removed": n0 - len(df), "remaining": len(df),
                "reason": f"原始 {n0} 条 -> 清洗后 {len(df)} 条，保留率 {(len(df)/n0)*100:.1f}%"})
    return df, log


def main() -> None:
    src = DATA_INTERIM / "items_with_price.csv"
    items = pd.read_csv(src)
    df, log = clean(items)

    out = DATA_PROCESSED / "items_clean.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")

    print("=" * 72)
    print("数据清洗日志")
    print("=" * 72)
    for step in log:
        print(f"\n[{step['step']}]")
        for k, v in step.items():
            if k != "step":
                print(f"    {k}: {v}")

    print(f"\n清洗后数据 -> {out}")
    print(f"\n价格统计：\n{df['price_clean'].describe().to_string()}")
    ratio = df["price_clean"] / df["original_price"]
    print(f"\n保值率：均值 {ratio.mean():.3f}，中位数 {ratio.median():.3f}")


if __name__ == "__main__":
    main()

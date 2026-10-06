# -*- coding: utf-8 -*-
"""
L2 — 价格标签生成器（折旧模型）

核心公式：
    price = original_price × dep(category, use_months, condition, brand) × (1 + ε)

设计要点：
1. 折旧不是随机数，而是有经济学含义的乘性模型，参数按品类设定并标注来源。
2. 加入「学期周期效应」：开学季/毕业季二手供给激增，价格下压。
3. 注入受控脏数据（异常值/缺失/重复），使数据清洗成为实验的一部分。
4. 保留 ground-truth 价格（price_clean）与观测价格（price）两列，
   前者可用于"上限分析"，后者才是真实训练目标。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    CATEGORIES,
    DATA_INTERIM,
    DATA_RAW,
    DUP_RATIO,
    MISSING_RATIO,
    OUTLIER_RATIO,
    RANDOM_SEED,
)

# 品牌溢价系数：知名品牌保值性更好
BRAND_PREMIUM = {
    "Apple": 1.18, "索尼": 1.10, "华为": 1.08, "联想": 1.04,
    "戴尔": 1.03, "小米": 1.00, "华硕": 1.02, "OPPO": 0.97, "vivo": 0.97,
    "耐克": 1.08, "阿迪达斯": 1.07, "李宁": 1.03, "安踏": 1.02,
    "优衣库": 1.02, "迪卡侬": 0.98, "宜家": 1.02, "美的": 1.03,
    "苏泊尔": 1.00, "南极人": 0.92, "得力": 0.95, "晨光": 0.95,
    "高等教育出版社": 1.05, "清华大学出版社": 1.06,
    "机械工业出版社": 1.05, "人民邮电出版社": 1.04,
    "无": 1.00,
}

# 配件完整性加成
ACCESSORY_BONUS = 1.06
# 成色对价格的乘数（相对基准"九成新"）
CONDITION_MULT = {
    "全新": 1.28,
    "几乎全新": 1.15,
    "九成新": 1.00,
    "八成新": 0.86,
    "七成新": 0.72,
    "六成新及以下": 0.55,
}

# 学期周期效应：发布月份 -> 价格系数
# 逻辑：6-7 月毕业季供给激增（降价），9 月开学季需求旺盛（略升）
MONTH_EFFECT = {
    1: 1.02, 2: 1.01, 3: 1.02, 4: 1.00, 5: 0.98, 6: 0.92,
    7: 0.90, 8: 0.96, 9: 1.04, 10: 1.02, 11: 1.00, 12: 0.97,
}


def _depreciation_factor(cat_id: int, use_months: np.ndarray, cond_rank: np.ndarray,
                         rng: np.random.Generator) -> np.ndarray:
    """计算折旧因子：随时间指数衰减，成色差则额外折价。

    dep = max(floor, exp(-k * months)) × condition_penalty
    其中 k 按品类在 monthly_depr 区间内随机取值（模拟品类内异质性）。
    """
    cfg = CATEGORIES[cat_id]
    k_lo, k_hi = cfg["monthly_depr"]
    # 每个商品有自己的衰减率（品类内差异）
    k = rng.uniform(k_lo, k_hi, size=len(use_months))
    time_factor = np.exp(-k * use_months)

    # 成色惩罚：在成色乘数基础上做轻微平滑
    cond_names = ["全新", "几乎全新", "九成新", "八成新", "七成新", "六成新及以下"]
    cond_mult = np.array([CONDITION_MULT[c] for c in cond_names])
    # condition_rank 可能超出范围，做裁剪（并确保为整数索引）
    rank_clipped = np.clip(cond_rank, 0, len(cond_mult) - 1).astype(int)
    condition_factor = cond_mult[rank_clipped]

    # 组合后受品类价格地板保护
    dep = time_factor * condition_factor
    return np.maximum(dep, cfg["floor_ratio"])


def generate_prices(items: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """基于 L1 商品池生成价格标签。"""
    rng = np.random.default_rng(seed + 1)
    df = items.copy()

    # ---- 1. 主折旧因子 ----
    dep = np.empty(len(df))
    for cat_id in df["category_id"].unique():
        mask = (df["category_id"] == cat_id).to_numpy()
        dep[mask] = _depreciation_factor(
            int(cat_id),
            df.loc[mask, "use_months"].to_numpy(dtype=float),
            df.loc[mask, "condition_rank"].to_numpy(dtype=float),
            rng,
        )

    # ---- 2. 品牌溢价 ----
    brand_mult = df["brand"].map(BRAND_PREMIUM).fillna(1.0).to_numpy()

    # ---- 3. 配件加成 ----
    acc_mult = np.where(df["has_accessory"].to_numpy() == 1, ACCESSORY_BONUS, 1.0)

    # ---- 4. 学期周期效应 ----
    # 由 days_ago 反推发布月份（以"今天"为基准，固定一个参考日期保证可复现）
    ref_date = pd.Timestamp("2025-01-15")
    pub_date = ref_date - pd.to_timedelta(df["days_ago"], unit="D")
    month_mult = pub_date.dt.month.map(MONTH_EFFECT).to_numpy()
    df["publish_month"] = pub_date.dt.month.to_numpy()

    # ---- 5. 个体噪声 ----
    eps = rng.normal(0, 0.07, size=len(df))  # σ≈7%，模拟个体差异
    noise = 1 + eps

    # ---- 6. 合成"干净"价格 ----
    price_clean = (df["original_price"].to_numpy()
                   * dep * brand_mult * acc_mult * month_mult * noise)
    # 最低 1 元，避免负数或 0
    price_clean = np.maximum(price_clean, 1.0)
    price_clean = np.round(price_clean, 2)

    df["depreciation_factor"] = np.round(dep, 4)
    df["price_clean"] = price_clean

    # ---- 7. 注入受控脏数据（模拟真实数据质量问题）----
    price = price_clean.copy()
    n = len(df)

    # 7a. 异常值：极端高价/低价（如误标 99999，或 1 元甩卖）
    n_outlier = int(n * OUTLIER_RATIO)
    outlier_idx = rng.choice(n, size=n_outlier, replace=False)
    half = n_outlier // 2
    price[outlier_idx[:half]] = rng.uniform(8000, 99999, size=half)     # 极端高价
    price[outlier_idx[half:]] = rng.uniform(0.01, 1.0, size=n_outlier - half)  # 极端低价

    df["price"] = np.round(price, 2)

    # 7b. 缺失值：原价/描述缺失
    n_missing = int(n * MISSING_RATIO)
    miss_idx = rng.choice(n, size=n_missing, replace=False)
    df.loc[df.index[miss_idx[: n_missing // 2]], "original_price"] = np.nan
    df.loc[df.index[miss_idx[n_missing // 2:]], "description"] = None

    # 7c. 重复标题：模拟搬运/重复发布
    n_dup = int(n * DUP_RATIO)
    dup_src = rng.choice(n, size=n_dup, replace=False)
    dup_dst = rng.choice(n, size=n_dup, replace=False)
    df.loc[df.index[dup_dst], "title"] = df.iloc[dup_src]["title"].to_numpy()

    # ---- 8. 标记 ----
    df["is_outlier"] = False
    df.loc[df.index[outlier_idx], "is_outlier"] = True
    df["is_missing_original_price"] = df["original_price"].isna()
    df["is_dup_title"] = False
    df.loc[df.index[dup_dst], "is_dup_title"] = True

    return df


def main() -> None:
    src = DATA_RAW / "items.csv"
    items = pd.read_csv(src)
    df = generate_prices(items)

    out = DATA_INTERIM / "items_with_price.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")

    print(f"[L2] 价格标签生成完成：{len(df)} 条 -> {out}")
    print(f"\n干净价格统计：\n{df['price_clean'].describe().to_string()}")
    print(f"\n观测价格统计（含脏数据）：\n{df['price'].describe().to_string()}")
    print(f"\n注入异常值 {df['is_outlier'].sum()} 条，"
          f"缺失原价 {df['is_missing_original_price'].sum()} 条，"
          f"重复标题 {df['is_dup_title'].sum()} 条")

    # 折扣率分析（二手价/原价）—— 合理性检查
    valid = df.dropna(subset=["original_price"])
    valid = valid[~valid["is_outlier"]]
    ratio = valid["price_clean"] / valid["original_price"]
    print(f"\n整体折扣率（二手价/原价）：均值 {ratio.mean():.3f}，"
          f"中位数 {ratio.median():.3f}，P10 {ratio.quantile(0.1):.3f}，P90 {ratio.quantile(0.9):.3f}")

    print("\n各品类平均折扣率：")
    g = valid.assign(ratio=ratio).groupby("category_name")["ratio"].agg(["mean", "median", "count"])
    print(g.round(3).to_string())

    print("\n成色 vs 价格相关性检查（应显著正相关）：")
    corr = valid["condition_rank"].corr(valid["price_clean"] / valid["original_price"], method="spearman")
    print(f"  condition_rank 与折扣率的 Spearman 相关: {corr:.3f}（应为负：成色越差 rank 越大、折扣越低）")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
数据合理性验证（防质疑实验 1/2）

目的：证明合成数据"像真的"，而非随机噪声。
生成 5 组对比图 + 统计检验，作为报告"数据"章节的核心论据。

验证维度：
  1. 价格分布（长尾形态）
  2. 品类占比（校园场景合理性）
  3. 折旧曲线（保值率 vs 使用时长）
  4. 价格-成色相关性（应为显著正相关）
  5. 点击率-位置衰减曲线（验证偏差注入生效）
"""
from __future__ import annotations

import _bootstrap  # noqa: F401  （路径引导，必须最先导入）

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_INTERIM, NOTEBOOKS

# 中文字体配置
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120

FIG_DIR = NOTEBOOKS / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    items = pd.read_csv(DATA_INTERIM / "items_with_price.csv")
    behaviors = pd.read_csv(DATA_INTERIM / "behaviors.csv")
    users = pd.read_csv(DATA_INTERIM / "users.csv")
    return items, behaviors, users


def validate(items: pd.DataFrame, behaviors: pd.DataFrame) -> dict:
    """执行全部合理性检查，返回结论字典。"""
    valid = items[~items["is_outlier"]].copy()
    valid = valid.dropna(subset=["original_price"])
    results = {}

    # ---------------- 1. 价格分布（长尾性） ----------------
    price = valid["price_clean"]
    skew = float(stats.skew(price))
    kurt = float(stats.kurtosis(price))
    # 长尾判据：右偏（skew > 0）且中位数 < 均值
    is_long_tail = skew > 0 and price.median() < price.mean()
    results["price_long_tail"] = {
        "skew": round(skew, 3), "kurtosis": round(kurt, 3),
        "mean": round(float(price.mean()), 2), "median": round(float(price.median()), 2),
        "verdict": "通过" if is_long_tail else "未通过",
        "note": "二手商品价格应呈右偏长尾（低价商品多、高价商品少）",
    }

    # ---------------- 2. 品类占比 ----------------
    cat_dist = valid["category_name"].value_counts(normalize=True)
    results["category_distribution"] = {
        k: f"{v*100:.1f}%" for k, v in cat_dist.items()
    }

    # ---------------- 3. 折旧曲线 ----------------
    # 按使用时长分箱，计算平均保值率
    valid["month_bin"] = pd.cut(valid["use_months"], bins=[-1, 3, 6, 12, 18, 24, 36, 60],
                                labels=["0-3", "4-6", "7-12", "13-18", "19-24", "25-36", "37+"])
    valid["retain_ratio"] = valid["price_clean"] / valid["original_price"]
    depr_curve = valid.groupby("month_bin", observed=True)["retain_ratio"].agg(["mean", "median", "count"])
    # 合理性判据：保值率应随使用时长单调下降（允许轻微非单调）
    means = depr_curve["mean"].to_numpy()
    monotonic_dec = bool(np.all(np.diff(means) <= 0.02))
    results["depreciation_monotonic"] = {
        "verdict": "通过" if monotonic_dec else "未通过",
        "curve": {str(k): round(float(v), 3) for k, v in depr_curve["mean"].items()},
        "note": "保值率应随使用时长单调下降",
    }

    # ---------------- 4. 成色与价格相关性 ----------------
    # 成色越好（rank 越小）保值率应越高 -> Spearman 应为负
    sp_corr, sp_p = stats.spearmanr(valid["condition_rank"], valid["retain_ratio"])
    results["condition_price_corr"] = {
        "spearman": round(float(sp_corr), 3),
        "p_value": f"{sp_p:.2e}",
        "verdict": "通过" if sp_corr < -0.5 and sp_p < 0.01 else "未通过",
        "note": "成色越好保值率越高，故 condition_rank 与保值率应显著负相关",
    }

    # ---------------- 5. 位置偏差曲线 ----------------
    ep = behaviors[behaviors["event"].isin(["EXPOSE", "CLICK"])]
    pivot = ep.pivot_table(index="position", columns="event",
                           values="behavior_id", aggfunc="count").fillna(0)
    pivot["CTR"] = pivot["CLICK"] / pivot["EXPOSE"]
    ctr_by_pos = pivot["CTR"]
    # 判据：首位 CTR 显著高于末位，且整体趋势递减
    first, last = float(ctr_by_pos.iloc[0]), float(ctr_by_pos.iloc[-1])
    sp_pos, sp_pos_p = stats.spearmanr(ctr_by_pos.index, ctr_by_pos.values)
    results["position_bias"] = {
        "ctr_position_0": round(first, 4),
        "ctr_position_9": round(last, 4),
        "ratio": round(first / last, 2),
        "spearman_with_position": round(float(sp_pos), 3),
        "verdict": "通过" if first / last > 1.8 and sp_pos < -0.8 else "未通过",
        "note": "位置偏差已成功注入，是 IPS 去偏实验的前提",
    }

    # ---------------- 6. 整体 CTR 合理性 ----------------
    n_click = int((behaviors["event"] == "CLICK").sum())
    n_expose = int((behaviors["event"] == "EXPOSE").sum())
    ctr = n_click / n_expose
    results["overall_ctr"] = {
        "ctr": round(ctr, 4),
        "verdict": "通过" if 0.02 <= ctr <= 0.20 else "未通过",
        "note": "真实推荐系统 CTR 通常在 2%~20%，过高说明数据失真",
    }

    # ---------------- 7. 数据稀疏度（推荐系统健康度） ----------------
    n_users = behaviors["user_id"].nunique()
    n_items = behaviors["goods_id"].nunique()
    n_pos = int(behaviors["event"].isin(["FAVORITE", "ORDER", "CLICK"]).sum())
    density = n_pos / (n_users * n_items)
    results["interaction_density"] = {
        "users": n_users, "items": n_items, "interactions": n_pos,
        "density": f"{density:.6f}",
        "note": "隐式反馈矩阵稀疏度，用于说明推荐任务的难度",
    }
    return results


def make_figures(items: pd.DataFrame, behaviors: pd.DataFrame) -> None:
    valid = items[~items["is_outlier"]].copy().dropna(subset=["original_price"])
    valid["retain_ratio"] = valid["price_clean"] / valid["original_price"]

    # ---- 图1：价格分布 ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].hist(valid["price_clean"], bins=60, color="#4C72B0", edgecolor="white")
    axes[0].set_title("二手价格分布（原始尺度）")
    axes[0].set_xlabel("价格（元）"); axes[0].set_ylabel("商品数")
    axes[1].hist(np.log1p(valid["price_clean"]), bins=60, color="#DD8452", edgecolor="white")
    axes[1].set_title("二手价格分布（对数尺度）")
    axes[1].set_xlabel("log(1+价格)"); axes[1].set_ylabel("商品数")
    plt.tight_layout(); plt.savefig(FIG_DIR / "01_price_distribution.png"); plt.close()

    # ---- 图2：品类占比 + 折扣率 ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    cat_cnt = valid["category_name"].value_counts()
    axes[0].barh(cat_cnt.index[::-1], cat_cnt.values[::-1], color="#55A868")
    axes[0].set_title("品类商品数分布"); axes[0].set_xlabel("商品数")
    cat_ratio = valid.groupby("category_name")["retain_ratio"].mean().sort_values()
    axes[1].barh(cat_ratio.index, cat_ratio.values, color="#C44E52")
    axes[1].set_title("各品类平均保值率（二手价/原价）"); axes[1].set_xlabel("保值率")
    axes[1].axvline(1.0, color="gray", ls="--", lw=1)
    plt.tight_layout(); plt.savefig(FIG_DIR / "02_category_analysis.png"); plt.close()

    # ---- 图3：折旧曲线 + 成色关系 ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    valid["month_bin"] = pd.cut(valid["use_months"], bins=[-1, 3, 6, 12, 18, 24, 36, 60],
                                labels=["0-3", "4-6", "7-12", "13-18", "19-24", "25-36", "37+"])
    curve = valid.groupby("month_bin", observed=True)["retain_ratio"].mean()
    axes[0].plot(curve.index.astype(str), curve.values, "o-", color="#4C72B0", lw=2, ms=7)
    axes[0].set_title("折旧曲线：保值率 vs 使用时长")
    axes[0].set_xlabel("使用时长（月）"); axes[0].set_ylabel("平均保值率")
    axes[0].grid(alpha=0.3)

    cond_order = ["全新", "几乎全新", "九成新", "八成新", "七成新", "六成新及以下"]
    cond_ratio = valid.groupby("condition")["retain_ratio"].mean().reindex(cond_order)
    axes[1].bar(range(len(cond_ratio)), cond_ratio.values, color="#8172B3")
    axes[1].set_xticks(range(len(cond_ratio)))
    axes[1].set_xticklabels(cond_order, rotation=25, ha="right")
    axes[1].set_title("成色 vs 平均保值率")
    axes[1].set_ylabel("保值率"); axes[1].grid(alpha=0.3, axis="y")
    plt.tight_layout(); plt.savefig(FIG_DIR / "03_depreciation_condition.png"); plt.close()

    # ---- 图4：位置偏差曲线（关键） ----
    ep = behaviors[behaviors["event"].isin(["EXPOSE", "CLICK"])]
    pivot = ep.pivot_table(index="position", columns="event",
                           values="behavior_id", aggfunc="count").fillna(0)
    ctr = pivot["CLICK"] / pivot["EXPOSE"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ctr.index, ctr.values, "o-", color="#C44E52", lw=2.2, ms=8)
    ax.set_title("点击率随曝光位置的变化（位置偏差已注入）")
    ax.set_xlabel("曝光位置（0 = 最靠前）"); ax.set_ylabel("CTR")
    ax.grid(alpha=0.3)
    ax.annotate(f"首位 CTR={ctr.iloc[0]:.3f}", xy=(0, ctr.iloc[0]),
                xytext=(1.5, ctr.iloc[0]), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="gray"))
    ax.annotate(f"末位 CTR={ctr.iloc[-1]:.3f}", xy=(9, ctr.iloc[-1]),
                xytext=(6, ctr.iloc[-1] + 0.04), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="gray"))
    plt.tight_layout(); plt.savefig(FIG_DIR / "04_position_bias.png"); plt.close()

    # ---- 图5：行为漏斗 ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ev = behaviors["event"].value_counts().reindex(["EXPOSE", "CLICK", "FAVORITE", "ORDER"])
    bars = ax.bar(ev.index, ev.values, color=["#4C72B0", "#55A868", "#DD8452", "#C44E52"])
    ax.set_yscale("log")
    ax.set_title("用户行为漏斗（对数尺度）"); ax.set_ylabel("事件数（log）")
    for b, v in zip(bars, ev.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout(); plt.savefig(FIG_DIR / "05_behavior_funnel.png"); plt.close()

    print(f"[EDA] 图表已保存到 {FIG_DIR}")


def main() -> None:
    items, behaviors, users = load()
    results = validate(items, behaviors)

    print("=" * 68)
    print("数据合理性验证报告")
    print("=" * 68)
    passed = 0
    total = 0
    for key, val in results.items():
        print(f"\n【{key}】")
        for k, v in val.items():
            print(f"    {k}: {v}")
        if "verdict" in val:
            total += 1
            if val["verdict"] == "通过":
                passed += 1

    print("\n" + "=" * 68)
    print(f"验证结论：{passed}/{total} 项检查通过")
    print("=" * 68)

    make_figures(items, behaviors)


if __name__ == "__main__":
    main()

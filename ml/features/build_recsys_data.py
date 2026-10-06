# -*- coding: utf-8 -*-
"""
推荐系统数据准备

关键设计：
1. **时间切分**：按 behavior 表的 days_ago 切分。用较早 80% 行为训练，
   较新 20% 行为测试。模拟"用历史行为预测未来兴趣"的真实场景。
   严禁随机切分（会泄漏未来信息，导致指标虚高）。
2. **标签定义**：默认 CLICK/FAVORITE/ORDER 均为正反馈（隐式反馈标准做法）。
3. **过滤冷启动**：测试集中只评估在训练集中出现过的用户（否则无法个性化）。
4. **负采样**：为 BPR/NCF 等需要负样本的模型提供采样工具。
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd

from config import DATA_INTERIM, DATA_PROCESSED, RANDOM_SEED

# 正反馈事件定义
POSITIVE_EVENTS = ["CLICK", "FAVORITE", "ORDER"]


def load_behaviors() -> pd.DataFrame:
    return pd.read_csv(DATA_INTERIM / "behaviors.csv")


def load_items() -> pd.DataFrame:
    return pd.read_csv(DATA_PROCESSED / "items_clean.csv")


def build_interactions(behaviors: pd.DataFrame) -> pd.DataFrame:
    """把行为表压缩为 (user_id, goods_id, 各种行为计数) 的交互表。"""
    pos = behaviors[behaviors["event"].isin(POSITIVE_EVENTS)].copy()

    agg = pos.groupby(["user_id", "goods_id"]).agg(
        n_click=("event", lambda s: (s == "CLICK").sum()),
        n_favorite=("event", lambda s: (s == "FAVORITE").sum()),
        n_order=("event", lambda s: (s == "ORDER").sum()),
        first_time=("days_ago", "max"),   # days_ago 越大越早
        last_time=("days_ago", "min"),    # days_ago 越小越新
    ).reset_index()

    # 交互权重：下单 > 收藏 > 点击（用于加权训练）
    agg["weight"] = agg["n_click"] * 1.0 + agg["n_favorite"] * 3.0 + agg["n_order"] * 6.0
    return agg


def time_split(
    interactions: pd.DataFrame, test_ratio: float = 0.2, min_test_positives: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按时间点全局切分交互（leave-last-out 风格的滑动切分）。

    正确做法：选一个全局时间阈值 t，last_time 早于 t 的进训练集、晚于 t 的进测试集。
    这样是"用过去预测未来"的真实场景，且能保证测试集覆盖足够多的用户。

    注意：早期版本按 user-item 对排序后按比例截断，导致测试集只剩 221 个用户
    （因为交互密集用户占满了训练集）。全局时间阈值法避免了这个问题。
    """
    df = interactions.sort_values("last_time", ascending=False).reset_index(drop=True)
    # last_time 是 days_ago，越小越新。取分位点作为时间阈值：
    # 我们需要 test_ratio 比例的数据落在"新"的一侧，即 days_ago 较小的那部分。
    threshold = df["last_time"].quantile(test_ratio)
    test = df[df["last_time"] <= threshold].copy()
    train = df[df["last_time"] > threshold].copy()

    # 保底：确保测试集每个用户至少有一个正样本可用
    train_users = set(train["user_id"])
    test = test[test["user_id"].isin(train_users)].reset_index(drop=True)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def build_ground_truth(test: pd.DataFrame) -> dict[int, set[int]]:
    return test.groupby("user_id")["goods_id"].apply(set).to_dict()


def build_train_user_items(train: pd.DataFrame) -> dict[int, set[int]]:
    return train.groupby("user_id")["goods_id"].apply(set).to_dict()


class RecSysData:
    """推荐系统数据集容器。"""

    def __init__(self, test_ratio: float = 0.2, min_interactions: int = 3):
        self.items = load_items()
        self.behaviors = load_behaviors()
        self.interactions = build_interactions(self.behaviors)

        # 过滤交互过少的用户（无法学习偏好，且评估意义不大）
        ucnt = self.interactions.groupby("user_id").size()
        valid_users = set(ucnt[ucnt >= min_interactions].index)
        self.interactions = self.interactions[
            self.interactions["user_id"].isin(valid_users)
        ].reset_index(drop=True)

        self.train, self.test = time_split(self.interactions, test_ratio)

        # 只保留训练集中出现过的用户和商品（保证可学习）
        train_users = set(self.train["user_id"])
        train_items = set(self.train["goods_id"])
        self.test = self.test[
            self.test["user_id"].isin(train_users) & self.test["goods_id"].isin(train_items)
        ].reset_index(drop=True)

        # 构建 ID 映射
        self.user_ids = sorted(self.train["user_id"].unique())
        self.item_ids = sorted(self.train["goods_id"].unique())
        self.user2idx = {u: i for i, u in enumerate(self.user_ids)}
        self.item2idx = {g: i for i, g in enumerate(self.item_ids)}
        self.idx2item = {i: g for g, i in self.item2idx.items()}

        self.ground_truth = build_ground_truth(self.test)
        self.train_user_items = build_train_user_items(self.train)

        # 商品品类映射（用于多样性评估）
        self.item_category = dict(zip(self.items["item_id"], self.items["category_id"]))
        # 商品流行度（训练集中的交互次数，用于新颖度评估）
        self.item_popularity = self.train.groupby("goods_id").size().to_dict()

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    def summary(self) -> str:
        n_inter = len(self.interactions)
        density = len(self.train) / max(self.n_users * self.n_items, 1)
        return (
            f"用户数: {self.n_users:,}\n"
            f"商品数: {self.n_items:,}\n"
            f"交互总数: {n_inter:,}（训练 {len(self.train):,} / 测试 {len(self.test):,}）\n"
            f"矩阵稀疏度: {1 - density:.6f}（密度 {density:.6f}）\n"
            f"评估用户数: {len(self.ground_truth):,}\n"
            f"平均每用户测试正样本: "
            f"{np.mean([len(v) for v in self.ground_truth.values()]):.2f}"
        )


def main() -> None:
    data = RecSysData()
    print("=" * 68)
    print("推荐系统数据集")
    print("=" * 68)
    print(data.summary())
    print("\n交互权重分布：")
    print(data.train["weight"].describe().to_string())
    print("\n热门商品 Top10（训练集）：")
    top = sorted(data.item_popularity.items(), key=lambda x: -x[1])[:10]
    for gid, cnt in top:
        t = data.items[data.items["item_id"] == gid]["title"].values
        print(f"  {cnt:>5} 次  {t[0] if len(t) else '?'}")


if __name__ == "__main__":
    main()

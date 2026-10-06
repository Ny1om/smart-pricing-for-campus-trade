# -*- coding: utf-8 -*-
"""
L3 — 用户行为模拟器

生成 5000 用户的曝光/点击/收藏/下单行为序列，作为推荐系统的监督信号。

核心设计（这是本项目"深度"的体现）：
1. 用户画像驱动：每个用户有品类偏好向量 + 价格敏感度 + 活跃度，
   行为概率由「用户偏好 × 商品属性 × 商品流行度」共同决定 —— 保证
   推荐模型有真实可学的信号，而不是纯噪声。
2. **刻意注入位置偏差**：位置越靠前的商品被点击的概率被放大
   （POSITION_BIAS）。这使得「位置偏差校正（IPS/Doubly Robust）」
   成为一个真实可做、且有东西可讲的实验章节。
3. 相关性偏好：同一用户的点击/收藏/下单行为围绕其偏好品类聚集，
   使 ItemCF / BPR-MF 有协同信号可利用。
4. 时间衰减：越早的行为权重越低（用于时间切分与序列建模）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    CAT_BOOST_BASE,
    CAT_BOOST_STRENGTH,
    DATA_INTERIM,
    DATA_RAW,
    EVENT_PROB,
    LIST_LENGTH,
    N_INTERACTIONS_TARGET,
    N_USERS,
    POPULARITY_PARETO_SHAPE,
    POSITION_BIAS,
    POSITION_BIAS_DEFAULT,
    RANDOM_SEED,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_users(n_users: int, categories: list[int], rng: np.random.Generator) -> pd.DataFrame:
    """生成用户画像。

    每个用户：
      - 偏好向量：对其"主兴趣品类"给高权重，其余按 Dirichlet 分布分配
      - 价格敏感度：0(不在乎价格) ~ 1(极度价格敏感)
      - 活跃度：决定其行为条数
    """
    n_cat = len(categories)
    rows = []
    for uid in range(1, n_users + 1):
        # 主兴趣品类：1-2 个
        n_pref = rng.choice([1, 2, 3], p=[0.45, 0.40, 0.15])
        pref_cats = rng.choice(n_cat, size=n_pref, replace=False)

        # 偏好向量：主兴趣权重高
        prefs = rng.dirichlet(np.full(n_cat, 0.35))
        prefs[pref_cats] += rng.uniform(0.8, 1.5, size=n_pref)
        prefs = prefs / prefs.sum()

        # 价格敏感度：Beta 分布，偏中间
        price_sensitivity = float(rng.beta(2.2, 2.2))

        # 活跃度：幂律分布（少数活跃用户贡献多数行为）
        activity = float(rng.pareto(1.6) + 1.0)

        # 用户信用分
        credit = int(np.clip(rng.normal(100, 12), 40, 150))

        rows.append({
            "user_id": uid,
            "pref_vector": prefs,
            "primary_category": int(categories[pref_cats[0]]),
            "price_sensitivity": price_sensitivity,
            "activity": activity,
            "credit_score": credit,
        })
    return pd.DataFrame(rows)


def _popularity(items: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """商品流行度：真实推荐系统中呈长尾分布。

    综合价格吸引力（低价更受欢迎）与随机长尾因子。

    参数由 config.POPULARITY_PARETO_SHAPE 控制：
      v1 用 Pareto(1.8)，流行度极度集中，导致推荐覆盖率仅 0.066；
      v2 用 Pareto(3.2)，尾部更轻，使长尾商品获得合理曝光机会。
    """
    # 价格越低越受欢迎（对数尺度）
    price = items["price_clean"].to_numpy(dtype=float)
    price_attract = _sigmoid(-(np.log1p(price) - np.log1p(np.median(price))) * 0.9)
    # 长尾：Pareto 分布
    long_tail = rng.pareto(POPULARITY_PARETO_SHAPE, size=len(items)) + 1.0
    pop = price_attract * long_tail
    return pop / pop.sum()


def simulate_behaviors(
    items: pd.DataFrame,
    n_users: int = N_USERS,
    target_interactions: int = N_INTERACTIONS_TARGET,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """模拟用户行为。

    Returns
    -------
    (behavior_df, users_df)
        behavior_df: 含 EXPOSE/CLICK/FAVORITE/ORDER 四类事件，
                     带 position 与 scene 字段（供 IPS 去偏使用）
        users_df   : 用户画像（pref_vector 为 ndarray，需单独保存）
    """
    rng = np.random.default_rng(seed + 2)
    categories = sorted(items["category_id"].unique().tolist())
    cat_to_idx = {c: i for i, c in enumerate(categories)}

    users = generate_users(n_users, categories, rng)
    pop = _popularity(items, rng)

    item_ids = items["item_id"].to_numpy()
    item_cat_idx = items["category_id"].map(cat_to_idx).to_numpy()
    item_price = items["price_clean"].to_numpy(dtype=float)
    # 价格分位（用于价格敏感度交互）
    price_pct = pd.Series(item_price).rank(pct=True).to_numpy()

    # 场景分布（决定曝光来源，也影响位置偏差强度）
    scenes = ["HOME", "SEARCH", "DETAIL", "SIMILAR"]
    scene_probs = [0.45, 0.30, 0.15, 0.10]

    records = []
    # 每个活跃度单位的曝光会话数。
    # 注：CTR 校准到 ~9.6% 后，需提高会话量才能让交互总数达到 20 万目标。
    sessions_per_activity = 20.0
    total_expose_target = max(target_interactions * 4, 800_000)

    for u in users.itertuples():
        n_sessions = max(1, int(rng.poisson(u.activity * sessions_per_activity)))
        prefs = u.pref_vector

        for _ in range(n_sessions):
            scene = scenes[rng.choice(len(scenes), p=scene_probs)]
            # 每次会话曝光 LIST_LENGTH 个商品
            # 候选采样：偏好品类商品权重更高（模拟平台的粗排/召回）
            # 注意 CAT_BOOST_BASE 提供保底权重，避免长尾商品完全无曝光机会
            cat_boost = prefs[item_cat_idx] * CAT_BOOST_STRENGTH + CAT_BOOST_BASE
            cand_prob = pop * cat_boost
            cand_prob = cand_prob / cand_prob.sum()

            n_show = min(LIST_LENGTH, len(items))
            shown = rng.choice(len(items), size=n_show, replace=False, p=cand_prob)

            for pos, item_idx in enumerate(shown):
                goods_id = int(item_ids[item_idx])
                # ---- 曝光 ----
                records.append({
                    "user_id": int(u.user_id),
                    "goods_id": goods_id,
                    "event": "EXPOSE",
                    "position": pos,
                    "scene": scene,
                })

                # ---- 点击概率 = 用户兴趣 × 价格匹配 × 流行度 × 位置偏差 ----
                # 校准目标：整体 CTR 落在 5%~15% 的真实区间，
                # 且位置偏差保持单调可测（供 IPS 实验使用）。
                interest = float(prefs[item_cat_idx[item_idx]])
                # 价格匹配度：价格敏感用户更偏好低价商品
                pmatch = float(1.0 - u.price_sensitivity * price_pct[item_idx] * 0.85)
                pop_score = float(pop[item_idx] / pop.max())

                # 基础兴趣分：interest 的尺度需压缩，避免 sigmoid 饱和。
                # 注意：候选采样已偏向偏好品类，曝光商品的 interest 均值会从
                # 0.17 抬升到约 0.33（采样偏差），故偏置项需按此重新校准。
                interest_score = interest * 4.0          # -> 0.2 ~ 2.4
                logit = (
                    1.35 * interest_score                    # 兴趣主导
                    + 0.60 * pmatch                          # 价格匹配
                    + 0.35 * pop_score                       # 流行度
                    - 5.55                                   # 偏置项：校准整体 CTR≈8%
                )
                p_click_base = float(_sigmoid(np.array([logit]))[0])

                # 位置偏差：显式放大，但设上限防止饱和
                pos_bias = POSITION_BIAS.get(pos, POSITION_BIAS_DEFAULT)
                p_click = min(p_click_base * pos_bias, 0.90)

                if rng.random() < p_click:
                    records.append({
                        "user_id": int(u.user_id),
                        "goods_id": goods_id,
                        "event": "CLICK",
                        "position": pos,
                        "scene": scene,
                    })
                    # ---- 收藏 ----
                    if rng.random() < EVENT_PROB["FAVORITE"] * (0.6 + 1.2 * interest):
                        records.append({
                            "user_id": int(u.user_id),
                            "goods_id": goods_id,
                            "event": "FAVORITE",
                            "position": pos,
                            "scene": scene,
                        })
                        # ---- 下单 ----
                        if rng.random() < EVENT_PROB["ORDER"] * (0.5 + 1.5 * interest):
                            records.append({
                                "user_id": int(u.user_id),
                                "goods_id": goods_id,
                                "event": "ORDER",
                                "position": pos,
                                "scene": scene,
                            })

            if len(records) >= total_expose_target * 5:
                break
        if len(records) >= total_expose_target * 5:
            break

    behavior = pd.DataFrame(records)

    # ---- 添加时间戳（模拟历史积累，供时间切分）----
    # 关键设计：每个用户拥有一个覆盖整个时间轴的活跃窗口，其会话均匀分布其中。
    #
    # 早期实现按"记录序号"线性分配时间戳，导致每个用户的行为被压缩在很窄的
    # 时间窗内（实测用户行为时间跨度均值仅 8 天，而时间轴长 180 天）。后果是
    # 按全局时间阈值切分时，测试集只能覆盖极少数用户（实测仅 221/4081），
    # 推荐评估失去统计意义。
    #
    # 正确做法：为每个用户随机抽取活跃窗口 [start, end)，时长覆盖大部分时间轴，
    # 用户的所有行为落在该窗口内。这样既保留"用户有活跃期"的真实性，
    # 又保证任意时间切分点都能覆盖足够多的用户。
    n = len(behavior)
    user_col = behavior["user_id"].to_numpy()

    # 每个用户的活跃窗口：起点 U(0, 60)，长度 U(90, 180)，覆盖时间轴大部分
    uniq_users = np.unique(user_col)
    win_start = dict(zip(uniq_users, rng.uniform(0, 60, size=len(uniq_users))))
    win_len = dict(zip(uniq_users, rng.uniform(90, 180, size=len(uniq_users))))

    # 用户内序号 -> 窗口内均匀位置
    df_tmp = pd.DataFrame({"user_id": user_col, "row": np.arange(n)})
    df_tmp["rank_in_user"] = df_tmp.groupby("user_id").cumcount()
    df_tmp["n_in_user"] = df_tmp.groupby("user_id")["row"].transform("size")

    frac = (df_tmp["rank_in_user"].to_numpy() / np.maximum(df_tmp["n_in_user"].to_numpy(), 1))
    ws = df_tmp["user_id"].map(win_start).to_numpy()
    wl = df_tmp["user_id"].map(win_len).to_numpy()

    day_offset = ws + frac * wl + rng.normal(0, 1.5, size=n)
    day_offset = np.clip(day_offset, 0.01, 180)
    behavior["days_ago"] = np.round(day_offset, 3)

    # ---- 保证事件顺序：曝光 -> 点击 -> 收藏 -> 下单 ----
    event_order = {"EXPOSE": 0, "CLICK": 1, "FAVORITE": 2, "ORDER": 3}
    behavior["_eo"] = behavior["event"].map(event_order)
    behavior = behavior.sort_values(["days_ago", "_eo"], ascending=[False, True])
    behavior = behavior.drop(columns=["_eo"]).reset_index(drop=True)
    behavior["behavior_id"] = np.arange(1, len(behavior) + 1)

    return behavior, users


def main() -> None:
    items = pd.read_csv(DATA_INTERIM / "items_with_price.csv")
    # 只用"干净"商品做行为模拟（异常值商品不会有真实交互）
    items_valid = items[~items["is_outlier"]].reset_index(drop=True)

    behavior, users = simulate_behaviors(items_valid)

    out_b = DATA_INTERIM / "behaviors.csv"
    behavior.to_csv(out_b, index=False, encoding="utf-8-sig")

    # 用户画像：pref_vector 是 ndarray，单独序列化为逗号分隔字符串
    users_out = users.copy()
    users_out["pref_vector"] = users_out["pref_vector"].apply(
        lambda v: ",".join(f"{x:.6f}" for x in v)
    )
    out_u = DATA_INTERIM / "users.csv"
    users_out.to_csv(out_u, index=False, encoding="utf-8-sig")

    print(f"[L3] 行为数据生成完成：{len(behavior):,} 条 -> {out_b}")
    print(f"[L3] 用户画像：{len(users):,} 个 -> {out_u}")

    print("\n事件分布：")
    vc = behavior["event"].value_counts()
    for k, v in vc.items():
        print(f"  {k:10s} {v:>9,}")

    n_click = (behavior["event"] == "CLICK").sum()
    n_expose = (behavior["event"] == "EXPOSE").sum()
    print(f"\n整体点击率 CTR = {n_click / n_expose:.4f}")
    print(f"下单/点击转化率 = {(behavior['event'] == 'ORDER').sum() / n_click:.4f}")

    print("\n=== 位置偏差验证（关键设计，用于 IPS 实验）===")
    ep = behavior[behavior["event"].isin(["EXPOSE", "CLICK"])]
    pivot = ep.pivot_table(index="position", columns="event", values="behavior_id",
                           aggfunc="count").fillna(0)
    pivot["CTR"] = pivot["CLICK"] / pivot["EXPOSE"]
    print(pivot.head(10).round(4).to_string())

    print("\n各场景 CTR：")
    sc = behavior[behavior["event"].isin(["EXPOSE", "CLICK"])]
    sc_p = sc.pivot_table(index="scene", columns="event", values="behavior_id", aggfunc="count").fillna(0)
    sc_p["CTR"] = (sc_p["CLICK"] / sc_p["EXPOSE"]).round(4)
    print(sc_p.to_string())

    print(f"\n交互数（不含曝光）：{len(behavior) - n_expose:,}")


if __name__ == "__main__":
    main()

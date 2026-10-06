# -*- coding: utf-8 -*-
"""
业务种子数据导入

把 ML 数据集的商品池导入业务表（goods / user / category / favorite / order），
使前端系统有真实内容可展示，且 goods.id 与 price_suggestion.goods_id 对齐。

对齐关系（关键）：
    goods.id  ==  items_clean.item_id  ==  price_suggestion.goods_id
这样前端访问某个商品详情时，能直接查到它的建议定价与推荐结果。
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import sys

import numpy as np
import pandas as pd

from config import DATA_PROCESSED, DATA_INTERIM, RANDOM_SEED


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=3306)
    ap.add_argument("--user", default="root")
    ap.add_argument("--password", default="")
    ap.add_argument("--database", default="campus_trade")
    args = ap.parse_args()

    from sqlalchemy import create_engine, text

    url = (f"mysql+pymysql://{args.user}:{args.password}@"
           f"{args.host}:{args.port}/{args.database}?charset=utf8mb4")
    engine = create_engine(url, pool_pre_ping=True)

    items = pd.read_csv(DATA_PROCESSED / "items_clean.csv")
    users_df = pd.read_csv(DATA_INTERIM / "users.csv")
    rng = np.random.default_rng(RANDOM_SEED)

    print("=" * 70)
    print("业务种子数据导入")
    print("=" * 70)
    print(f"商品 {len(items):,} 条，用户 {len(users_df):,} 个")

    # ---- 构造用户（含演示账号便于登录）----
    n_users = len(users_df)
    usernames = [f"用户{uid:04d}" for uid in users_df["user_id"]]

    # 密码哈希算法必须与后端一致。
    # 后端 UserServiceImpl 使用 Spring 的 DigestUtils.md5DigestAsHex，
    # 即对 UTF-8 字节做 MD5 后取小写十六进制。此处严格对齐，
    # 否则种子账号无法登录。
    import hashlib

    def md5_hex(s: str) -> str:
        return hashlib.md5(s.encode("utf-8")).hexdigest()

    pwd_hash = md5_hex("123456")

    user_rows = []
    for i, r in users_df.iterrows():
        user_rows.append({
            "id": int(r["user_id"]),
            "student_id": f"2021{int(r['user_id']):06d}",
            "username": usernames[i],
            "password": pwd_hash,
            "phone": f"138{rng.integers(10000000, 99999999)}",
            "avatar": "",
            "role": "USER",
            "credit_score": int(r["credit_score"]),
        })
    # 演示账号：id 必须落在 rec_result 覆盖的范围内（1~5000），
    # 否则登录后拿不到个性化推荐，演示时只能看到"热门推荐"降级结果。
    # 做法：把 user_id=1 这一行改成演示账号（student_id=test001），
    # 而不是新增一行，避免主键冲突。
    DEMO_UID = 1
    for row in user_rows:
        if row["id"] == DEMO_UID:
            row["student_id"] = "test001"
            row["username"] = "演示同学"
            row["credit_score"] = 120
            break
    # 管理员账号（id=999999，无推荐数据不影响管理员功能）
    user_rows.append({
        "id": 999999, "student_id": "admin", "username": "管理员",
        "password": pwd_hash, "phone": "", "avatar": "", "role": "ADMIN",
        "credit_score": 150,
    })

    # ---- 构造商品 ----
    goods_rows = []
    for r in items.itertuples():
        # 卖家：从用户中随机分配
        seller = int(users_df["user_id"].iloc[r.item_id % n_users])
        goods_rows.append({
            "id": int(r.item_id),
            "title": str(r.title)[:100],
            "description": str(r.description)[:2000],
            "price": float(r.price_clean),
            "original_price": float(r.original_price) if pd.notna(r.original_price) else None,
            "images": "[]",
            "category_id": int(r.category_id),
            "seller_id": seller,
            "status": "ON_SALE",
            "view_count": int(rng.integers(0, 600)),
        })

    with engine.begin() as conn:
        conn.execute(text("SET FOREIGN_KEY_CHECKS=0"))
        for t in ("favorite", "review", "message", "`order`", "goods", "user"):
            conn.execute(text(f"DELETE FROM {t}"))
        conn.execute(text("SET FOREIGN_KEY_CHECKS=1"))

        # 用户
        for i in range(0, len(user_rows), 2000):
            conn.execute(text("""
                INSERT INTO user (id, student_id, username, password, phone, avatar,
                                  role, credit_score)
                VALUES (:id, :student_id, :username, :password, :phone, :avatar,
                        :role, :credit_score)
            """), user_rows[i:i + 2000])
        print(f"    用户: {len(user_rows):,} 条")

        # 商品
        for i in range(0, len(goods_rows), 2000):
            conn.execute(text("""
                INSERT INTO goods (id, title, description, price, original_price,
                                   images, category_id, seller_id, status, view_count)
                VALUES (:id, :title, :description, :price, :original_price,
                        :images, :category_id, :seller_id, :status, :view_count)
            """), goods_rows[i:i + 2000])
        print(f"    商品: {len(goods_rows):,} 条")

    # ---- 校验 ----
    with engine.connect() as conn:
        n_g = conn.execute(text("SELECT COUNT(*) FROM goods")).scalar()
        n_u = conn.execute(text("SELECT COUNT(*) FROM user")).scalar()
        n_ps = conn.execute(text("SELECT COUNT(*) FROM price_suggestion")).scalar()
        n_rr = conn.execute(text("SELECT COUNT(*) FROM rec_result")).scalar()
        # 校验价格建议与商品的对应关系
        matched = conn.execute(text("""
            SELECT COUNT(*) FROM goods g
            INNER JOIN price_suggestion p ON p.goods_id = g.id
        """)).scalar()

    print(f"\n校验：")
    print(f"    goods={n_g:,}  user={n_u:,}")
    print(f"    price_suggestion={n_ps:,}  rec_result={n_rr:,}")
    print(f"    商品与定价建议匹配数: {matched:,} / {n_g:,}")

    # ---- 演示账号说明 ----
    print(f"\n演示账号（密码均为 123456）：")
    print(f"    学号 test001  -> 普通用户「演示同学」(id=1，有个性化推荐数据)")
    print(f"    学号 admin    -> 管理员「管理员」")
    print(f"\n导入完成。")


if __name__ == "__main__":
    main()

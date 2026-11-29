# -*- coding: utf-8 -*-
"""
业务表备份

import_seed_data.py 会清空 goods/user/order/favorite/message/review 六张表，
本脚本在落库前把业务数据全量导出为 CSV，避免演示数据被误删且无法恢复。

用法：
    python backup_business_tables.py --password <本地密码>
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
from datetime import datetime

import pandas as pd

from config import ROOT

TABLES = ["goods", "user", "order", "favorite", "message", "review"]
BACKUP_DIR = ROOT / "data" / "backup"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=3306)
    ap.add_argument("--user", default="root")
    ap.add_argument("--password", default="")
    ap.add_argument("--database", default="campus_trade")
    args = ap.parse_args()

    from sqlalchemy import create_engine

    url = (f"mysql+pymysql://{args.user}:{args.password}@"
           f"{args.host}:{args.port}/{args.database}?charset=utf8mb4")
    engine = create_engine(url, pool_pre_ping=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = BACKUP_DIR / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"业务表备份 -> {out_dir}")
    print("=" * 70)

    counts: dict[str, int] = {}
    for t in TABLES:
        df = pd.read_sql(f"SELECT * FROM `{t}`", engine)
        df.to_csv(out_dir / f"{t}.csv", index=False, encoding="utf-8-sig")
        counts[t] = len(df)
        print(f"    {t:<10} {len(df):>6} 行  ({', '.join(map(str, df.columns))})")

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump({"created_at": ts, "database": args.database,
                   "row_counts": counts}, f, ensure_ascii=False, indent=2)

    print(f"\n备份完成：{len(TABLES)} 张表，共 {sum(counts.values())} 行")


if __name__ == "__main__":
    main()
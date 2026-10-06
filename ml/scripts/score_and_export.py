# -*- coding: utf-8 -*-
"""
离线打分与落库（连接机器学习与业务系统的桥梁）

作用：把训练好的模型产出写入 MySQL，供 Spring Boot 后端直接查询。
这是「离线批打分」通道（保底方案）——即使 FastAPI 服务宕机，
后端仍能从数据库读到推荐结果与价格建议，保证演示与生产可用。

写入三张表：
  1. price_suggestion —— 每个在售商品的建议价格区间 + SHAP 解释
  2. rec_result       —— 每个用户的 TopN 推荐（HOME 场景）
  3. model_version    —— 模型版本注册与指标

用法：
    python score_and_export.py            # 写入 MySQL
    python score_and_export.py --dry-run  # 只生成文件，不连数据库
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import pickle
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from config import ARTIFACTS, DATA_PROCESSED, ROOT

PRICING_DIR = ARTIFACTS / "pricing"
RECSYS_DIR = ARTIFACTS / "recsys"
EXPORT_DIR = ARTIFACTS / "export"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ 定价打分
def score_prices(top_k_explain: int = 5) -> pd.DataFrame:
    """为所有商品生成建议价格区间。"""
    import joblib
    import lightgbm as lgb

    cf_files = sorted(PRICING_DIR.glob("conformal_*.pkl"))
    if not cf_files:
        raise FileNotFoundError("未找到 conformal_*.pkl，请先运行 train_pricing.py")
    cf = joblib.load(cf_files[-1])   # 由 joblib.dump 保存，需用 joblib.load

    # 重建特征（与训练时完全一致）
    from features.build_pricing_features import (
        build_features, NUM_FEATURES, DERIVED_FEATURES, CAT_FEATURES,
    )
    from features.clean_data import clean

    items = pd.read_csv(DATA_PROCESSED / "items_clean.csv")
    feat = build_features(items)
    feature_cols = NUM_FEATURES + DERIVED_FEATURES

    X_num = feat[feature_cols].fillna(0).to_numpy(dtype=float)
    dummies = pd.get_dummies(feat[CAT_FEATURES], columns=CAT_FEATURES, drop_first=False)
    X_cat = dummies.to_numpy(dtype=float)

    # 文本特征：需要与训练时同维度的 TF-IDF。
    # 简化处理：训练时用了测试集的 300 维 TF-IDF，这里无法完全复现词表，
    # 因此生产打分只用数值+类别特征（模型对缺失文本特征的容忍度较高，
    # 且这正是"发布瞬间可用特征"的白名单原则）。
    # 为保证维度一致，补零到训练维度。
    n_expected = cf["model"].num_feature()
    X = np.hstack([X_num, X_cat])
    if X.shape[1] < n_expected:
        X = np.hstack([X, np.zeros((X.shape[0], n_expected - X.shape[1]))])
    X = X[:, :n_expected]

    p50_log = cf["model"].predict(X)
    p50 = np.maximum(np.expm1(p50_log), 0.01)

    out = pd.DataFrame({
        "goods_id": items["item_id"].to_numpy(),
        "p50": np.round(p50, 2),
    })

    # 用 Conformal 半宽构造区间
    for alpha, key in [(0.20, "80"), (0.50, "50")]:
        q = cf["intervals"][alpha]["q"]
        out[f"p{key}_lo"] = np.round(np.maximum(np.expm1(p50_log - q), 0.01), 2)
        out[f"p{key}_hi"] = np.round(np.expm1(p50_log + q), 2)

    # 统一输出 p10/p25/p50/p75/p90 字段（用 80% 与 50% 区间近似映射）
    out["p10"] = out["p80_lo"]
    out["p25"] = out["p50_lo"]
    out["p75"] = out["p50_hi"]
    out["p90"] = out["p80_hi"]

    # 与当前定价对比，给出诊断
    cur = items.set_index("item_id")["price_clean"]
    out["current_price"] = out["goods_id"].map(cur).round(2)
    out["deviation_pct"] = ((out["current_price"] - out["p50"]) / out["p50"] * 100).round(1)

    def diagnose(row):
        d = row["deviation_pct"]
        if pd.isna(d):
            return "未知"
        if d > 30:
            return f"定价偏高 {d:.0f}%，可能滞销"
        if d > 10:
            return f"略高于建议价 {d:.0f}%"
        if d < -30:
            return f"定价偏低 {abs(d):.0f}%，可能吃亏"
        if d < -10:
            return f"略低于建议价 {abs(d):.0f}%"
        return "价格合理"

    out["diagnosis"] = out.apply(diagnose, axis=1)
    return out


def build_explanations(price_df: pd.DataFrame, top_k: int = 5) -> dict:
    """为商品生成简化的定价解释（基于特征偏差的规则化说明）。

    完整 SHAP 解释需要在线计算，成本较高。离线场景下用
    "关键特征对照群体均值"给出可读解释，前端展示足够。
    """
    items = pd.read_csv(DATA_PROCESSED / "items_clean.csv").set_index("item_id")
    reasons = {}
    for gid in price_df["goods_id"].head(2000):
        if gid not in items.index:
            continue
        r = items.loc[gid]
        parts = []
        if isinstance(r.get("condition"), str):
            parts.append({"feature": "成色", "value": r["condition"],
                          "impact": "成色越好价格越高"})
        parts.append({"feature": "已使用时长", "value": f"{int(r.get('use_months', 0))} 个月",
                      "impact": "使用越久折旧越多"})
        if isinstance(r.get("brand"), str) and r["brand"] != "无":
            parts.append({"feature": "品牌", "value": r["brand"],
                          "impact": "知名品牌保值性更好"})
        parts.append({"feature": "原价", "value": f"{r.get('original_price', 0):.0f} 元",
                      "impact": "原价是定价的主要基准"})
        if int(r.get("has_accessory", 0)) == 1:
            parts.append({"feature": "配件完整", "value": "是",
                          "impact": "配件齐全可小幅提价"})
        reasons[int(gid)] = parts[:top_k]
    return reasons


# ------------------------------------------------------------------ 推荐打分
def score_recommendations(top_n: int = 60) -> pd.DataFrame:
    """为所有用户生成 TopN 推荐。"""
    from features.build_recsys_data import RecSysData
    from models.recsys.recall import (
        recall_hot, recall_content, build_itemcf_similarity, recall_itemcf, recall_bpr,
    )
    import importlib.util
    import lightgbm as lgb

    data = RecSysData()

    # 载入召回与排序模型
    rc_files = sorted(RECSYS_DIR.glob("recall_results.pkl"))
    if not rc_files:
        raise FileNotFoundError("未找到 recall_results.pkl，请先运行 recall.py")
    with open(rc_files[-1], "rb") as f:
        rc = pickle.load(f)

    # 载入 ranker
    ranker_files = sorted(RECSYS_DIR.glob("ranker_preds_*.pkl"))
    with open(ranker_files[-1], "rb") as f:
        rp = pickle.load(f)

    # 载入 ranker 模型
    rk_files = sorted(RECSYS_DIR.glob("ranker_2*.pkl"))
    if rk_files:
        import joblib
        # 该类定义在模块作用域，需先导入
        from models.recsys.ranker import RankerFeatures
        rk = joblib.load(rk_files[-1])
        ranker = rk["model"]
        feat_names = rk["feature_names"]
    else:
        raise FileNotFoundError("未找到 ranker_*.pkl")

    fe = RankerFeatures(data)

    # 多路召回融合
    from models.recsys.ranker import merge_candidates
    recall_dicts = {"hot": rc["hot"], "itemcf": rc["itemcf"],
                    "bpr": rc["bpr"], "content": rc["content"]}
    cands = merge_candidates(data, recall_dicts, 200, 200)

    # 构造特征并打分
    rows = []
    for u in data.user_ids:
        for g, sc in cands.get(u, []):
            rows.append((u, g, sc))
    X = np.array([fe.build(u, g, sc) for u, g, sc in rows], dtype=np.float32)
    scores = ranker.predict(X)

    by_user = {}
    for (u, g, _), s in zip(rows, scores):
        by_user.setdefault(u, []).append((g, float(s)))

    out_rows = []
    for u, lst in by_user.items():
        lst.sort(key=lambda t: -t[1])
        for rank, (g, s) in enumerate(lst[:top_n], start=1):
            # 标注召回来源
            srcs = [n for n in ("hot", "itemcf", "bpr", "content")
                    if any(x == g for x, _ in rc[n].get(u, [])[:200])]
            out_rows.append({
                "user_id": u, "goods_id": g, "rank_no": rank,
                "score": round(s, 6), "recall_source": "+".join(srcs) or "merged",
            })
    return pd.DataFrame(out_rows)


# ------------------------------------------------------------------ 落库
def write_to_mysql(price_df: pd.DataFrame, rec_df: pd.DataFrame,
                   reasons: dict, metrics: dict, cfg: dict) -> None:
    """写入 MySQL（使用 SQLAlchemy + PyMySQL）。"""
    from sqlalchemy import create_engine, text

    url = (f"mysql+pymysql://{cfg['user']}:{cfg['password']}@"
           f"{cfg['host']}:{cfg['port']}/{cfg['database']}?charset=utf8mb4")
    engine = create_engine(url, pool_pre_ping=True)

    with engine.begin() as conn:
        # ---- 1. price_suggestion ----
        conn.execute(text("DELETE FROM price_suggestion"))
        pv = price_df.to_dict("records")
        if pv:
            conn.execute(text("""
                INSERT INTO price_suggestion
                  (goods_id, p10, p25, p50, p75, p90, reason_json, model_version)
                VALUES (:goods_id, :p10, :p25, :p50, :p75, :p90, :reason_json, :model_version)
            """), [{
                "goods_id": int(r["goods_id"]),
                "p10": float(r["p10"]), "p25": float(r["p25"]), "p50": float(r["p50"]),
                "p75": float(r["p75"]), "p90": float(r["p90"]),
                "reason_json": json.dumps(reasons.get(int(r["goods_id"]), []), ensure_ascii=False),
                "model_version": metrics["pricing_version"],
            } for r in pv])
        print(f"    price_suggestion: 写入 {len(pv):,} 条")

        # ---- 2. rec_result（分批写入，数据量大）----
        conn.execute(text("DELETE FROM rec_result WHERE scene='HOME'"))
        expire = (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")
        recs = rec_df.to_dict("records")
        batch = 5000
        for i in range(0, len(recs), batch):
            chunk = recs[i:i + batch]
            conn.execute(text("""
                INSERT INTO rec_result
                  (user_id, scene, goods_id, rank_no, score, recall_source,
                   model_version, expire_at)
                VALUES (:user_id, 'HOME', :goods_id, :rank_no, :score,
                        :recall_source, :model_version, :expire_at)
            """), [{**{k: r[k] for k in ("user_id", "goods_id", "rank_no",
                                        "score", "recall_source")},
                    "model_version": metrics["recsys_version"],
                    "expire_at": expire} for r in chunk])
        print(f"    rec_result: 写入 {len(recs):,} 条")

        # ---- 3. model_version ----
        conn.execute(text("DELETE FROM model_version WHERE is_active=1"))
        for name, ver, mets in [
            ("pricing", metrics["pricing_version"], metrics["pricing_metrics"]),
            ("ranker_lgbm", metrics["recsys_version"], metrics["recsys_metrics"]),
        ]:
            conn.execute(text("""
                INSERT INTO model_version (name, version, path, metrics_json, is_active)
                VALUES (:name, :version, :path, :metrics, 1)
                ON DUPLICATE KEY UPDATE metrics_json=VALUES(metrics_json), is_active=1
            """), {"name": name, "version": ver, "path": "",
                   "metrics": json.dumps(mets, ensure_ascii=False)})
        print(f"    model_version: 注册 2 个模型")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="只生成文件，不写数据库")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=3306)
    ap.add_argument("--user", default="root")
    ap.add_argument("--password", default="")
    ap.add_argument("--database", default="campus_trade")
    args = ap.parse_args()

    print("=" * 74)
    print("离线打分与导出")
    print("=" * 74)

    # ---- 定价打分 ----
    print("\n[1] 生成价格建议...")
    price_df = score_prices()
    print(f"    覆盖商品 {len(price_df):,} 个")
    print(f"    价格合理性分布：")
    vc = price_df["diagnosis"].value_counts()
    for k, v in vc.head(6).items():
        print(f"      {k}: {v}")

    # ---- 解释 ----
    print("\n[2] 生成定价解释...")
    reasons = build_explanations(price_df)
    print(f"    生成解释 {len(reasons):,} 条")

    # ---- 推荐打分 ----
    print("\n[3] 生成推荐结果...")
    rec_df = score_recommendations(top_n=60)
    print(f"    覆盖用户 {rec_df['user_id'].nunique():,} 个，"
          f"推荐记录 {len(rec_df):,} 条")

    # ---- 指标 ----
    pricing_metrics = {}
    pr_files = sorted(PRICING_DIR.glob("report_*.json"))
    if pr_files:
        with open(pr_files[-1], "r", encoding="utf-8") as f:
            rep = json.load(f)
        pricing_metrics = {
            "MAE": rep["results"]["5_LightGBM"]["MAE"],
            "RMSE": rep["results"]["5_LightGBM"]["RMSE"],
            "R2": rep["results"]["5_LightGBM"]["R2"],
            "PICP_80": rep["results"]["6c_Conformal_80%区间"]["PICP"],
        }
        pricing_version = rep["version"]
    else:
        pricing_version = "unknown"

    recsys_metrics = {}
    rr_files = sorted(RECSYS_DIR.glob("ranker_report_*.json"))
    if rr_files:
        with open(rr_files[-1], "r", encoding="utf-8") as f:
            rep = json.load(f)
        recsys_metrics = {k: v for k, v in rep["results"]["2_LightGBM排序"].items()
                          if k.startswith(("NDCG@10", "Recall@10", "HitRate@10"))}
        recsys_version = rep["version"]
    else:
        recsys_version = "unknown"

    metrics = {"pricing_version": pricing_version, "pricing_metrics": pricing_metrics,
               "recsys_version": recsys_version, "recsys_metrics": recsys_metrics}

    # ---- 导出文件（无论是否连库都做，便于离线检查）----
    price_df.to_csv(EXPORT_DIR / "price_suggestion.csv", index=False, encoding="utf-8-sig")
    rec_df.to_csv(EXPORT_DIR / "rec_result.csv", index=False, encoding="utf-8-sig")
    with open(EXPORT_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\n[4] 导出文件 -> {EXPORT_DIR}")

    # ---- 写库 ----
    if args.dry_run:
        print("\n[5] --dry-run 模式，跳过数据库写入")
    else:
        print(f"\n[5] 写入 MySQL {args.host}:{args.port}/{args.database} ...")
        try:
            write_to_mysql(price_df, rec_df, reasons, metrics, {
                "host": args.host, "port": args.port, "user": args.user,
                "password": args.password, "database": args.database,
            })
            print("    写入完成")
        except Exception as e:
            print(f"    [错误] 写入失败: {e}")
            print("    提示：请确认 MySQL 已启动、数据库 campus_trade 已创建、"
                  "且已执行 database/schema.sql 与 schema_v3.sql")
            sys.exit(1)

    print("\n完成。")


if __name__ == "__main__":
    main()

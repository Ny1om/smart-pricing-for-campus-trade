# -*- coding: utf-8 -*-
"""
特征工程（定价模块）

铁律：只使用**商品发布瞬间可获取**的信息。
严禁使用 view_count、最终是否售出、updated_at 等未来信息。
这一约束既是数据泄漏防护，也是模型上线可用的前提。

特征清单：
  类别型：category_id, brand, condition, item_tag
  数值型：original_price, use_months, image_count, seller_credit, publish_month
  派生型：price_ratio_in_cat（相对同品类均价）, monthly_depr_rate,
          cond_x_months（成色×使用时长的交互）
  文本型：title + description 的 TF-IDF（可选句向量）
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from config import ARTIFACTS, DATA_PROCESSED, RANDOM_SEED

# 类别特征（会做 ordinal / one-hot 编码）
CAT_FEATURES = ["category_id", "condition_rank", "item_tag"]
# 数值特征
NUM_FEATURES = [
    "original_price", "use_months", "image_count", "seller_credit",
    "publish_month", "has_accessory", "title_len", "desc_len",
]
# 派生特征
DERIVED_FEATURES = [
    "log_original_price", "price_ratio_in_cat", "monthly_depr_rate",
    "cond_x_months", "is_new", "brand_known",
]
# 目标
TARGET = "price_clean"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """构造基础特征（不含文本向量）。"""
    out = df.copy()

    # ---- 文本长度特征 ----
    out["title_len"] = out["title"].fillna("").str.len()
    out["desc_len"] = out["description"].fillna("").str.len()

    # ---- 对数原价（价格呈长尾，取对数后更接近正态）----
    out["log_original_price"] = np.log1p(out["original_price"])

    # ---- 相对同品类原价水平 ----
    cat_mean = out.groupby("category_id")["original_price"].transform("mean")
    out["price_ratio_in_cat"] = out["original_price"] / cat_mean

    # ---- 月折旧率代理：使用时长 / 原价 ----
    out["monthly_depr_rate"] = out["use_months"] / (out["original_price"] + 1)

    # ---- 成色 × 使用时长 交互 ----
    out["cond_x_months"] = out["condition_rank"] * out["use_months"]

    # ---- 是否全新 ----
    out["is_new"] = (out["condition_rank"] == 0).astype(int)

    # ---- 品牌是否已知 ----
    out["brand_known"] = (out["brand"] != "无").astype(int)

    # ---- 未知品牌统一编码 ----
    out["brand"] = out["brand"].fillna("无").replace("", "无")

    return out


def build_text_features(
    train_text: pd.Series, test_text: pd.Series, max_features: int = 300,
    vectorizer_path=None,
) -> tuple[np.ndarray, np.ndarray, TfidfVectorizer]:
    """TF-IDF 文本特征。

    重要：vectorizer 只在训练集上 fit，避免测试集词汇泄漏。
    并且**持久化词表**（vectorizer_path），使在线推理可以加载同一套词表，
    消除训练-服务偏斜（training-serving skew）。

    修复历史缺陷：早期版本 fit 完即丢弃 vectorizer，导致在线推理无法复现
    同一特征空间，只能补零（见 service/main.py 的 build_price_features）。
    """
    import joblib

    vec = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=3,
        token_pattern=r"(?u)\b\w+\b",   # 中文按字符/词块切分
    )
    X_train = vec.fit_transform(train_text.fillna(""))
    X_test = vec.transform(test_text.fillna(""))

    # 持久化词表与 idf 权重，供在线推理复用
    if vectorizer_path is not None:
        from pathlib import Path
        Path(vectorizer_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(vec, vectorizer_path)
        print(f"    TF-IDF 词表已保存 -> {vectorizer_path}（{len(vec.vocabulary_)} 个特征）")

    return X_train.toarray(), X_test.toarray(), vec


def split_time_aware(
    df: pd.DataFrame, test_size: float = 0.2, seed: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """时间感知切分。

    days_ago 越大表示发布越早。用较早的数据训练、较新的数据测试，
    模拟"用历史数据预测未来商品"的真实上线场景。

    这是本项目防数据泄漏的关键设计之一。
    """
    df_sorted = df.sort_values("days_ago", ascending=False).reset_index(drop=True)
    n_test = int(len(df_sorted) * test_size)
    train = df_sorted.iloc[: len(df_sorted) - n_test].copy()
    test = df_sorted.iloc[len(df_sorted) - n_test:].copy()
    return train.reset_index(drop=True), test.reset_index(drop=True)


def prepare_dataset(use_text: bool = True, test_size: float = 0.2):
    """完整的数据准备流程。

    Returns
    -------
    dict，包含 X_train, X_test, y_train, y_test, feature_names, 以及原始 df
    """
    src = DATA_PROCESSED / "items_clean.csv"
    df = pd.read_csv(src)
    df = build_features(df)

    train_df, test_df = split_time_aware(df, test_size=test_size)

    feature_cols = NUM_FEATURES + DERIVED_FEATURES

    X_train = train_df[feature_cols].fillna(0).to_numpy(dtype=float)
    X_test = test_df[feature_cols].fillna(0).to_numpy(dtype=float)
    feature_names = list(feature_cols)

    # 类别特征 one-hot。
    # 修复缺陷：早期版本对 concat(train, test) 整体做 get_dummies，
    # 列集合依赖测试集，导致在线推理无法复现同一列空间。
    # 正确做法：只在训练集上确定列集合（categories），测试集按该列集合对齐，
    # 并把列顺序持久化为 schema，供在线推理加载。
    dummies_train = pd.get_dummies(train_df[CAT_FEATURES], columns=CAT_FEATURES,
                                   drop_first=False)
    cat_names = list(dummies_train.columns)
    dummies_test = pd.get_dummies(test_df[CAT_FEATURES], columns=CAT_FEATURES,
                                  drop_first=False)
    # 对齐列（测试集可能缺少某些类别 / 多出未见类别）
    dummies_test = dummies_test.reindex(columns=cat_names, fill_value=0)

    cat_train = dummies_train.to_numpy(dtype=float)
    cat_test = dummies_test.to_numpy(dtype=float)

    X_train = np.hstack([X_train, cat_train])
    X_test = np.hstack([X_test, cat_test])
    feature_names = feature_names + cat_names

    # 文本特征
    if use_text:
        txt_train, txt_test, _ = build_text_features(
            train_df["title"], test_df["title"],
            vectorizer_path=ARTIFACTS / "pricing" / "tfidf_vectorizer.pkl",
        )
        X_train = np.hstack([X_train, txt_train])
        X_test = np.hstack([X_test, txt_test])
        feature_names = feature_names + [f"tfidf_{i}" for i in range(txt_train.shape[1])]

    # ---- 持久化特征 schema（供在线推理严格对齐，消除训练-服务偏斜）----
    import json as _json
    schema = {
        "numeric_features": NUM_FEATURES + DERIVED_FEATURES,
        "categorical_columns": cat_names,
        "cat_features": CAT_FEATURES,
        "use_text": use_text,
        "n_features": int(X_train.shape[1]),
        "feature_names": feature_names,
    }
    schema_dir = ARTIFACTS / "pricing"
    schema_dir.mkdir(parents=True, exist_ok=True)
    with open(schema_dir / "feature_schema.json", "w", encoding="utf-8") as fh:
        _json.dump(schema, fh, ensure_ascii=False, indent=2)
    print(f"    特征 schema 已保存 -> {schema_dir / 'feature_schema.json'}")

    y_train = train_df[TARGET].to_numpy(dtype=float)
    y_test = test_df[TARGET].to_numpy(dtype=float)

    return {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "feature_names": feature_names,
        "cat_columns": cat_names,
        "train_df": train_df, "test_df": test_df,
    }


def main() -> None:
    data = prepare_dataset(use_text=True)
    print("=" * 68)
    print("特征工程结果（定价模块）")
    print("=" * 68)
    print(f"训练集: {data['X_train'].shape}  测试集: {data['X_test'].shape}")
    print(f"特征总数: {len(data['feature_names'])}")
    print(f"  - 数值+派生: {len(NUM_FEATURES) + len(DERIVED_FEATURES)}")
    print(f"  - 类别 one-hot + 文本 TF-IDF: {len(data['feature_names']) - len(NUM_FEATURES) - len(DERIVED_FEATURES)}")
    print(f"\n目标统计：")
    print(f"  训练集价格: mean={data['y_train'].mean():.2f}, median={np.median(data['y_train']):.2f}")
    print(f"  测试集价格: mean={data['y_test'].mean():.2f}, median={np.median(data['y_test']):.2f}")
    print(f"\n非文本特征名: {NUM_FEATURES + DERIVED_FEATURES}")


if __name__ == "__main__":
    main()

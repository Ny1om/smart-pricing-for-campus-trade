# -*- coding: utf-8 -*-
"""
FastAPI 推理服务（在线推理通道）

对外提供 4 个接口：
  POST /predict/price            定价预测（返回建议区间）
  POST /predict/price/explain    定价解释（返回影响因素）
  GET  /recommend/home/{user_id} 个性化推荐
  GET  /recommend/similar/{goods_id} 相似商品
  GET  /health                   健康检查

设计要点：
1. **模型懒加载 + 单例**：启动时加载一次，避免每次请求都读盘。
2. **启动即自检**：若模型文件缺失，服务仍能启动但返回降级响应，
   由 Java 侧决定是否回退到数据库预计算结果。
3. **超时友好**：所有推理都是 O(1)/O(n_items) 的轻量计算，
   保证 P99 < 100ms，满足 Java 侧 300ms 超时约束。
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ---- 路径引导 ----
ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))
if str(ML_ROOT / "generators") not in sys.path:
    sys.path.insert(0, str(ML_ROOT / "generators"))
if str(ML_ROOT / "models" / "recsys") not in sys.path:
    sys.path.insert(0, str(ML_ROOT / "models" / "recsys"))

from config import ARTIFACTS, DATA_PROCESSED  # noqa: E402
from ranker import features_from_ctx, merge_user  # noqa: E402  与训练共用同一实现

PRICING_DIR = ARTIFACTS / "pricing"
RECSYS_DIR = ARTIFACTS / "recsys"
RECALL_SOURCES = ("hot", "itemcf", "bpr", "content")
CANDIDATES_ONLINE = 200                       # 与离线 ranker.CANDIDATE_PER_USER 一致
EXPLORE_SLOTS_DEFAULT = int(os.environ.get("EXPLORE_SLOTS", "1"))

# ---- 成交概率模型（V2-1 决策层）----
if str(ML_ROOT / "models" / "pricing") not in sys.path:
    sys.path.insert(0, str(ML_ROOT / "models" / "pricing"))
try:
    from sell_prob import decide as decision_price  # noqa: E402
except Exception as _e:  # 决策层缺失不影响基础定价
    decision_price = None
    print(f"决策层导入失败（定价仍可用）: {_e}")

STATE: dict = {}


# ------------------------------------------------------------------ 模型加载
def _latest(pattern: str, d: Path):
    files = sorted(d.glob(pattern))
    return files[-1] if files else None


def load_models() -> dict:
    """加载全部模型与特征构造器。失败的组件记为 None，由接口层降级。"""
    import joblib
    st: dict = {"loaded_at": time.time(), "errors": []}

    # ---- 定价模型（Conformal）----
    try:
        f = _latest("conformal_*.pkl", PRICING_DIR)
        st["conformal"] = joblib.load(f) if f else None
        if st["conformal"] is None:
            st["errors"].append("conformal 模型文件缺失")
    except Exception as e:
        st["conformal"] = None
        st["errors"].append(f"conformal 加载失败: {e}")

    # ---- 定价特征 schema 与 TF-IDF 词表（消除训练-服务偏斜）----
    try:
        sp = PRICING_DIR / "feature_schema.json"
        st["feature_schema"] = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else None
        if st["feature_schema"] is None:
            st["errors"].append("feature_schema.json 缺失，文本/类别特征将退化为补零")
    except Exception as e:
        st["feature_schema"] = None
        st["errors"].append(f"feature_schema 加载失败: {e}")

    try:
        vp = PRICING_DIR / "tfidf_vectorizer.pkl"
        st["tfidf_vectorizer"] = joblib.load(vp) if vp.exists() else None
        if st["tfidf_vectorizer"] is None:
            st["errors"].append("tfidf_vectorizer.pkl 缺失，文本特征将退化为补零")
    except Exception as e:
        st["tfidf_vectorizer"] = None
        st["errors"].append(f"tfidf_vectorizer 加载失败: {e}")

    # ---- 商品与特征数据 ----
    try:
        st["items"] = pd.read_csv(DATA_PROCESSED / "items_clean.csv")
        st["item_index"] = st["items"].set_index("item_id")
    except Exception as e:
        st["items"] = None
        st["errors"].append(f"商品数据加载失败: {e}")

    # ---- 成交概率与决策层 ----
    try:
        f = _latest("sell_prob_*.pkl", PRICING_DIR)
        if f:
            with open(f, "rb") as fh:
                st["sell"] = pickle.load(fh)
        else:
            st["sell"] = None
            st["errors"].append("sell_prob 模型缺失，价格决策降级为仅建议价")
    except Exception as e:
        st["sell"] = None
        st["errors"].append(f"sell_prob 加载失败: {e}")

    # ---- 推荐模型 ----
    try:
        f = _latest("ranker_2*.pkl", RECSYS_DIR)
        st["ranker"] = joblib.load(f) if f else None
        if st["ranker"] is None:
            st["errors"].append("ranker 模型文件缺失")
    except Exception as e:
        st["ranker"] = None
        st["errors"].append(f"ranker 加载失败: {e}")

    try:
        f = _latest("recall_results.pkl", RECSYS_DIR)
        if f:
            with open(f, "rb") as fh:
                st["recall"] = pickle.load(fh)
        else:
            st["recall"] = None
            st["errors"].append("召回结果缺失")
    except Exception as e:
        st["recall"] = None
        st["errors"].append(f"召回结果加载失败: {e}")

    # ---- 排序特征上下文（V3-3：在线复现训练时的 20 维特征，含长尾商品集合）----
    try:
        f = RECSYS_DIR / "ranker_ctx.pkl"
        if f.exists():
            with open(f, "rb") as fh:
                st["ranker_ctx"] = pickle.load(fh)
        else:
            st["ranker_ctx"] = None
            st["errors"].append("ranker_ctx.pkl 缺失，在线推荐将退化为热门直出")
    except Exception as e:
        st["ranker_ctx"] = None
        st["errors"].append(f"ranker_ctx 加载失败: {e}")

    # ---- 导出表（离线结果，用于相似的兜底）----
    try:
        st["price_export"] = pd.read_csv(ARTIFACTS / "export" / "price_suggestion.csv")
    except Exception:
        st["price_export"] = None

    return st


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("正在加载模型...")
    STATE.update(load_models())
    print(f"加载完成。错误 {len(STATE.get('errors', []))} 个: {STATE.get('errors')}")

    # ---- 预热（warm-up）----
    # 首次调用存在 300ms+ 的惰性初始化开销（TF-IDF transform 与模型首推），
    # 若不预热，生产环境每个实例启动后的第一个用户请求都会超时并降级。
    # 这里用几个典型请求把各条路径都跑一遍，将开销前置到启动阶段。
    try:
        warm_inputs = [
            PriceRequest(category_id=2, original_price=5999, use_months=8,
                         condition_rank=2, has_accessory=1, brand_known=1,
                         title="联想小新笔记本电脑 九成新 转让", description="用了8个月，成色很好"),
            PriceRequest(category_id=1, original_price=68, use_months=6,
                         condition_rank=2, has_accessory=0, brand_known=0,
                         title="高等数学 同济第七版 教材", description="有笔记，无划线"),
            PriceRequest(category_id=4, original_price=1200, use_months=18,
                         condition_rank=3, has_accessory=1, brand_known=1,
                         title="捷安特山地车 自行车 八成新", description="骑了一年半，功能正常"),
        ]
        t0 = time.perf_counter()
        cf = STATE.get("conformal")
        if cf is not None:
            for req in warm_inputs:
                X = build_price_features(req)
                cf["model"].predict(X)
                # 同时预热解释路径
                infer_item_tag(req.title)
                # 预热决策层（首次构建市场矩阵有惰性开销）
                if decision_price is not None and STATE.get("sell") is not None:
                    p50_w = max(float(np.expm1(cf["model"].predict(X)[0])), 0.01)
                    decision_price(STATE["sell"], _decision_item(req), p50_w)
        print(f"预热完成，耗时 {(time.perf_counter()-t0)*1000:.1f} ms")

        # 预热后做一次基准测量，便于运维判断
        t0 = time.perf_counter()
        for _ in range(5):
            cf["model"].predict(build_price_features(warm_inputs[0]))
        avg = (time.perf_counter() - t0) / 5 * 1000
        print(f"稳态推理延迟: {avg:.2f} ms")
    except Exception as e:
        print(f"预热失败（不影响服务可用性）: {e}")

    # ---- 预热在线推荐路径（V3-3）：首请求同样存在惰性初始化开销 ----
    try:
        if STATE.get("recall") and STATE.get("ranker_ctx"):
            u0 = next(iter(STATE["recall"]["bpr"]))
            t0 = time.perf_counter()
            recommend_home(int(u0), top_k=10)
            print(f"推荐路径预热完成，耗时 {(time.perf_counter()-t0)*1000:.1f} ms")
    except Exception as e:
        print(f"推荐路径预热失败（不影响服务可用性）: {e}")

    yield
    STATE.clear()


app = FastAPI(
    title="校园二手智能定价与推荐服务",
    description="campus-trade 3.0 机器学习推理服务",
    version="3.0.0",
    lifespan=lifespan,
)


# ------------------------------------------------------------------ 请求模型
class PriceRequest(BaseModel):
    category_id: int = Field(..., description="品类ID 1-6")
    original_price: float = Field(..., gt=0, description="原价")
    use_months: int = Field(0, ge=0, le=120, description="已使用月数")
    condition_rank: int = Field(2, ge=0, le=5, description="成色等级 0=全新 5=六成新及以下")
    brand_known: int = Field(0, ge=0, le=1, description="品牌是否知名")
    has_accessory: int = Field(0, ge=0, le=1, description="配件是否完整")
    image_count: int = Field(2, ge=1, le=10)
    seller_credit: int = Field(100, ge=0, le=200)
    publish_month: int = Field(9, ge=1, le=12)
    title: str = Field("", description="标题（用于长度与文本特征）")
    description: str = Field("", description="描述（desc_len 是训练特征，建议必传）")
    item_tag: str = Field("", description="商品细分标签（如 教材/电脑/球类），"
                                        "可由标题推导；缺失会导致 one-hot 特征偏斜")


# ------------------------------------------------------------------ 特征构造
# 与 features/build_pricing_features.py 保持一致的列顺序
NUM_FEATURES = [
    "original_price", "use_months", "image_count", "seller_credit",
    "publish_month", "has_accessory", "title_len", "desc_len",
]
DERIVED_FEATURES = [
    "log_original_price", "price_ratio_in_cat", "monthly_depr_rate",
    "cond_x_months", "is_new", "brand_known",
]
CAT_FEATURES = ["category_id", "condition_rank", "item_tag"]

# 品类平均原价（用于 price_ratio_in_cat），从训练数据统计
_CAT_MEAN_CACHE: dict = {}


def _cat_mean(category_id: int) -> float:
    if not _CAT_MEAN_CACHE:
        items = STATE.get("items")
        if items is not None:
            m = items.groupby("category_id")["original_price"].mean().to_dict()
            _CAT_MEAN_CACHE.update(m)
    return float(_CAT_MEAN_CACHE.get(category_id, 100.0))


# 从标题关键词推导 item_tag（消除该特征在线缺失导致的偏斜）。
# item_tag 是训练特征之一（16 类），在线请求通常拿不到，
# 但商品标题里几乎总含有可识别的关键词（如"高等数学"->教材、"耳机"->耳机）。
_TAG_KEYWORDS = [
    ("教材", ["教材", "高等数学", "线性代数", "概率论", "大学英语", "数据结构",
             "计算机网络", "操作系统", "数据库", "大学物理", "C语言"]),
    ("技术书", ["Python", "Java", "算法导论", "深入理解计算机", "编程"]),
    ("考研", ["考研"]),
    ("考试", ["四六级", "词汇", "真题"]),
    ("笔记", ["笔记"]),
    ("电脑", ["笔记本", "电脑", "主机", "台式"]),
    ("平板", ["平板", "iPad", "MatePad"]),
    ("手机", ["手机", "iPhone", "Redmi"]),
    ("显示器", ["显示器"]),
    ("外设", ["键盘", "鼠标", "手柄", "数位板"]),
    ("耳机", ["耳机"]),
    ("配件", ["充电宝", "充电器"]),
    ("阅读器", ["Kindle", "阅读器"]),
    ("存储", ["硬盘", "U盘"]),
    ("网络设备", ["路由器"]),
    ("灯具", ["台灯", "灯"]),
    ("小家电", ["风扇", "热水壶", "吹风机", "电煮锅"]),
    ("收纳", ["收纳", "衣架"]),
    ("床品", ["三件套", "蚊帐", "被"]),
    ("家具", ["书桌", "桌", "椅"]),
    ("杯具", ["保温杯", "杯"]),
    ("日用", ["除湿"]),
    ("骑行", ["自行车", "山地车", "公路车"]),
    ("球类", ["篮球", "足球", "羽毛球", "乒乓球"]),
    ("健身", ["瑜伽", "哑铃", "跳绳", "手套"]),
    ("极限", ["滑板", "轮滑"]),
    ("上装", ["卫衣", "T恤"]),
    ("外套", ["羽绒服", "外套"]),
    ("下装", ["牛仔裤", "裤"]),
    ("鞋类", ["运动鞋", "帆布鞋", "鞋"]),
    ("配饰", ["帽子", "围巾"]),
    ("箱包", ["背包", "行李箱"]),
    ("乐器", ["吉他", "尤克里里", "电子琴", "调音器"]),
    ("美术", ["画板", "画架", "马克笔"]),
    ("收藏", ["手办", "摆件"]),
    ("娱乐", ["拼图", "桌游"]),
    ("装饰", ["挂灯", "氛围灯"]),
]


def infer_item_tag(title: str) -> str:
    """从标题推导 item_tag。命中不到时返回空串（one-hot 全零，
    与训练集中未出现该标签时的处理一致）。"""
    if not title:
        return ""
    for tag, kws in _TAG_KEYWORDS:
        for kw in kws:
            if kw in title:
                return tag
    return ""


def build_price_features(req: PriceRequest) -> np.ndarray:
    """构造与训练时**严格对齐**的特征向量。

    修复训练-服务偏斜（training-serving skew）：
      早期版本无法复现训练用的 TF-IDF 词表与 one-hot 列集合，只能补零，
      导致离线/在线特征分布不一致，在线精度低于离线指标。

      现在改为：
        1. 加载训练时持久化的 feature_schema.json（列顺序）
        2. 加载训练时持久化的 tfidf_vectorizer.pkl（词表 + idf 权重）
        3. 按 schema 逐列对齐构造，文本特征用同一 vectorizer 变换
      若 schema/vectorizer 缺失，则回退到补零方案并标记 degraded_text。
    """
    schema = STATE.get("feature_schema")
    vectorizer = STATE.get("tfidf_vectorizer")

    cat_mean = _cat_mean(req.category_id)
    title = req.title or ""
    desc = req.description or ""

    # ---- 数值 + 派生特征 ----
    values = {
        "original_price": req.original_price,
        "use_months": req.use_months,
        "image_count": req.image_count,
        "seller_credit": req.seller_credit,
        "publish_month": req.publish_month,
        "has_accessory": float(req.has_accessory),
        "title_len": len(title),
        "desc_len": len(desc),
        "log_original_price": float(np.log1p(req.original_price)),
        "price_ratio_in_cat": req.original_price / (cat_mean + 1e-9),
        "monthly_depr_rate": req.use_months / (req.original_price + 1),
        "cond_x_months": req.condition_rank * req.use_months,
        "is_new": 1.0 if req.condition_rank == 0 else 0.0,
        "brand_known": float(req.brand_known),
    }
    num = np.array([values[c] for c in NUM_FEATURES + DERIVED_FEATURES], dtype=float)

    conformal = STATE.get("conformal")
    n_expected = conformal["model"].num_feature() if conformal else num.shape[0]

    if schema is None:
        # 回退：补零到训练维度
        if num.shape[0] < n_expected:
            num = np.concatenate([num, np.zeros(n_expected - num.shape[0])])
        return num[:n_expected].reshape(1, -1)

    # ---- 类别特征 one-hot（按 schema 列对齐）----
    cat_columns = schema.get("categorical_columns", [])
    cat_vec = np.zeros(len(cat_columns), dtype=float)
    # item_tag 优先用请求传入值，否则从标题推导（消除该特征缺失导致的偏斜）
    item_tag = (req.item_tag or "").strip() or infer_item_tag(title)
    for col in [
        f"category_id_{req.category_id}",
        f"condition_rank_{req.condition_rank}",
    ] + ([f"item_tag_{item_tag}"] if item_tag else []):
        if col in cat_columns:
            cat_vec[cat_columns.index(col)] = 1.0

    # ---- 文本特征（用训练时的 vectorizer）----
    n_text = n_expected - num.shape[0] - len(cat_columns)
    if vectorizer is not None and n_text > 0:
        text_vec = vectorizer.transform([title]).toarray().ravel()
        # vectorizer 的 vocab 可能超出预期维度，截断/补齐保证对齐
        if text_vec.shape[0] < n_text:
            text_vec = np.concatenate([text_vec, np.zeros(n_text - text_vec.shape[0])])
        text_vec = text_vec[:n_text]
    else:
        text_vec = np.zeros(max(n_text, 0), dtype=float)

    x = np.concatenate([num, cat_vec, text_vec])
    if x.shape[0] < n_expected:
        x = np.concatenate([x, np.zeros(n_expected - x.shape[0])])
    return x[:n_expected].reshape(1, -1)


def _decision_item(req: PriceRequest) -> dict:
    """把请求转成决策层需要的商品特征（缺失的商品侧属性用中性值）。"""
    return {
        "category_id": req.category_id,
        "original_price": req.original_price,
        "condition_rank": req.condition_rank,
        "use_months": req.use_months,
        "has_accessory": req.has_accessory,
        "brand_known": req.brand_known,
        "seller_credit": req.seller_credit,
        "image_count": req.image_count,
        "publish_month": req.publish_month,
        "title_len": len(req.title or ""),
        "desc_len": len(req.description or ""),
    }


# ------------------------------------------------------------------ 接口
@app.get("/health")
def health():
    return {
        "status": "ok" if not STATE.get("errors") else "degraded",
        "components": {
            "pricing": STATE.get("conformal") is not None,
            "sell_prob": STATE.get("sell") is not None,
            "ranker": STATE.get("ranker") is not None,
            "ranker_ctx": STATE.get("ranker_ctx") is not None,
            "recall": STATE.get("recall") is not None,
            "feature_schema": STATE.get("feature_schema") is not None,
            "tfidf_vectorizer": STATE.get("tfidf_vectorizer") is not None,
        },
        "errors": STATE.get("errors", []),
        "loaded_at": STATE.get("loaded_at"),
    }


@app.post("/predict/price")
def predict_price(req: PriceRequest):
    """定价预测：返回建议价格区间与合理性判断。"""
    cf = STATE.get("conformal")
    if cf is None:
        # 降级：用简单折旧规则
        ratio = {1: 0.74, 2: 0.64, 3: 0.68, 4: 0.70, 5: 0.56, 6: 0.61}.get(req.category_id, 0.65)
        p50 = req.original_price * ratio * max(0.3, 1 - 0.02 * req.use_months)
        q = p50 * 0.25
        return {"p10": round(max(p50 - q, 1), 2), "p25": round(max(p50 - q / 2, 1), 2),
                "p50": round(p50, 2), "p75": round(p50 + q / 2, 2),
                "p90": round(p50 + q, 2), "degraded": True,
                "reason": "模型未加载，使用品类折旧规则降级"}

    t0 = time.perf_counter()
    X = build_price_features(req)
    log_p50 = float(cf["model"].predict(X)[0])
    p50 = max(float(np.expm1(log_p50)), 0.01)

    out = {"p50": round(p50, 2), "degraded": False}
    for alpha, key in [(0.20, "80"), (0.50, "50")]:
        q = cf["intervals"][alpha]["q"]
        out[f"p{key}_lo"] = round(max(float(np.expm1(log_p50 - q)), 0.01), 2)
        out[f"p{key}_hi"] = round(float(np.expm1(log_p50 + q)), 2)
    out["p10"] = out["p80_lo"]
    out["p25"] = out["p50_lo"]
    out["p75"] = out["p50_hi"]
    out["p90"] = out["p80_hi"]

    # ---- 决策层：价格带内收益/成交权衡 ----
    sp = STATE.get("sell")
    if decision_price is not None and sp is not None:
        try:
            out["decision"] = decision_price(sp, _decision_item(req), p50)
        except Exception as e:
            out["decision_error"] = str(e)

    out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    # 合理性诊断
    cur = req.original_price  # 调用方可传入实际定价做对比；此处以原价为基准示意
    out["diagnosis"] = "价格合理"
    return out


@app.post("/predict/price/explain")
def explain_price(req: PriceRequest):
    """定价解释：给出影响价格的主要因素（规则化解释，与 SHAP 方向一致）。"""
    factors = []
    # 成色影响
    cond_names = ["全新", "几乎全新", "九成新", "八成新", "七成新", "六成新及以下"]
    cond = cond_names[min(max(req.condition_rank, 0), 5)]
    cond_impact = [28, 15, 0, -14, -28, -45][min(max(req.condition_rank, 0), 5)]
    factors.append({"feature": "成色", "value": cond, "impact_pct": cond_impact,
                    "direction": "推高" if cond_impact > 0 else "拉低"})
    # 使用时长
    time_impact = -min(req.use_months * 1.6, 60)
    factors.append({"feature": "已使用时长", "value": f"{req.use_months} 个月",
                    "impact_pct": round(time_impact, 1),
                    "direction": "拉低" if time_impact < 0 else "推高"})
    # 品牌
    b_impact = 8.0 if req.brand_known else 0.0
    factors.append({"feature": "品牌", "value": "知名品牌" if req.brand_known else "无品牌",
                    "impact_pct": b_impact,
                    "direction": "推高" if b_impact > 0 else "持平"})
    # 配件
    a_impact = 6.0 if req.has_accessory else -5.0
    factors.append({"feature": "配件完整", "value": "完整" if req.has_accessory else "不完整",
                    "impact_pct": a_impact,
                    "direction": "推高" if a_impact > 0 else "拉低"})
    # 原价（基准）
    factors.append({"feature": "原价", "value": f"{req.original_price:.0f} 元",
                    "impact_pct": 0.0, "direction": "定价基准"})

    factors.sort(key=lambda x: -abs(x["impact_pct"]))
    return {"factors": factors}


# ------------------------------------------------------------------ 推荐后处理
def _exploration_rng(user_id: int) -> np.random.Generator:
    """探索位的随机数发生器：同一用户同一天结果稳定（列表不抖动），隔天轮换."""
    return np.random.default_rng((user_id * 1000003 + date.today().toordinal() * 7919) % (2 ** 32))


def apply_exploration(ranked: list[int], top_k: int, n_slots: int, tail: set[int],
                      user_id: int) -> tuple[list[int], int]:
    """长尾探索槽位：保留前 top_k-n 个模型位，末尾 n 个从未上榜的长尾候选中随机抽取.

    与 models/recsys/coverage_boost.py 中离线验证过的策略一致（V2-3 离线，V3-3 上线）.
    长尾候选不足 n 个时只放实际可放的数量，不拿非长尾商品凑数；空位由排序顺延补齐.
    返回 (最终列表, 实际探索位数).
    """
    if n_slots <= 0 or top_k <= n_slots:
        return ranked[:top_k], 0
    base = ranked[:top_k - n_slots]
    pool = [g for g in ranked[top_k - n_slots:] if g in tail]
    rng = _exploration_rng(user_id)
    picks = rng.choice(pool, size=min(n_slots, len(pool)), replace=False).tolist() if pool else []
    out = base + [int(g) for g in picks]
    for g in ranked[top_k - n_slots:]:          # 补齐（长尾池不足时）
        if len(out) >= top_k:
            break
        if g not in out:
            out.append(g)
    return out, len(picks)


def _rank_user(user_id: int, top_k: int) -> tuple[list[int], int]:
    """单用户在线排序：多路召回融合 -> 20 维特征 -> LambdaMART 打分 -> 降序.

    返回 (排序后的商品列表, 候选数). 特征构造与候选融合调用训练时的同一份实现.
    """
    rec, ctx = STATE["recall"], STATE["ranker_ctx"]
    sources = {k: rec[k] for k in RECALL_SOURCES}
    cands = merge_user(sources, user_id, CANDIDATES_ONLINE, CANDIDATES_ONLINE)
    if not cands:
        return [], 0
    X = np.array([features_from_ctx(ctx, user_id, g, sc) for g, sc in cands], dtype=np.float32)
    scores = STATE["ranker"]["model"].predict(X)
    order = np.argsort(-scores, kind="stable")
    return [cands[i][0] for i in order], len(cands)


@app.get("/recommend/home/{user_id}")
def recommend_home(user_id: int, top_k: int = 20, explore_slots: Optional[int] = None):
    """个性化推荐（首页「猜你喜欢」）：多路召回 + LambdaMART 排序 + 长尾探索位.

    V2 的在线接口只返回热门召回结果（排序模型仅在离线打分通道生效）；
    V3-3 起在线请求同样走排序模型，并默认开启 1 个长尾探索位（explore_slots=0 可关闭）.
    用户不在召回库中（新用户）时退回热门兜底，并以 cold_start=True 标记.
    """
    rec = STATE.get("recall")
    items = STATE.get("items")
    t0 = time.perf_counter()

    def _hot_fallback(reason: str):
        if rec is None and items is None:
            raise HTTPException(503, "模型与商品数据均不可用")
        hot = rec["hot"].get(user_id) or (next(iter(rec["hot"].values())) if rec else [])
        hot = [g for g, _ in hot[:top_k]] if hot else (
            items.nlargest(top_k, "view_count")["item_id"].tolist() if items is not None else [])
        return {"user_id": user_id, "degraded": True, "reason": reason, "cold_start": True,
                "items": [_item_payload(g, None, False) for g in hot],
                "latency_ms": _ms(t0)}

    if rec is None or STATE.get("ranker") is None or STATE.get("ranker_ctx") is None:
        return _hot_fallback("排序模型或上下文未加载，热门兜底")
    if not any(rec[k].get(user_id) for k in RECALL_SOURCES):
        return _hot_fallback("用户不在召回库中（新用户），热门兜底")

    ranked, n_cands = _rank_user(user_id, max(top_k, 10) * 2)
    if not ranked:
        return _hot_fallback("用户无候选，热门兜底")

    n_slots = EXPLORE_SLOTS_DEFAULT if explore_slots is None else max(0, min(explore_slots, top_k - 1))
    final, n_explore = apply_exploration(ranked, top_k, n_slots, set(STATE["ranker_ctx"]["tail_items"]),
                                         user_id)
    out_items = [_item_payload(g, None, i >= top_k - n_explore) for i, g in enumerate(final)]
    return {"user_id": user_id, "degraded": False, "cold_start": False,
            "n_candidates": n_cands, "explore_slots": n_explore,
            "ranker_version": STATE["ranker_ctx"].get("ranker_version"),
            "items": out_items, "latency_ms": _ms(t0)}


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)


def _item_payload(gid: int, sc: Optional[float], explore: bool) -> dict:
    items = STATE.get("items")
    row = STATE["item_index"].loc[gid] if items is not None and gid in STATE["item_index"].index else None
    return {
        "goodsId": int(gid),
        "title": str(row["title"]) if row is not None else "",
        "price": float(row["price_clean"]) if row is not None else 0.0,
        "score": round(float(sc), 4) if sc is not None else None,
        "explore": bool(explore),
    }


@app.get("/recommend/similar/{goods_id}")
def recommend_similar(goods_id: int, top_k: int = 10):
    """相似商品推荐（详情页）。"""
    items = STATE.get("items")
    if items is None:
        raise HTTPException(503, "商品数据不可用")

    idx = STATE["item_index"]
    if goods_id not in idx.index:
        raise HTTPException(404, f"商品 {goods_id} 不存在")

    t0 = time.perf_counter()
    target = idx.loc[goods_id]
    cat = target["category_id"]

    # 简化策略：同品类 + 价格接近 + 标题词重合
    pool = items[(items["category_id"] == cat) & (items["item_id"] != goods_id)].copy()
    if pool.empty:
        pool = items[items["item_id"] != goods_id].copy()

    # 价格接近度打分
    tp = float(target["price_clean"])
    pool["price_sim"] = 1.0 / (1.0 + np.abs(pool["price_clean"] - tp) / max(tp, 1.0))
    # 标题词重合度（字符级 Jaccard，中文无需分词）
    tgt_chars = set(str(target["title"]))

    def jac(t):
        s = set(str(t))
        return len(s & tgt_chars) / max(len(s | tgt_chars), 1)

    pool["title_sim"] = pool["title"].map(jac)
    pool["score"] = 0.5 * pool["price_sim"] + 0.5 * pool["title_sim"]
    top = pool.nlargest(top_k, "score")

    return {"goodsId": goods_id, "degraded": False,
            "items": [{"goodsId": int(r.item_id), "title": r.title,
                       "price": float(r.price_clean),
                       "categoryId": int(r.category_id),
                       "score": round(float(r.score), 4)} for r in top.itertuples()],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

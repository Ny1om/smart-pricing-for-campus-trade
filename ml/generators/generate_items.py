# -*- coding: utf-8 -*-
"""
L1 — 商品池生成器

生成符合校园真实场景的结构化商品条目，作为整个数据战略的基础。

设计要点：
1. 标题/描述由「模板 + 随机组合」生成，而非纯随机字符串 —— 保证文本特征有真实
   可学的规律（品牌、成色、规格词会在标题中体现），TF-IDF/句向量才有意义。
2. 每个商品附带 ground-truth 的隐变量（use_months / condition / brand），
   这些是 L2 价格标签生成的输入，也是模型要学习的真实信号。
3. 落库字段对齐已有 goods 表，可直接写入 MySQL。
"""
from __future__ import annotations

import random
from typing import Dict, List

import numpy as np
import pandas as pd

from config import (
    BRANDS,
    CATEGORIES,
    CONDITIONS,
    DATA_RAW,
    N_ITEMS,
    RANDOM_SEED,
    CONDITION_SCORE,
)

# ---------------------------------------------------------------- 商品名词库
# 每个品类下的具体商品类型 + 标题模板片段
ITEM_CATALOG: Dict[int, List[Dict]] = {
    1: [  # 书籍教材
        {"name": "高等数学", "sub": ["同济第七版", "上册", "下册"], "tag": "教材"},
        {"name": "线性代数", "sub": ["同济版", "第六版"], "tag": "教材"},
        {"name": "概率论与数理统计", "sub": ["浙大版", "第四版"], "tag": "教材"},
        {"name": "大学英语", "sub": ["综合教程", "读写译", "视听说"], "tag": "教材"},
        {"name": "数据结构", "sub": ["严蔚敏版", "C语言版"], "tag": "教材"},
        {"name": "计算机网络", "sub": ["谢希仁版", "第七版"], "tag": "教材"},
        {"name": "操作系统", "sub": ["汤小丹版", "第四版"], "tag": "教材"},
        {"name": "数据库系统概论", "sub": ["王珊版", "第五版"], "tag": "教材"},
        {"name": "考研数学复习全书", "sub": ["数一", "数二", "数三"], "tag": "考研"},
        {"name": "考研英语真题", "sub": ["黄皮书", "历年真题"], "tag": "考研"},
        {"name": "大学物理", "sub": ["上册", "下册", "马文蔚版"], "tag": "教材"},
        {"name": "C语言程序设计", "sub": ["谭浩强版", "第五版"], "tag": "教材"},
        {"name": "Python编程", "sub": ["从入门到实践", "编程快速上手"], "tag": "技术书"},
        {"name": "Java核心技术", "sub": ["卷I", "卷II"], "tag": "技术书"},
        {"name": "深入理解计算机系统", "sub": ["CSAPP", "第三版"], "tag": "技术书"},
        {"name": "算法导论", "sub": ["第三版", "中文版"], "tag": "技术书"},
        {"name": "英语四六级词汇书", "sub": ["乱序版", "便携版"], "tag": "考试"},
        {"name": "专业课程笔记", "sub": ["手写版", "整理版"], "tag": "笔记"},
    ],
    2: [  # 电子产品
        {"name": "笔记本电脑", "sub": ["联想小新", "ThinkPad", "MacBook Air", "华为MateBook", "华硕天选"], "tag": "电脑"},
        {"name": "平板电脑", "sub": ["iPad 第九代", "iPad Air", "小米平板", "华为MatePad"], "tag": "平板"},
        {"name": "手机", "sub": ["iPhone 12", "iPhone 13", "小米13", "Redmi K60", "华为P50"], "tag": "手机"},
        {"name": "显示器", "sub": ["24寸", "27寸", "2K", "144Hz"], "tag": "显示器"},
        {"name": "机械键盘", "sub": ["87键", "104键", "茶轴", "红轴"], "tag": "外设"},
        {"name": "无线鼠标", "sub": ["罗技M330", "静音版", "蓝牙双模"], "tag": "外设"},
        {"name": "蓝牙耳机", "sub": ["AirPods 二代", "小米Buds", "索尼WH-1000XM4"], "tag": "耳机"},
        {"name": "充电宝", "sub": ["10000mAh", "20000mAh", "快充版"], "tag": "配件"},
        {"name": "电子书阅读器", "sub": ["Kindle Paperwhite", "掌阅"], "tag": "阅读器"},
        {"name": "游戏手柄", "sub": ["Xbox", "北通", "无线版"], "tag": "外设"},
        {"name": "移动硬盘", "sub": ["1TB", "2TB", "固态移动硬盘"], "tag": "存储"},
        {"name": "路由器", "sub": ["小米AX3000", "TP-LINK", "WiFi6"], "tag": "网络设备"},
        {"name": "台式主机", "sub": ["组装机", "i5主机", "游戏主机"], "tag": "电脑"},
        {"name": "数位板", "sub": ["Wacom", "高漫", "手绘板"], "tag": "外设"},
    ],
    3: [  # 生活用品
        {"name": "台灯", "sub": ["护眼灯", "LED", "可调光"], "tag": "灯具"},
        {"name": "电风扇", "sub": ["落地扇", "桌面扇", "静音"], "tag": "小家电"},
        {"name": "电热水壶", "sub": ["1.5L", "保温款", "不锈钢"], "tag": "小家电"},
        {"name": "吹风机", "sub": ["负离子", "大功率", "静音"], "tag": "小家电"},
        {"name": "收纳箱", "sub": ["大号", "折叠款", "带轮"], "tag": "收纳"},
        {"name": "床上三件套", "sub": ["1.2米", "1.5米", "纯棉"], "tag": "床品"},
        {"name": "蚊帐", "sub": ["免安装", "蒙古包", "宿舍款"], "tag": "床品"},
        {"name": "小书桌", "sub": ["床上桌", "折叠桌", "床边桌"], "tag": "家具"},
        {"name": "衣架", "sub": ["落地式", "折叠", "多层"], "tag": "收纳"},
        {"name": "保温杯", "sub": ["500ml", "316不锈钢", "弹跳盖"], "tag": "杯具"},
        {"name": "电煮锅", "sub": ["小功率", "宿舍神器", "多功能"], "tag": "小家电"},
        {"name": "除湿盒", "sub": ["衣柜用", "宿舍除湿", "可重复"], "tag": "日用"},
    ],
    4: [  # 运动器材
        {"name": "自行车", "sub": ["山地车", "公路车", "折叠车", "通勤车"], "tag": "骑行"},
        {"name": "篮球", "sub": ["7号", "斯伯丁", "室外用"], "tag": "球类"},
        {"name": "足球", "sub": ["5号", "训练用"], "tag": "球类"},
        {"name": "羽毛球拍", "sub": ["尤尼克斯", "李宁", "双拍套装"], "tag": "球类"},
        {"name": "乒乓球拍", "sub": ["横拍", "直拍", "双面反胶"], "tag": "球类"},
        {"name": "瑜伽垫", "sub": ["10mm", "加厚", "防滑"], "tag": "健身"},
        {"name": "哑铃", "sub": ["可调节", "10kg", "20kg"], "tag": "健身"},
        {"name": "滑板", "sub": ["长板", "双翘", "代步"], "tag": "极限"},
        {"name": "跳绳", "sub": ["计数款", "钢丝", "无绳"], "tag": "健身"},
        {"name": "健身手套", "sub": ["防滑", "半指", "护腕"], "tag": "健身"},
        {"name": "轮滑鞋", "sub": ["直排", "可调节", "成人款"], "tag": "极限"},
    ],
    5: [  # 衣物鞋帽
        {"name": "卫衣", "sub": ["加绒", "连帽", "宽松", "L码", "XL码"], "tag": "上装"},
        {"name": "羽绒服", "sub": ["短款", "长款", "轻薄", "M码"], "tag": "外套"},
        {"name": "运动鞋", "sub": ["跑步鞋", "板鞋", "42码", "40码"], "tag": "鞋类"},
        {"name": "帆布鞋", "sub": ["高帮", "低帮", "39码", "41码"], "tag": "鞋类"},
        {"name": "牛仔裤", "sub": ["直筒", "修身", "30码", "32码"], "tag": "下装"},
        {"name": "T恤", "sub": ["纯棉", "短袖", "基础款", "L码"], "tag": "上装"},
        {"name": "棒球帽", "sub": ["遮阳", "可调节", "刺绣"], "tag": "配饰"},
        {"name": "围巾", "sub": ["针织", "加厚", "纯色"], "tag": "配饰"},
        {"name": "背包", "sub": ["双肩", "电脑包", "大容量"], "tag": "箱包"},
        {"name": "行李箱", "sub": ["20寸", "24寸", "万向轮"], "tag": "箱包"},
    ],
    6: [  # 其他
        {"name": "吉他", "sub": ["民谣", "41寸", "初学者"], "tag": "乐器"},
        {"name": "尤克里里", "sub": ["23寸", "入门", "单板"], "tag": "乐器"},
        {"name": "电子琴", "sub": ["61键", "入门款"], "tag": "乐器"},
        {"name": "画板画架", "sub": ["4K", "可调节", "写生"], "tag": "美术"},
        {"name": "马克笔套装", "sub": ["80色", "双头", "酒精性"], "tag": "美术"},
        {"name": "手办摆件", "sub": ["正版", "盲盒", "桌面装饰"], "tag": "收藏"},
        {"name": "拼图", "sub": ["1000片", "风景", "动漫"], "tag": "娱乐"},
        {"name": "桌游", "sub": ["狼人杀", "UNO", "三国杀"], "tag": "娱乐"},
        {"name": "乐器调音器", "sub": ["夹式", "多功能"], "tag": "乐器"},
        {"name": "宿舍挂灯", "sub": ["氛围灯", "USB", "遥控"], "tag": "装饰"},
    ],
}

# 成色相关的描述短语（供描述文本生成）
CONDITION_PHRASES = {
    "全新": ["完全没拆封", "全新未使用", "买来就闲置了", "原包装都在"],
    "几乎全新": ["基本没用过", "用了不到一个月", "跟新的差不多", "拆封后只用了两三次"],
    "九成新": ["用了小半年", "保养得很好", "正常使用痕迹很少", "九成新没磕碰"],
    "八成新": ["用了一年左右", "有些使用痕迹", "功能一切正常", "外观有轻微磨损"],
    "七成新": ["用了挺久了", "有明显使用痕迹", "不影响正常使用", "外观一般"],
    "六成新及以下": ["用得比较久", "外观磨损严重", "功能正常", "便宜出"],
}

REASON_PHRASES = [
    "毕业清仓", "换新出旧的", "宿舍闲置", "搬家带不走", "用不上了",
    "低价转手", "诚心出售", "价格可小刀", "不支持退换", "可当面交易",
    "宿舍楼下自提", "校内送货", "急出", "闲置转让",
]


def _pick_condition(category_id: int, rng: random.Random) -> str:
    """按品类偏好采样成色。

    电子产品使用痕迹更明显 -> 分布偏旧；书籍类偏新。
    """
    bias = CATEGORIES[category_id]["condition_bias"]
    # 基础分布：偏向"九成新/八成新"
    base = np.array([0.06, 0.14, 0.34, 0.28, 0.13, 0.05])
    # bias > 0 表示向右（更新）偏移
    shift = np.linspace(-bias, bias, len(base))
    weights = base * np.exp(shift)
    weights = weights / weights.sum()
    return rng.choices(CONDITIONS, weights=weights.tolist(), k=1)[0]


def _build_title(cat: int, item: dict, condition: str, brand: str, rng: random.Random) -> str:
    """生成有真实结构的标题：品牌 + 成色 + 名称 + 规格 + 修饰。

    为了给文本特征（TF-IDF/句向量）足够的区分度，加入更多可变成分，
    但同时保留"同名商品"现象（真实二手平台确实存在大量同名商品，
    如多本'高等数学 同济第七版'），因此不追求标题全局唯一。
    """
    parts = []
    if brand and brand != "无" and cat != 1:
        parts.append(brand)
    if rng.random() < 0.55:
        parts.append(condition)
    parts.append(item["name"])
    if rng.random() < 0.7:
        parts.append(rng.choice(item["sub"]))
    # 增加区分度成分：版本/年份/规格/状态修饰
    extra_pool = [
        "正版", "无笔记", "有笔记", "划线较少", "附赠资料", "送书签",
        "九成新以上", "可小刀", "急出", "包邮", "自提", "学生价",
        "考研用", "大一用", "课程指定", "老师推荐", "配套习题",
        "含包装", "带说明书", "保修期内", "无磕碰", "轻微使用痕迹",
    ]
    n_extra = rng.choices([0, 1, 2], weights=[0.35, 0.45, 0.20], k=1)[0]
    if n_extra:
        parts.extend(rng.sample(extra_pool, k=n_extra))
    if rng.random() < 0.22:
        parts.append(rng.choice(["转让", "出手", "闲置出", "便宜出", "捡漏"]))
    return " ".join(parts)


def _build_description(
    cat: int, item: dict, condition: str, brand: str, use_months: int,
    has_accessory: bool, rng: random.Random
) -> str:
    """生成描述文本，含成色短语、使用时长、配件说明、交易方式。"""
    segs = [rng.choice(CONDITION_PHRASES[condition]) + "。"]
    if use_months <= 1:
        segs.append("几乎全新，入手后基本闲置。")
    else:
        segs.append(f"大概用了{use_months}个月左右。")
    if brand and brand != "无":
        segs.append(f"品牌是{brand}。")
    segs.append("配件齐全。" if has_accessory else "配件可能不全，介意勿拍。")
    segs.append(rng.choice(REASON_PHRASES) + "。")
    segs.append(f"属于{item['tag']}类，{rng.choice(['非诚勿扰', '可小刀', '支持验货', '校内面交优先'])}。")
    return "".join(segs)


def generate_items(n_items: int = N_ITEMS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """生成 L1 商品池。

    Returns
    -------
    DataFrame，字段：
        - 业务字段（对齐 goods 表）：title, description, original_price,
          category_id, brand, image_count, seller_credit
        - ground-truth 隐变量：use_months, condition, has_accessory
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    cat_ids = list(CATEGORIES.keys())
    cat_weights = [CATEGORIES[c]["weight"] for c in cat_ids]
    cat_weights = [w / sum(cat_weights) for w in cat_weights]

    rows = []
    for i in range(n_items):
        cat = rng.choices(cat_ids, weights=cat_weights, k=1)[0]
        cfg = CATEGORIES[cat]
        item = rng.choice(ITEM_CATALOG[cat])

        condition = _pick_condition(cat, rng)
        cond_rank = CONDITION_SCORE[condition]  # 0 最好

        # 使用时长与成色正相关（成色越差，用得越久），带噪声
        base_months = cond_rank * 6 + 1
        use_months = int(max(0, np_rng.normal(base_months, 3.5)))
        use_months = min(use_months, 60)

        # 原价：对数均匀采样（低价商品多，高价商品少，符合真实分布）
        lo, hi = cfg["price_range"]
        original_price = float(np.exp(np_rng.uniform(np.log(lo), np.log(hi))))
        # 取整到"好看"的价格
        original_price = round(original_price / 10) * 10 if original_price > 100 else round(original_price)

        brand = rng.choice(BRANDS[cat])
        # 配件完整性：成色越好越可能齐全
        has_accessory = rng.random() < (0.9 - 0.12 * cond_rank)

        title = _build_title(cat, item, condition, brand, rng)
        description = _build_description(cat, item, condition, brand, use_months, has_accessory, rng)

        # 图片数量：1-5 张，与商品价值弱相关
        image_count = int(np.clip(np_rng.poisson(2.2) + 1, 1, 5))

        # 卖家信用分：以 100 为中心的正态分布
        seller_credit = int(np.clip(np_rng.normal(100, 12), 40, 150))

        # 发布距今天数（用于时间切分，模拟历史数据积累）
        days_ago = int(np_rng.exponential(60)) + 1
        days_ago = min(days_ago, 365)

        rows.append({
            "item_id": i + 1,
            "title": title,
            "description": description,
            "original_price": original_price,
            "category_id": cat,
            "category_name": cfg["name"],
            "brand": brand,
            "image_count": image_count,
            "seller_credit": seller_credit,
            "days_ago": days_ago,
            # ---- ground truth 隐变量（L2 使用；建模时仅 use_months/condition 可用）----
            "use_months": use_months,
            "condition": condition,
            "condition_rank": cond_rank,
            "has_accessory": int(has_accessory),
            "item_type": item["name"],
            "item_tag": item["tag"],
        })

    return pd.DataFrame(rows)


def main() -> None:
    df = generate_items()
    out = DATA_RAW / "items.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[L1] 生成商品 {len(df)} 条 -> {out}")
    print("\n品类分布：")
    print(df["category_name"].value_counts().to_string())
    print("\n成色分布：")
    print(df["condition"].value_counts().to_string())
    print(f"\n原价统计：\n{df['original_price'].describe().to_string()}")
    print("\n样例：")
    for _, r in df.head(3).iterrows():
        print(f"  [{r['category_name']}] {r['title']} | 原价 {r['original_price']} | {r['condition']} | {r['use_months']}月")


if __name__ == "__main__":
    main()

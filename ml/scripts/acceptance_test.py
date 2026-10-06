# -*- coding: utf-8 -*-
"""
端到端验收测试

覆盖全部智能功能链路，用于答辩前自检。

用法：python scripts/acceptance_test.py
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BACKEND = "http://127.0.0.1:8080"
AI = "http://127.0.0.1:8000"

results = []


def record(name: str, ok: bool, detail: str = ""):
    results.append({"name": name, "ok": ok, "detail": detail})
    mark = "✓" if ok else "✗"
    print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""))


def http(url: str, method: str = "GET", body: dict | None = None,
         headers: dict | None = None, timeout: int = 20):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode("utf-8"))
        except Exception:
            return e.code, None
    except Exception as e:
        return None, str(e)


def main() -> int:
    print("=" * 70)
    print("端到端验收测试")
    print("=" * 70)

    # ---------- 1. AI 服务 ----------
    print("\n[1] AI 推理服务")
    st, body = http(f"{AI}/health")
    record("AI 服务健康检查", st == 200 and body.get("status") in ("ok", "degraded"),
           f"status={body.get('status') if isinstance(body, dict) else body}")
    if isinstance(body, dict):
        comp = body.get("components", {})
        record("定价模型已加载", bool(comp.get("pricing")))
        record("排序模型已加载", bool(comp.get("ranker")))
        record("召回结果已加载", bool(comp.get("recall")))

    # ---------- 2. 后端 ----------
    print("\n[2] 后端服务")
    st, body = http(f"{BACKEND}/api/category")
    record("后端存活（分类接口）", st == 200 and body and body.get("code") == 200)

    st, body = http(f"{BACKEND}/api/ai/status")
    ai_up = isinstance(body, dict) and body.get("code") == 200
    record("AI 状态接口", ai_up)
    degrade_before = body["data"]["degradedCalls"] if ai_up else 0

    # ---------- 3. 登录 ----------
    print("\n[3] 用户登录")
    st, body = http(f"{BACKEND}/api/user/login", "POST",
                    {"studentId": "test001", "password": "123456"})
    token = body.get("data", {}).get("token") if isinstance(body, dict) else None
    record("演示账号登录", bool(token), "test001")
    if not token:
        print("\n无法登录，后续测试跳过。请确认已执行 import_seed_data.py")
        return summarize()
    H = {"Authorization": f"Bearer {token}"}

    # ---------- 4. 定价 ----------
    print("\n[4] 智能定价")
    t0 = time.time()
    st, body = http(f"{BACKEND}/api/ai/price-suggest", "POST", {
        "categoryId": 2, "originalPrice": 5999, "useMonths": 8,
        "conditionRank": 2, "hasAccessory": 1, "brandKnown": 1,
        "title": "联想小新笔记本电脑 九成新", "description": "用了8个月"
    }, H)
    dt = (time.time() - t0) * 1000
    d = body.get("data", {}) if isinstance(body, dict) else {}
    ok = bool(d.get("p50")) and d["p10"] <= d["p50"] <= d["p90"]
    record("定价预测返回合法区间", ok,
           f"￥{d.get('p10')} ~ ￥{d.get('p50')} ~ ￥{d.get('p90')}")
    record("区间单调性 p10<=p25<=p50<=p75<=p90",
           d.get("p10", 0) <= d.get("p25", 0) <= d.get("p50", 0) <= d.get("p75", 0) <= d.get("p90", 0))
    record("响应延迟 < 300ms", dt < 300, f"{dt:.0f} ms")
    record("返回来源标注", bool(d.get("source")), d.get("source", ""))
    record("返回定价因素解释", isinstance(d.get("factors"), list) and len(d.get("factors", [])) > 0,
           f"{len(d.get('factors', []))} 个因素")

    st, body = http(f"{BACKEND}/api/ai/price-suggest/100", headers=H)
    d = body.get("data", {}) if isinstance(body, dict) else {}
    record("商品定价建议（离线表）", bool(d.get("p50")),
           f"建议价 ￥{d.get('p50')}，诊断「{d.get('diagnosis')}」")

    # ---------- 5. 推荐 ----------
    print("\n[5] 个性化推荐")
    st, body = http(f"{BACKEND}/api/recommend/home?limit=10", headers=H)
    items = body.get("data", []) if isinstance(body, dict) else []
    record("首页推荐返回结果", len(items) > 0, f"{len(items)} 条")
    sources = {i.get("source") for i in items}
    record("走个性化推荐通道", "个性化推荐" in sources, f"来源={sources}")
    record("推荐结果含排序分数", any(i.get("score") is not None for i in items))

    st, body = http(f"{BACKEND}/api/recommend/similar/100?limit=6", headers=H)
    items = body.get("data", []) if isinstance(body, dict) else []
    record("相似商品推荐", len(items) > 0, f"{len(items)} 条，来源={items[0].get('source') if items else 'N/A'}")

    # ---------- 6. 埋点 ----------
    print("\n[6] 行为埋点")
    st, body = http(f"{BACKEND}/api/behavior/report", "POST", {
        "modelVersion": "acceptance-test",
        "events": [
            {"goodsId": 100, "event": "EXPOSE", "position": 0, "scene": "HOME"},
            {"goodsId": 100, "event": "CLICK", "position": 0, "scene": "HOME"},
            {"goodsId": 101, "event": "FAVORITE", "position": 1, "scene": "HOME"},
        ]
    }, H)
    record("埋点批量上报", st == 200 and body and body.get("code") == 200)

    # ---------- 7. 降级（可选，需人工 kill AI 服务）----------
    print("\n[7] 降级能力")
    st, body = http(f"{BACKEND}/api/ai/status")
    d = body.get("data", {}) if isinstance(body, dict) else {}
    record("熔断状态可查询", "circuitOpen" in d,
           f"circuitOpen={d.get('circuitOpen')}, 降级率={d.get('degradeRate')}%")
    print("     提示：手动 kill AI 服务后可再次运行本测试，验证降级路径")

    return summarize()


def summarize() -> int:
    print("\n" + "=" * 70)
    total = len(results)
    passed = sum(1 for r in results if r["ok"])
    print(f"验收结果：{passed}/{total} 项通过")
    if passed < total:
        print("\n未通过项：")
        for r in results:
            if not r["ok"]:
                print(f"  ✗ {r['name']} — {r['detail']}")
    print("=" * 70)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())

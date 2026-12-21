# ml/ — 机器学习工程

校园二手智能定价与推荐的机器学习部分。包含数据生成、特征工程、模型训练、评估诊断与推理服务。

> 完整实验结论见 [`../docs/实验报告-校园二手智能定价与推荐.md`](../docs/实验报告-校园二手智能定价与推荐.md)

---

## 快速开始

```bash
# 1. 创建虚拟环境（Python 3.10+，推荐 3.11）
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac/Linux

# 2. 安装依赖（约 2GB，含 PyTorch CPU 版）
pip install -r requirements.txt

# 3. 一键复现全流程
python scripts/run_all.py --db-password <你的MySQL密码>
```

> 首次运行约 10-15 分钟（CPU）。若只需部分阶段：
> `--stage data` / `validate` / `train` / `diagnose` / `score`

---

## 目录结构

```
ml/
├── generators/            # 数据生成
│   ├── config.py                    # ★ 全局配置（品类、折旧参数、偏斜控制）
│   ├── generate_items.py            # L1 商品池
│   ├── generate_price.py            # L2 价格标签（折旧模型）
│   └── generate_behaviors.py        # L3 用户行为（含位置偏差注入）
│
├── features/              # 特征工程
│   ├── clean_data.py                # 数据清洗
│   ├── build_pricing_features.py    # 定价特征（并持久化 schema 与词表）
│   └── build_recsys_data.py         # 推荐数据集（时间切分）
│
├── models/
│   ├── pricing/           # 定价模型
│   │   ├── train_pricing.py         # 基线→LightGBM→分位数→Conformal→MLP
│   │   ├── compare_intervals.py     # 区间预测方法对比
│   │   └── explain_pricing.py       # SHAP 可解释性
│   └── recsys/            # 推荐模型
│       ├── recall.py                # 4 路召回
│       ├── ranker.py                # LightGBM LambdaMART 排序
│       ├── deep_models.py           # NCF / DeepFM
│       ├── debias.py                # IPS / Doubly Robust 去偏
│       ├── rerank_mmr.py            # 多样性重排（MMR）
│       ├── sequential.py            # V3-1 SASRec 序列召回（第五路）+ 序列特征重训 LTR
│       ├── multi_objective.py       # V3-2 分级标签多目标排序
│       └── off_policy_eval.py       # V3-3 离线策略评估（IPS / SNIPS / DM / DR）
│
├── evaluation/            # 评估与诊断
│   ├── recsys_metrics.py            # 推荐指标
│   ├── validate_data.py             # 数据合理性验证（5 项检验）
│   ├── ablation.py                  # 消融实验
│   ├── verify_skew.py               # ★ 训练-服务一致性验证
│   ├── diagnose_coverage.py         # 覆盖率诊断
│   └── diagnose_longtail.py         # 长尾曝光根因分析
│
├── service/main.py        # FastAPI 推理服务
├── scripts/
│   ├── run_all.py                   # 一键复现流水线
│   ├── score_and_export.py          # 离线打分并写入 MySQL
│   ├── import_seed_data.py          # 业务种子数据导入
│   ├── acceptance_test.py           # ★ 端到端验收（19 项）
│   └── verify_online_ranker.py      # V3-3 在线推荐链路验证（一致性/探索位/冷启动/延迟）
│
├── notebooks/figures/     # 实验图表
├── requirements.txt
└── data/ artifacts/       # 生成产物（不入版本库）
```

---

## 推理服务

```bash
uvicorn service.main:app --host 127.0.0.1 --port 8000
```

接口文档：<http://127.0.0.1:8000/docs>

| 接口 | 说明 |
|------|------|
| `GET  /health` | 健康检查（含各组件加载状态） |
| `POST /predict/price` | 定价预测（返回 p10~p90 区间） |
| `POST /predict/price/explain` | 定价因素解释 |
| `GET  /recommend/home/{user_id}` | 个性化推荐：多路召回 → LambdaMART 排序 → 长尾探索位（V3）。可选参数 `top_k`、`explore_slots`（默认取环境变量 `EXPLORE_SLOTS`，为 1）；未知用户回退热门并标记 `cold_start` |
| `GET  /recommend/similar/{goods_id}` | 相似商品 |

服务启动时会自动**预热**（消除首请求 300ms+ 的惰性初始化开销）。

---

## 常用诊断命令

```bash
.venv\Scripts\python.exe scripts/acceptance_test.py        # 端到端验收
.venv\Scripts\python.exe evaluation/verify_skew.py         # 训练-服务一致性
.venv\Scripts\python.exe evaluation/diagnose_coverage.py   # 覆盖率诊断
.venv\Scripts\python.exe evaluation/diagnose_longtail.py   # 长尾曝光分析
```

---

## 重要说明

### 关于数据

数据为**合成数据**，通过 5 项合理性验证（价格长尾性、折旧单调性、
成色相关性、位置偏差单调性、CTR 落在真实区间）。

生成参数集中在 `generators/config.py`，其中流行度偏斜参数直接影响推荐覆盖率：

| 参数 | 当前值 | 说明 |
|------|--------|------|
| `POPULARITY_PARETO_SHAPE` | 3.2 | 越大尾部越轻。1.8 会导致覆盖率仅 0.066 |
| `CAT_BOOST_STRENGTH` | 3.2 | 偏好品类候选加权强度 |
| `CAT_BOOST_BASE` | 0.8 | 保底权重，保证长尾有曝光机会 |

### 关于不入库的目录

以下目录被 `.gitignore` 排除，均可用 `run_all.py` 复现：

- `data/` — 数据集（`behaviors.csv` 单文件即 109 MB）
- `artifacts/` — 模型与实验结果（约 320 MB）
- `.venv/` — 虚拟环境（约 1.7 GB）

### 算力约束

本项目在 **CPU-only** 环境完成全部训练（开发机 GPU 为 Intel Arc，无 CUDA）。
因此深度学习模型规模受控（参数量 < 50 万），单次训练 < 20 秒。

# 校园二手智能定价与推荐系统 (campus-trade 3.0)

> 校园二手交易平台 + **机器学习智能定价**与**个性化推荐**
> 由《软件工程》课程项目 (2.0) 升级而来，作为《机器学习》课程项目 (3.0)

---

## 一、项目简介

### 1.1 解决的痛点

校园二手交易有两个真实痛点，本项目用机器学习分别解决：

| 痛点 | 机器学习方案 | 效果 |
|------|-------------|------|
| **卖家不会定价** —— 定高滞销、定低吃亏 | 智能定价（回归 + 区间预测） | MAE 较规则基线下降 **54.9%**，给出 80% 置信价格区间（覆盖率偏差仅 1.2%） |
| **买家找不到东西** —— 只能关键词被动检索 | 个性化推荐（召回 + 排序） | NDCG@10 较 BPR 单路提升 **39.0%**，较热门基线提升 **131.5%** |

### 1.2 核心指标

| 任务 | 最佳模型 | 关键指标 |
|------|----------|----------|
| 定价（点预测） | LightGBM | MAE **78.60**、R² **0.9486**、MAPE **17.42%** |
| 定价（区间） | Split Conformal | 80% 区间覆盖率 **0.7879**（偏差仅 -1.2%） |
| 推荐（召回） | 五路融合（热门 / ItemCF / 内容 / BPR-MF / SASRec） | 单路最强 SASRec **0.5349**，融合 **0.7600** |
| 推荐（排序） | LambdaMART（21 维特征，含 SASRec 分） | NDCG@10 **0.0980**、HitRate@10 **0.3427**（V2 四路 LTR 为 0.0780 / 0.3063） |
| 推荐（在线） | 多路召回 → LTR → 长尾探索位 | 在线/离线 Top10 一致 400/400，p99 **4.64 ms**，覆盖率@10 0.185→**0.393** |

> V2 基线：四路 LTR NDCG@10 0.0780（较 BPR 单路 +39.0%，较热门基线 +131.5%）；V3 相对 V2 再提升 **+25.6%**
> （配对 Bootstrap 95% CI [+0.0141, +0.0257]）。
> 完整实验数据、消融实验、去偏实验、覆盖率诊断、深度学习对比、多目标排序与离线策略评估见
> [实验报告](docs/实验报告-校园二手智能定价与推荐.md)；课程报告（IEEE 模板，13 页）源码见
> [`docs/ml-report-build/MLPTA.tex`](docs/ml-report-build/MLPTA.tex)。

---

## 二、系统架构

```
┌────────────────────────────────────────────────────────────────┐
│                 浏览器 (Vue 3 + Element Plus)                   │
│  首页「猜你喜欢」 │ 发布页「AI定价助手」 │ 详情页「相似商品+诊断」  │
│                  src/utils/track.js（埋点 SDK）                 │
└────────────────────────────┬───────────────────────────────────┘
                             │ HTTP /api (JWT)
┌────────────────────────────▼───────────────────────────────────┐
│              Spring Boot 3.2 后端（业务 + AI 网关）              │
│  GoodsController │ AiController │ RecommendController           │
│  BehaviorController（埋点上报）                                  │
│  ┌──────────────────────────────────────────────────────┐       │
│  │  AiClientService：WebClient + 超时300ms + 熔断 + 降级  │       │
│  └──────────────────────────────────────────────────────┘       │
└──────┬──────────────────────────────────┬──────────────────────┘
       │ JDBC                             │ HTTP (在线推理)
┌──────▼───────────┐              ┌───────▼──────────────────┐
│   MySQL 8         │              │  FastAPI 推理服务         │
│  ─────────────    │              │  /predict/price          │
│  业务表（7 张）    │              │  /predict/price/explain  │
│  + user_behavior  │              │  /recommend/similar      │
│  + price_suggestion│◄────────────│  /health                 │
│  + rec_result     │  离线批写入   └───────┬──────────────────┘
│  + model_version  │                      │ 加载模型
└───────────────────┘              ┌───────▼──────────────────┐
                                   │ 离线训练流水线 (Python)   │
                                   │  data→features→models    │
                                   └──────────────────────────┘
```

### 双通道集成（演示稳定性的关键）

| 通道 | 机制 | 用途 |
|------|------|------|
| **离线批打分**（保底） | 结果预写入 `price_suggestion` / `rec_result` 表，后端直接查表 | 首页推荐、商品定价建议 —— **AI 服务挂了也能用** |
| **在线推理**（亮点） | FastAPI 实时预测 | 发布页定价助手 —— **2.4ms 响应** |

**降级链路**：在线推理超时/失败 → 查离线结果表 → 规则法（品类保值率 × 折旧）→ 前端正常展示。

> **已实测验证**：强制 kill AI 服务后，定价预测降到规则法（14ms 返回）、首页推荐走离线表、相似商品降级同品类，系统完全可用；AI 服务重启后自动恢复。

---

## 三、快速开始

### 3.1 环境要求

| 依赖 | 版本 | 说明 |
|------|------|------|
| JDK | **17+** | 后端（注意：系统若默认 JDK 8 需显式设置 `JAVA_HOME`） |
| Node.js | 16+ | 前端 |
| Python | **3.10+** | 机器学习（推荐 3.11） |
| MySQL | **8.0+** | 数据库（推荐 Docker 部署） |
| Docker | 可选 | 用于一键启动 MySQL |

### 3.2 启动步骤

#### 步骤 0：生成本地配置文件（必做，否则后端启动直接失败）

仓库里只有模板 `application-example.yml`，真实的 `application.yml` 因含密码被 `.gitignore` 排除，
**不会随代码一起克隆下来**。所以每个人第一次跑都要自己生成一份：

```bash
cd campus-trade-backend/src/main/resources
copy application-example.yml application.yml     # Mac/Linux: cp application-example.yml application.yml
```

然后按自己的环境改两处（其余可保持默认）：

- `spring.datasource.username` / `spring.datasource.password`：你自己的 MySQL 账号密码
- `jwt.secret`：任意长随机串

> 忘了这一步的典型报错（容易误判成"代码有问题"）：
> `Could not resolve placeholder 'jwt.secret' in value "${jwt.secret}"`，
> 堆栈落在 `ConstructorResolver.createArgumentArray` → `JwtUtils`。
> 这是**配置缺失**，不是智能定价模块的问题。

#### 步骤 1：启动 MySQL

```bash
docker run -d --name campus-mysql \
  -e MYSQL_ROOT_PASSWORD=campus123 \
  -e MYSQL_DATABASE=campus_trade \
  -p 3306:3306 \
  -v campus_mysql_data:/var/lib/mysql \
  mysql:8.0 --character-set-server=utf8mb4 --collation-server=utf8mb4_unicode_ci
```

#### 步骤 2：初始化数据库

```bash
# 业务表
docker exec -i campus-mysql mysql -uroot -pcampus123 --default-character-set=utf8mb4 \
  campus_trade < campus-trade-backend/src/main/resources/schema.sql

# 机器学习新增表（5 张）
docker exec -i campus-mysql mysql -uroot -pcampus123 --default-character-set=utf8mb4 \
  campus_trade < database/schema_v3.sql
```

#### 步骤 3：准备机器学习环境与数据

```bash
cd ml
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac/Linux

pip install -r requirements.txt

# 一键复现全流程（数据生成 → 验证 → 训练 → 落库）
# 约需 10-15 分钟（CPU）
python scripts/run_all.py --db-password campus123
```

> 也可分阶段执行：`--stage data` / `--stage validate` / `--stage train` / `--stage score`

#### 步骤 4：启动 AI 推理服务

```bash
cd ml
.venv\Scripts\activate
uvicorn service.main:app --host 127.0.0.1 --port 8000
```

访问 <http://127.0.0.1:8000/docs> 查看接口文档。

#### 步骤 5：启动后端

```bash
cd campus-trade-backend

# Windows（需确保使用 JDK 17）
set JAVA_HOME=C:\Program Files\Eclipse Adoptium\jdk-17.0.18.8-hotspot
mvnw.cmd spring-boot:run

# Mac/Linux
./mvnw spring-boot:run
```

后端运行在 <http://localhost:8080>

#### 步骤 6：启动前端

```bash
cd campus-trade-frontend
npm install
npm run dev
```

前端运行在 <http://localhost:3000>

### 3.3 演示账号

| 学号 | 密码 | 角色 | 说明 |
|------|------|------|------|
| `test001` | `123456` | 普通用户 | **有个性化推荐数据**，答辩演示用 |
| `admin` | `123456` | 管理员 | 分类管理 |

---

## 四、智能功能演示路径

### 4.1 智能定价（发布页）

1. 登录 → 点击「发布商品」
2. 选择**分类**、填写**原价**
3. 填写**成色**与**已使用月数**
4. → **AI 定价助手自动实时出价**：
   - 建议售价（如 ¥5153.67）
   - 80% 置信区间（¥4024 ~ ¥6600）
   - 区间可视化进度条
   - **「为什么是这个价」因素解释**（成色 +15%、使用时长 -12.8%、品牌 +8%…）
   - 一键采用建议价 / 保守价 / 进取价

### 4.2 个性化推荐（首页）

1. 登录后回到首页
2. → 「猜你喜欢」区块展示**个性化推荐**（标注「个性化推荐」标签）
3. 每张卡片右上角显示**匹配分数**
4. 不同用户登录会看到不同推荐结果

### 4.3 相似商品与定价诊断（详情页）

1. 点击任意商品进入详情页
2. → 价格下方显示 **AI 定价分析**：模型建议价、合理区间、诊断结论（"价格合理"/"定价偏高 32%"）
3. 页面底部 → **相似商品推荐**（标注「AI 实时计算」）

### 4.4 降级演示（答辩加分项）

```bash
# 1. 正常状态：AI 服务在线
curl http://127.0.0.1:8080/api/ai/status

# 2. 杀掉 AI 服务
#    （任务管理器结束 python.exe，或 Ctrl+C 停止 uvicorn）

# 3. 再次访问发布页 → 定价助手仍返回结果，标注「规则法降级」
# 4. 首页推荐仍正常（走离线结果表）
# 5. 重启 AI 服务 → 自动恢复，无需重启后端
```

---

## 五、项目结构

```
campus-trade/
├── campus-trade-backend/          # Spring Boot 后端
│   └── src/main/java/com/campus/trade/
│       ├── controller/
│       │   ├── AiController.java            # ★ 新增：定价接口
│       │   ├── RecommendController.java     # ★ 新增：推荐接口
│       │   └── BehaviorController.java      # ★ 新增：埋点上报
│       ├── service/
│       │   ├── AiClientService.java         # ★ 新增：AI 客户端（超时/熔断/降级）
│       │   ├── PricingService.java          # ★ 新增：定价服务（双通道）
│       │   └── RecommendService.java        # ★ 新增：推荐服务（双通道）
│       ├── entity/                          # ★ 新增 3 个实体
│       └── mapper/                          # ★ 新增 3 个 Mapper
│
├── campus-trade-frontend/         # Vue 3 前端
│   └── src/
│       ├── components/
│       │   ├── PricingAssistant.vue         # ★ 新增：AI 定价助手
│       │   └── RecommendList.vue            # ★ 新增：推荐列表
│       ├── utils/track.js                   # ★ 新增：埋点 SDK
│       └── api/{ai,recommend}.js            # ★ 新增：接口封装
│
├── ml/                            # ★ 机器学习工程
│   ├── generators/                # 数据生成（L1商品/L2价格/L3行为）
│   ├── features/                  # 特征工程（清洗、定价特征、推荐数据）
│   ├── models/
│   │   ├── pricing/               # 定价模型（基线→LightGBM→Conformal→SHAP）
│   │   └── recsys/                # 推荐（召回→排序→深度→去偏）
│   ├── evaluation/                # 评估（合理性验证、指标、消融）
│   ├── service/main.py            # FastAPI 推理服务
│   ├── scripts/                   # run_all.py（一键复现）、打分落库、种子数据
│   ├── artifacts/                 # 模型与结果
│   ├── notebooks/figures/         # 实验图表
│   └── requirements.txt
│
├── database/schema_v3.sql         # ★ 新增：5 张 ML 表
└── docs/
    ├── 开发计划书-校园二手智能定价与推荐.md
    └── 实验报告-校园二手智能定价与推荐.md    # ★ 含 Data Card / Model Card
```

---

## 六、技术栈

| 层次 | 技术 |
|------|------|
| **前端** | Vue 3.4、Element Plus 2.7、Pinia、Vue Router、Vite 5 |
| **后端** | Spring Boot 3.2.5、MyBatis-Plus 3.5.6、JDK 17、WebClient、JWT |
| **数据库** | MySQL 8.0 |
| **机器学习** | Python 3.11、pandas、scikit-learn、**LightGBM**、XGBoost、implicit、**PyTorch (CPU)**、**SHAP**、Optuna、MLflow |
| **服务化** | FastAPI、uvicorn、Pydantic |

> **算力说明**：本项目在 **CPU-only** 环境完成全部训练（本机 GPU 为 Intel Arc，无 CUDA）。
> 因此深度学习模型规模受控（参数量 < 50 万），单次训练 < 20 秒。

---

## 七、API 接口

### 7.1 原有业务接口（节选）

| 模块 | 方法 | 路径 | 说明 |
|------|------|------|------|
| 用户 | POST | /api/user/login | 登录 |
| 用户 | POST | /api/user/register | 注册 |
| 商品 | POST | /api/goods/search | 搜索商品 |
| 商品 | GET | /api/goods/{id} | 商品详情 |
| 商品 | POST | /api/goods | 发布商品 |
| 订单 | POST | /api/order | 创建订单 |
| 评价 | POST | /api/review | 创建评价 |

### 7.2 新增智能接口

| 模块 | 方法 | 路径 | 说明 |
|------|------|------|------|
| AI | POST | /api/ai/price-suggest | 实时定价预测（含解释） |
| AI | GET | /api/ai/price-suggest/{goodsId} | 商品定价建议与诊断 |
| AI | GET | /api/ai/status | AI 服务状态与熔断状态 |
| 推荐 | GET | /api/recommend/home | 首页猜你喜欢 |
| 推荐 | GET | /api/recommend/similar/{goodsId} | 相似商品 |
| 埋点 | POST | /api/behavior/report | 行为批量上报 |

---

## 八、实验亮点

本项目在实现过程中产生了两个**有学术价值的负面发现**，详见实验报告：

### 8.1 分位数回归低估区间宽度

LightGBM 分位数回归在本数据上，名义 80% 区间实际覆盖率仅 **0.526**（偏差 -27.4%）。

经三轮诊断定位根因：分位数损失函数对不同 α 的收敛速度差异极大（最优轮数 196~1226），且正则化使极端分位数向中位数收缩（欠离散）。改用 **Split Conformal Prediction** 后覆盖率偏差降至 **1.2%**。

### 8.2 深度学习未超过传统方法

| 层级 | 传统方法 | 深度学习 |
|------|----------|----------|
| 召回 | **BPR-MF: 0.5971** | NCF: 0.5420（慢 9 倍） |
| 排序 | **LightGBM: 0.2072** | DeepFM: 0.1517（慢 3 倍） |

在中小规模（18.7 万交互）表格型推荐数据上，矩阵分解与 GBDT 均优于深度模型。这提示**不应盲目追求深度模型**。

### 8.3 位置偏差校正有效

在数据中刻意注入位置偏差（位置 0 的 CTR 是位置 9 的 2.9 倍），用 IPS / Doubly Robust 加权训练后，NDCG@10 提升 **6.6~6.9%**。

### 8.4 覆盖率问题的自我纠错

推荐覆盖率最初只有 **0.066**，我们归因为"排序模型过度依赖热门特征"，并实现了 MMR 多样性重排——**结果几乎无效**（付出 9.56% 精度只换来 4.4% 覆盖率）。

分层诊断后才发现真正根因在**数据分布**：候选池其实覆盖了 99.5% 的商品，`itemcf`/`content` 召回的长尾占比高达 50%，但**用户真实兴趣中只有 19.6% 属于长尾商品**——覆盖率低主要是数据的真实反映。

修正数据生成参数后，覆盖率 **0.066 → 0.1849（+180%）**，且精度未损失。

> **教训：看到 bad case 不应直接改模型，必须先区分"模型没排好"与"数据本就如此"。**

---

## 九、第二轮工程迭代

除上述实验外，本轮还修复了 5 个实际工程问题（均经测试验证）：

| 问题 | 修复 | 效果 |
|------|------|------|
| 推荐覆盖率过低 | 修正数据生成参数（Pareto 1.8→3.2） | 覆盖率 **+180%** |
| **训练-服务特征偏斜**：在线无法复现 TF-IDF 词表 | 持久化词表与特征 schema，在线加载同一套 | 预测误差 **4.60% → 0.77%** |
| one-hot 列集合依赖测试集（潜在泄漏） | 仅用训练集确定列集合 | 已修复 |
| `item_tag` 在线缺失 | 服务端从标题关键词推导（38 条规则） | 偏斜进一步降低 |
| **后端重启后首个 AI 请求超时降级** | 定位为 Java 侧 WebClient 惰性初始化，增加启动预热 | **324ms → 29ms** |

> 完整记录见 [实验报告](docs/实验报告-校园二手智能定价与推荐.md) §6.5

---

## 十、第三轮迭代（V3）

| 迭代 | 做了什么 | 结果 |
|------|----------|------|
| **V3-1 序列推荐** | 新增 SASRec（93,920 参数，CPU 训练约 80 s）作为第五路召回，并把 SASRec 分数加入排序特征 | 召回 0.4708→**0.5349**（单路最强）；LTR NDCG@10 0.0780→**0.0980**（+25.6%，CI [+0.0141, +0.0257]）；增益集中在高活跃用户 |
| **V3-2 多目标排序** | 把点击/收藏/下单改为分级标签，对比二值 / 分级线性 / 分级指数 / 仅成交 | 分级-指数标签点击 NDCG +0.0041（显著）；"仅成交"因成交样本仅 268 条不可学，**不采纳** |
| **V3-3 在线链路 + 离线策略评估** | `/recommend/home` 从仅热门召回升级为"多路召回→LambdaMART→探索位"，训练与服务共用同一份特征代码；实现 IPS/SNIPS/DM/DR | 在线/离线 Top10 一致 400/400，p99 4.64 ms；IPS/DR 基本无偏，DM 系统性高估且 CI 覆盖率为 0 |

> 诚实说明：模拟数据中用户偏好是静态的，SASRec 的增益更可能来自"更强的用户表示"而非"顺序信息"；
> 详见实验报告 §5.12–5.14。

---

## 十一、已知局限

1. 数据为**合成数据**（已通过 5 项合理性验证，但绝对指标不应外推到真实业务）
2. 在线评估基于**模拟环境**，不代表真实业务收益
3. 推荐**覆盖率 0.1849**，经诊断主要受数据分布制约（用户真实兴趣中长尾仅 19.6%）；V3 已用长尾探索位把在线覆盖率@10 提到 0.393，代价约 2.9% NDCG
4. 不含结构先验的深度模型（NCF/DeepFM）在中小规模表格数据上未超过传统方法（有实验支撑）；带序列归纳偏置的 SASRec 则超过（V3-1）
5. 成交信号稀疏（测试期仅 268 条），成交导向的排序与离线策略评估结论都建立在模拟数据上，需在真实数据上复核

详见 [实验报告](docs/实验报告-校园二手智能定价与推荐.md) 第 8 节。

---

## 十二、文档索引

| 文档 | 说明 |
|------|------|
| [开发计划书](docs/开发计划书-校园二手智能定价与推荐.md) | 完整开发流程、阶段计划、里程碑、风险对策 |
| [实验报告](docs/实验报告-校园二手智能定价与推荐.md) | 数据集、方法、实验结果、**Data Card**、**Model Card**、工程改进记录 |
| [课程报告 LaTeX 源码](docs/ml-report-build/MLPTA.tex) | 《机器学习高级技术及应用》课程报告（IEEE 模板），`xelatex` 编译两遍 |
| [答辩演示脚本](docs/答辩演示脚本.md) | 8 分钟演示流程、话术、预设问答、故障备用方案 |

---

## 十三、一键复现

```bash
cd ml
python scripts/run_all.py --db-password campus123
```

执行内容：
1. **data** — L1 商品池 → L2 价格标签 → L3 行为模拟 → 清洗 → 特征工程
2. **validate** — 数据合理性验证（5 项检验）
3. **train** — 定价模型 → 区间方法对比 → SHAP → 召回 → 排序 → 深度模型 → 去偏 → 消融
4. **score** — 离线打分落库 → 业务种子数据导入

全程约 10-15 分钟（CPU）。

### 验收与诊断工具

```bash
cd ml
.venv\Scripts\python.exe scripts/acceptance_test.py        # 端到端验收（19 项）
.venv\Scripts\python.exe evaluation/verify_skew.py         # 训练-服务一致性验证
.venv\Scripts\python.exe evaluation/diagnose_coverage.py   # 覆盖率诊断
.venv\Scripts\python.exe evaluation/diagnose_longtail.py   # 长尾曝光根因分析
.venv\Scripts\python.exe models/recsys/rerank_mmr.py       # 多样性重排实验
.venv\Scripts\python.exe models/recsys/sequential.py        # V3-1 SASRec 序列召回 + 重训 LTR
.venv\Scripts\python.exe models/recsys/multi_objective.py   # V3-2 多目标排序
.venv\Scripts\python.exe scripts/verify_online_ranker.py    # V3-3 在线链路验证
.venv\Scripts\python.exe models/recsys/off_policy_eval.py   # V3-3 离线策略评估
```

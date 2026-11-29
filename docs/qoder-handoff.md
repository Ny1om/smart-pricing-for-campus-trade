# 校园二手智能定价与推荐 — 交接任务书（给 Qoder）

> 用途：接手「让本项目在本机真正跑通」+「第二版迭代」的工作。
> 语言：Windows / PowerShell。所有命令在项目根目录 `D:\CS\smart-pricing-for-campus-trade` 下执行，除非注明。

---

## 0. 一句话现状

代码、数据、报告都齐了，**但本机有一半流水线没跑完**：定价模型文件缺失（torch 缺失导致脚本尾部崩溃）、消融未完成、推荐结果未落库、FastAPI 服务没起。所以现在网页上的「AI 定价」走的是规则法降级，不是模型预测。

**目标（P0）**：把下面 6 个任务做完，让 `/api/ai/price-suggest` 返回 `source=AI实时推理`，首页推荐有数据。

---

## 1. 环境事实（不要重新猜）

| 项 | 值 |
|---|---|
| 项目根 | `D:\CS\smart-pricing-for-campus-trade` |
| ML 目录 | `ml\`（流水线脚本都在这里） |
| venv | `ml\.venv`（已创建，Python 3.13.7，**不要删**） |
| venv 解释器 | `ml\.venv\Scripts\python.exe` |
| 已装（可正常 import） | numpy 2.5.5, pandas 3.1.1, scipy, scikit-learn 1.9.1, lightgbm 4.7.0, shap, fastapi, uvicorn, pydantic, joblib, pyarrow, matplotlib |
| **未装** | **torch、sqlalchemy、pymysql**（必须补）；implicit / xgboost / optuna / mlflow / jieba / sentence-transformers（代码未 import，可忽略） |
| pip 镜像（国内必须用） | `-i https://pypi.tuna.tsinghua.edu.cn/simple` |
| 系统 Python（备用） | `D:\python\python.exe`（3.13.7）。**不要用** `python`（那是应用商店 shim，建 venv 会失败） |
| MySQL | localhost:3306，库 `campus_trade`，账号 `root` / 密码见本地 `application.yml`（勿提交），已有 12 张表 |
| 后端 | Spring Boot，`campus-trade-backend`，配置文件 `src\main\resources\application.yml`（已存在，**被 .gitignore 忽略，不要提交**） |
| 后端启动 | `cd campus-trade-backend; .\mvnw.cmd spring-boot:run` |
| 前端 | `campus-trade-frontend`，`npm run dev`，端口 3000 |
| 控制台中文乱码 | 先设 `$env:PYTHONIOENCODING='utf-8'` |

### 已生成的产物（不要删除，重跑很慢）

```
ml\data\raw\items.csv                  2400 条商品
ml\data\interim\items_with_price.csv   带价格标签
ml\data\interim\users.csv              5000 用户
ml\data\interim\behaviors.csv          290 万条行为，114 MB
ml\data\processed\items_clean.csv
ml\artifacts\pricing\interval_method_comparison.csv   ← 区间对比（已有）
ml\artifacts\pricing\shap_*.csv/json                  ← SHAP（已有）
ml\artifacts\pricing\feature_schema.json + tfidf_vectorizer.pkl（**线上推理必须用这两个，别删**）
ml\artifacts\recsys\recall_metrics.json + recall_results.pkl（135 MB）
ml\artifacts\recsys\ranker_report_*.json + ranker_*.pkl + ranker_preds_*.pkl（148 MB）
ml\artifacts\recsys\debias_report_*.json + debias_comparison.csv
```

**缺失**：`ml\artifacts\pricing\lgbm_*.pkl`、`quantile_*.pkl`、`conformal_*.pkl`、`report_*.json`、`ml\artifacts\recsys\ablation_results.csv`、`deep_models_report_*.json`。

---

## 2. P0：必做任务（按顺序，做完系统才真的可用）

### T1. 补装依赖（10 分钟）

```powershell
cd D:\CS\smart-pricing-for-campus-trade\ml
$env:PYTHONIOENCODING='utf-8'
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple sqlalchemy pymysql
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple torch
```

- `sqlalchemy` + `pymysql`：落库脚本用，**必须**
- `torch`：`train_pricing.py` 最后一步要训 MLP（PyTorch），没有它会在脚本**末尾**抛 `ModuleNotFoundError`，导致前面算好的模型全部不保存（这就是当前状态的原因）
- 如果 torch 下载太慢/失败，退而求其次：给 `ml\models\pricing\train_pricing.py` 末尾的 `import torch` 和 MLP 训练包一层 `try/except ImportError`，跳过 MLP（副作用：模型对比表会少一行 MLP，报告里对应的数字无法复现，需在文档注明）

**验收**：
```powershell
.\.venv\Scripts\python.exe -c "import torch, sqlalchemy, pymysql; print('deps ok', torch.__version__)"
```

### T2. 补跑定价训练，生成模型文件（约 1 分钟）

```powershell
cd D:\CS\smart-pricing-for-campus-trade\ml\models\pricing
$env:PYTHONIOENCODING='utf-8'
..\..\.venv\Scripts\python.exe train_pricing.py
```

**验收**：`ml\artifacts\pricing\` 下出现 `lgbm_<版本>.pkl`、`quantile_<版本>.pkl`、`conformal_<版本>.pkl`、`report_<版本>.json`，且控制台打印的对比表里 LightGBM 的 MAE ≈ 78.6、相对最强规则基线下降 ≈ 54.9%。

### T3. 补跑消融实验（约 10–20 分钟，可放到最后做）

```powershell
cd D:\CS\smart-pricing-for-campus-trade\ml
.\.venv\Scripts\python.exe scripts\run_all.py --stage diagnose
.\.venv\Scripts\python.exe evaluation\ablation.py
```

**验收**：生成 `ml\artifacts\recsys\ablation_results.csv`，含「特征组」与「召回路径」两组结果。

### T4. 备份业务表（**必做，防误删**）

写一个 `ml\scripts\backup_business_tables.py`：用 sqlalchemy + pymysql 连 `campus_trade`，把 `goods / user / order / favorite / message / review` 六张表全量导出成 CSV 到 `ml\data\backup\<表名>.csv`，并打印每张表行数。

**为什么**：下一步的 `import_seed_data.py` 会执行
```sql
SET FOREIGN_KEY_CHECKS=0;
DELETE FROM favorite, review, message, `order`, goods, user;
```
把现有业务数据（当前：4 商品 / 5 用户 / 8 订单 / 2 收藏 / 4 消息）全部清空，换成 2400 条合成商品 + 5000 用户 + 演示账号。

**验收**：`ml\data\backup\` 下 6 个 CSV，行数与库内一致。

### T5. 离线打分并落库（**执行前确认备份 OK**）

```powershell
cd D:\CS\smart-pricing-for-campus-trade\ml
$env:PYTHONIOENCODING='utf-8'
.\.venv\Scripts\python.exe scripts\run_all.py --stage score --db-password <本地密码>
```

两步：`score_and_export.py`（写 `price_suggestion` / `rec_result`）+ `import_seed_data.py`（**清表**并导入种子数据）。

**验收**：控制台打印 `goods≈2400  user=5001  price_suggestion≈2310  rec_result≈299340`，且「商品与定价建议匹配数」≈ 2310。

### T6. 启动推理服务并验证端到端

```powershell
cd D:\CS\smart-pricing-for-campus-trade\ml
.\.venv\Scripts\uvicorn.exe service.main:app --host 127.0.0.1 --port 8000
```

新窗口验证：
```powershell
# 1) 服务健康
curl.exe http://127.0.0.1:8000/health
# 2) 直接调模型
curl.exe -X POST http://127.0.0.1:8000/predict/price -H "Content-Type: application/json" -d "{\"category_id\":2,\"original_price\":5999,\"use_months\":8,\"condition_rank\":2,\"has_accessory\":1,\"brand_known\":1,\"image_count\":3,\"seller_credit\":100,\"publish_month\":11,\"title\":\"联想小新 九成新\",\"description\":\"自用\"}"
# 3) 起后端（另开窗口）
cd ..\campus-trade-backend; .\mvnw.cmd spring-boot:run
# 4) 后端走在线推理（需登录拿 token，演示账号 test001 / 123456）
curl.exe -X POST http://127.0.0.1:8080/api/user/login -H "Content-Type: application/json" -d "{\"studentId\":\"test001\",\"password\":\"123456\"}"
```

**验收**：
- `/health` 返回 `models_loaded: true`
- `/predict/price` 返回 `p10/p50/p90` 且 `latency_ms` 个位数
- 后端日志出现「AI 服务预热完成」，不再出现「熔断开启」
- 前端发布页显示的价格来源是「AI实时推理」而不是「规则法」

---

## 3. P1：第二版迭代要做的事（P0 全部通过后再动）

详细方案见 `docs/qoder-handoff-v2.md`（本文件第 5 节给概要）。优先级从高到低：

### V2-1 定价从「预测价」升级到「决策价」（**性价比最高，不需新数据**）

- **做什么**：用行为日志（`EXPOSE → ORDER`）训练成交概率模型 `P(成交 | 商品特征, 挂牌价)`，输出使 **期望收益 = 挂牌价 × P(成交)** 最大的价格，与现有「合理价 P50」并列展示
- **数据**：`ml\data\interim\behaviors.csv` 已有 ORDER 事件；`generate_behaviors.py` 里成交概率确实受价格影响（`pmatch` 与 `price_attract`），所以这条曲线是可学的
- **产物**：`ml\models\pricing\sell_prob.py`、`ml\artifacts\pricing\sell_prob_*.pkl`、新接口字段 `optimalPrice`、`docs` 里一节实验说明
- **验收**：给出「价格–成交概率」曲线；按期望收益计算，新价格相对现有价格提升 X%（给出数字与置信区间），并做敏感度分析

### V2-2 视觉特征小样本实验（对应老师「图片可用 CNN」的要求）

- **现实约束**：数据集里**没有任何图片文件**（`generate_items.py` 只生成 `image_count` 这个数字）。因此不能直接「加 CNN」
- **前置条件**：需要真实图片 60–120 张（学生自己拍校园闲置物品，标注品类 + 成色等级），**没有图片就不要开始这项**
- **做什么**：用预训练 ResNet18 或 CLIP 提 512 维 embedding（**不要自己训 CNN**），接一个线性探针预测「成色等级」，再测「图片特征能否解释定价残差」
- **产物**：`ml\features\image_features.py`、`ml\data\images\`（图片 + 标注 CSV）、实验一节（含混淆矩阵与「仅文本 vs 文本+视觉」对比）
- **验收**：成色分类准确率 ≥ 仅用标题文本的基线；结论如实写（小样本下视觉特征大概率只对成色有效，对价格增益有限）

### V2-3 评估升级

- 给 IPS/DR 的结果加 Bootstrap 置信区间（现有 `debias.py` 只有点估计）
- 推荐覆盖率从 0.185 提升到 0.25+：新用户/无行为用户走内容召回兜底，排序前插入 5–10% 探索位
- **验收**：提升量带 ±CI；覆盖率曲线（横轴曝光量、纵轴覆盖商品数）

### V2-4 序列模型对照（可选，2 天）

- SASRec vs BPR：用 `behaviors.csv` 的 `days_ago` 构造用户行为序列
- **验收**：召回/NDCG 对照表；大概率仍不如 GBDT，这本身是延续「深度学习是否占优」的结论

### V2-5 交付物

- 报告更新：`D:\CS\大三上\机器学习\overleaf\报告\MLPTA.tex`（IEEE 模板，XeLaTeX 编译；**必须同级放 `ieeeconf.cls` 和 4 张 `fig_*.png`**）
- `CHANGELOG.md`：v1 → v2 改了什么、指标怎么变
- 2 分钟演示视频
- README 补「实测复现耗时」

---

## 4. 已知坑（踩过，别再踩）

1. **`python` 命令是应用商店 shim**，`python -m venv` 会报 `ensurepip` 失败。一律用 `ml\.venv\Scripts\python.exe`
2. **pandas 3.x 与 requirements 冲突**：`requirements.txt` 要求 `numpy<2.1`、`pandas<2.3`，但 **Python 3.13 上 numpy<2.1 没有预编译包**，装不上。当前环境是 numpy 2.5.5 + pandas 3.1.1，实测数据生成/训练/打分脚本都能跑通，**不要盲目降级**（会触发源码编译失败）
3. **`train_pricing.py` 末尾 `import torch` 是硬依赖**，没 torch 会导致整个定价模型不保存（当前 bug 的根因）
4. **`import_seed_data.py` 会 `DELETE` 六张业务表**，跑之前必须备份（T4）
5. **`application.yml` 被 `.gitignore` 排除**，里面是明文数据库密码，**不要提交**
6. **大文件不要提交 git**：`recall_results.pkl`(135MB)、`ranker_preds_*.pkl`(148MB)、`behaviors.csv`(114MB)、模型 pkl。`.gitignore` 已覆盖 `ml/data/`、`ml/artifacts/`、`*.pkl`，别用 `git add -f`
7. **`ml\.venv` 已存在且可用**，不要重建（重建后要重装 200MB 依赖）
8. **后端 8080 / 推理 8000 / MySQL 3306**，端口冲突先查
9. **后端缺 `application.yml` 会报 `Could not resolve placeholder 'jwt.secret'`**，不是代码 bug
10. **报告 tex 单独一个文件编译不了**，必须带 `ieeeconf.cls` + 4 张 `fig_*.png` 一起，编译器选 XeLaTeX
11. **控制台中文乱码**是 GBK 编码问题，不影响数据；要看中文先 `$env:PYTHONIOENCODING='utf-8'`
12. **`ml\.piptmp`** 如果再次出现（pip 临时目录），直接删掉即可

---

## 5. 禁止事项

- 不要修改 `ml\artifacts\pricing\feature_schema.json` 和 `tfidf_vectorizer.pkl` 的生成逻辑（改动会导致训练-服务特征偏斜，线上预测偏移 4.6%）
- 不要跳过 T4 备份直接跑 T5
- 不要把 `application.yml`、`.env`、任何含密码的文件提交到 git
- 不要删除 `ml\data\`、`ml\artifacts\`（重建约 20 分钟，且行为数据 290 万条生成很慢）
- 不要用 `pip install -r requirements.txt` 直接全装（torch/sentence-transformers/mlflow 体积大且非必需；按 T1 的清单装即可）

---

## 6. 完成后请回报

1. T1–T6 的验收结果（贴关键输出）
2. `ml\artifacts\pricing\report_*.json` 里的模型对比表
3. 后端日志中「AI 服务预热完成」那一行
4. 前端发布页截图（显示 AI实时推理 + 价格区间）
5. 如果做了 V2-1，附「价格–成交概率」曲线与期望收益对比

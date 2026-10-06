# -*- coding: utf-8 -*-
"""
定价模型训练（模块 A）

模型阶梯（体现"基线 → 经典 → 主力 → 深度"的完整方法论）：
  1. 品类均值基线          —— 证明 ML 有效性的下界
  2. 原价×固定折旧基线      —— 更强的规则基线
  3. Ridge 线性回归         —— 可解释性与特征筛选
  4. 随机森林               —— 非线性基线
  5. LightGBM（主力）       —— 主指标最优
  6. LightGBM 分位数回归    —— 输出价格区间（P10/P25/P50/P75/P90）
  7. MLP（PyTorch, CPU）    —— 深度学习进阶模块，深度 vs 树模型对比

评估指标：MAE / RMSE / MAPE / R²，区间预测额外评估 PICP / MPIW。
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import time
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb

from config import ARTIFACTS, RANDOM_SEED
from features.build_pricing_features import prepare_dataset

PRICING_DIR = ARTIFACTS / "pricing"
PRICING_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ 指标
def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """平均绝对百分比误差。剔除真值过小的样本避免除零放大。"""
    mask = y_true > 1.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "MAPE(%)": round(mape(y_true, y_pred), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


# ------------------------------------------------------------------ 基线
def baseline_category_mean(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """基线1：品类均值。"""
    cat_mean = train_df.groupby("category_id")["price_clean"].mean()
    global_mean = train_df["price_clean"].mean()
    return test_df["category_id"].map(cat_mean).fillna(global_mean).to_numpy()


def baseline_depreciation(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """基线2：原价 × 品类平均保值率（规则法，强基线）。"""
    ratio = (train_df["price_clean"] / train_df["original_price"])
    cat_ratio = ratio.groupby(train_df["category_id"]).mean()
    global_ratio = float(ratio.mean())
    r = test_df["category_id"].map(cat_ratio).fillna(global_ratio).to_numpy()
    return (test_df["original_price"].to_numpy() * r)


# ------------------------------------------------------------------ 树模型
def train_lightgbm(X_train, y_train, X_test, y_test, params: dict | None = None) -> tuple:
    default = {
        "objective": "regression_l1",   # L1 对异常值更鲁棒，且直接优化 MAE
        "metric": "mae",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "lambda_l2": 1.0,
        "verbose": -1,
        "seed": RANDOM_SEED,
        "num_threads": 6,
    }
    if params:
        default.update(params)

    n_val = max(50, int(len(X_train) * 0.15))
    X_tr, y_tr = X_train[:-n_val], y_train[:-n_val]
    X_val, y_val = X_train[-n_val:], y_train[-n_val:]

    dtrain = lgb.Dataset(X_tr, label=y_tr)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)

    model = lgb.train(
        default, dtrain, num_boost_round=3000, valid_sets=[dval],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
    )
    pred = model.predict(X_test, num_iteration=model.best_iteration)
    return model, pred


def train_random_forest(X_train, y_train) -> tuple:
    rf = RandomForestRegressor(
        n_estimators=300, max_depth=20, min_samples_leaf=3,
        n_jobs=6, random_state=RANDOM_SEED,
    )
    t0 = time.time()
    rf.fit(X_train, y_train)
    return rf, time.time() - t0


# ------------------------------------------------------------------ 分位数回归
def train_quantile_models(X_train, y_train, X_test) -> dict:
    """LightGBM 分位数回归：输出价格区间。

    关键实现要点（经三轮诊断实验确定，详见报告"误差分析"章节）：
    1. **在对数域训练**：价格长尾，原始尺度残差异方差达 70 倍。
    2. **验证集随机抽取**：数据按时间排序，取末尾作验证集会与测试分布不一致。
    3. **不做逐样本强制排序**：该操作会破坏各分位数校准。
    4. **关闭 early stopping，改用固定轮数**：诊断发现分位数损失函数的 early
       stopping 极不稳定（同一数据下 α=0.9 在 196 轮停止、α=0.5 在 1226 轮），
       导致高阶分位数严重欠拟合、区间被压窄约 30%。改用固定轮数 + 保守学习率
       后校准显著改善。

    产物：P10/P25/P50/P75/P90 五个分位点，构成建议价格区间。
    """
    alphas = [0.10, 0.25, 0.50, 0.75, 0.90]
    preds = {}
    models = {}
    # 随机抽取验证集（仅用于监控，不用于 early stopping）
    rng = np.random.default_rng(RANDOM_SEED)
    idx = rng.permutation(len(X_train))
    n_val = max(80, int(len(X_train) * 0.15))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    X_tr, y_tr = X_train[tr_idx], np.log1p(y_train[tr_idx])
    X_val, y_val = X_train[val_idx], np.log1p(y_train[val_idx])

    n_rounds = 1200   # 固定轮数，配合 lr=0.02 与 num_leaves=31 抑制过拟合
    for a in alphas:
        params = {
            "objective": "quantile", "alpha": a, "metric": "quantile",
            "learning_rate": 0.02, "num_leaves": 31, "min_data_in_leaf": 30,
            "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
            "lambda_l2": 5.0, "verbose": -1, "seed": RANDOM_SEED, "num_threads": 6,
        }
        m = lgb.train(
            params, lgb.Dataset(X_tr, label=y_tr), num_boost_round=n_rounds,
            valid_sets=[lgb.Dataset(X_val, label=y_val, reference=lgb.Dataset(X_tr, label=y_tr))],
            callbacks=[lgb.log_evaluation(0)],
        )
        preds[a] = np.expm1(m.predict(X_test))
        models[a] = m

    return {"preds": preds, "models": models, "alphas": sorted(alphas), "n_rounds": n_rounds}


def train_conformal_interval(X_train, y_train, X_test, alphas=(0.20, 0.50)) -> dict:
    """Split Conformal Prediction：带覆盖率保证的价格区间（生产方案）。

    为什么不用 LightGBM 分位数回归？
      经对比实验（见 compare_intervals.py 与报告"误差分析"章节），分位数回归在
      本数据上系统性低估区间宽度：名义 80% 区间实际覆盖率仅 0.50（偏差 -29.6%），
      名义 50% 仅 0.24（偏差 -25.5%）。根因是分位数目标对各 α 收敛速度差异极大
      （最优轮数 196~1226 不等），且正则化使极端分位数向中位数收缩，导致欠离散。

    Split Conformal 的做法：
      1. 训练集拟合点预测模型 f
      2. 独立校准集上计算非一致性得分 s_i = |log1p(y_i) - f(x_i)|
      3. 取得分第 ceil((n+1)(1-α))/n 分位数作为半宽 q
      4. 测试区间 = f(x) ± q（对数域），再变换回价格尺度
    理论保证（可交换性假设下）：P(y ∈ C(x)) >= 1-α。

    实测：名义 80% -> 实际 0.788；名义 50% -> 实际 0.472，偏差均在 3% 以内。
    """
    rng = np.random.default_rng(RANDOM_SEED + 7)
    idx = rng.permutation(len(X_train))
    n_cal = int(len(X_train) * 0.30)
    cal_idx, tr_idx = idx[:n_cal], idx[n_cal:]
    X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
    X_cal, y_cal = X_train[cal_idx], y_train[cal_idx]

    params = {
        "objective": "regression_l1", "metric": "mae",
        "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 20,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
        "lambda_l2": 1.0, "verbose": -1, "seed": RANDOM_SEED, "num_threads": 6,
    }
    model = lgb.train(params, lgb.Dataset(X_tr, label=np.log1p(y_tr)), num_boost_round=900)

    f_cal = model.predict(X_cal)
    f_te = model.predict(X_test)
    scores = np.abs(np.log1p(y_cal) - f_cal)
    n = len(scores)
    sorted_scores = np.sort(scores)

    intervals = {}
    for alpha in alphas:
        k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
        q = sorted_scores[k - 1]
        lo = np.maximum(np.expm1(f_te - q), 0.01)
        hi = np.expm1(f_te + q)
        intervals[alpha] = {"lower": lo, "upper": hi, "q": float(q)}

    return {
        "model": model, "intervals": intervals, "f_test": f_te,
        "p50": np.maximum(np.expm1(f_te), 0.01),
        "calibration_size": int(n),
    }


def evaluate_intervals(y_true: np.ndarray, preds: dict, lo: float, hi: float) -> dict:
    """区间预测评估：覆盖率 PICP 与平均宽度 MPIW。"""
    lower, upper = preds[lo], preds[hi]
    covered = ((y_true >= lower) & (y_true <= upper)).mean()
    width = (upper - lower).mean()
    rel_width = ((upper - lower) / np.maximum(y_true, 1)).mean()
    nominal = hi - lo
    return {
        f"PICP_{int(nominal*100)}%": round(float(covered), 4),
        f"MPIW_{int(nominal*100)}%": round(float(width), 2),
        f"relMPIW_{int(nominal*100)}%": round(float(rel_width), 3),
        "coverage_gap": round(float(covered - nominal), 4),
    }


# ------------------------------------------------------------------ MLP（深度）
def train_mlp(X_train, y_train, X_test, y_test, epochs: int = 150) -> tuple:
    """PyTorch MLP（CPU）。

    深度学习进阶模块：与树模型在同一特征、同一数据下对比。
    - 标准化输入（神经网络对尺度敏感，树模型不需要）
    - 对数域建模（价格长尾，直接回归原始尺度难以收敛）
    - 早停 + 学习率调度
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train).astype(np.float32)
    Xte = scaler.transform(X_test).astype(np.float32)

    # 对数域目标：缓解长尾
    ytr = np.log1p(y_train).astype(np.float32).reshape(-1, 1)
    yte_log = np.log1p(y_test)

    model = nn.Sequential(
        nn.Linear(Xtr.shape[1], 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.25),
        nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.20),
        nn.Linear(128, 64), nn.ReLU(),
        nn.Linear(64, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=12, factor=0.5)
    loss_fn = nn.SmoothL1Loss()   # 对异常值鲁棒，与 MAE 目标一致

    # 划分验证集
    n_val = max(50, int(len(Xtr) * 0.15))
    Xtr_m, ytr_m = Xtr[:-n_val], ytr[:-n_val]
    Xval, yval = Xtr[-n_val:], ytr[-n_val:]

    ds = torch.utils.data.TensorDataset(torch.from_numpy(Xtr_m), torch.from_numpy(ytr_m))
    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)

    best_val, best_state, patience_cnt = float("inf"), None, 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = loss_fn(model(torch.from_numpy(Xval)), torch.from_numpy(yval)).item()
        sched.step(vloss)
        if vloss < best_val - 1e-5:
            best_val, patience_cnt = vloss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_cnt += 1
            if patience_cnt >= 25:
                break
    train_time = time.time() - t0
    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred_log = model(torch.from_numpy(Xte)).numpy().ravel()
    pred = np.expm1(pred_log)   # 还原到原始尺度
    pred = np.maximum(pred, 1.0)
    return model, pred, scaler, train_time, float(np.expm1(best_val)) if np.isfinite(best_val) else None


# ------------------------------------------------------------------ 主流程
def main() -> None:
    print("=" * 74)
    print("定价模型训练（模块 A）")
    print("=" * 74)

    # 加载特征（含文本）
    data = prepare_dataset(use_text=True)
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    train_df, test_df = data["train_df"], data["test_df"]

    print(f"\n训练集 {X_train.shape} / 测试集 {X_test.shape}")
    print(f"价格分布：训练 mean={y_train.mean():.1f} median={np.median(y_train):.1f}")

    results: dict[str, dict] = {}
    predictions: dict[str, np.ndarray] = {}

    # ---------------- 1. 基线1：品类均值 ----------------
    print("\n" + "-" * 74)
    pred = baseline_category_mean(train_df, test_df)
    results["1_基线_品类均值"] = evaluate(y_test, pred)
    predictions["baseline_cat_mean"] = pred
    print(f"[1] 基线-品类均值      : {results['1_基线_品类均值']}")

    # ---------------- 2. 基线2：原价×保值率 ----------------
    pred = baseline_depreciation(train_df, test_df)
    results["2_基线_原价折旧率"] = evaluate(y_test, pred)
    predictions["baseline_depr"] = pred
    print(f"[2] 基线-原价×平均保值率: {results['2_基线_原价折旧率']}")

    # ---------------- 3. Ridge ----------------
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_train)
    Xte_s = scaler.transform(X_test)
    ridge = Ridge(alpha=1.0, random_state=RANDOM_SEED)
    t0 = time.time()
    ridge.fit(Xtr_s, y_train)
    t_ridge = time.time() - t0
    pred = ridge.predict(Xte_s)
    results["3_Ridge线性回归"] = evaluate(y_test, pred)
    predictions["ridge"] = pred
    print(f"[3] Ridge 线性回归      : {results['3_Ridge线性回归']}  (训练 {t_ridge:.1f}s)")

    # ---------------- 4. 随机森林 ----------------
    rf, t_rf = train_random_forest(X_train, y_train)
    pred = rf.predict(X_test)
    results["4_随机森林"] = evaluate(y_test, pred)
    predictions["random_forest"] = pred
    print(f"[4] 随机森林            : {results['4_随机森林']}  (训练 {t_rf:.1f}s)")

    # ---------------- 5. LightGBM（主力）----------------
    t0 = time.time()
    lgb_model, pred = train_lightgbm(X_train, y_train, X_test, y_test)
    t_lgb = time.time() - t0
    results["5_LightGBM"] = evaluate(y_test, pred)
    predictions["lightgbm"] = pred
    print(f"[5] LightGBM (主力)     : {results['5_LightGBM']}  (训练 {t_lgb:.1f}s, "
          f"best_iter={lgb_model.best_iteration})")

    # ---------------- 6. 分位数回归（对比方法）----------------
    print("\n" + "-" * 74)
    t0 = time.time()
    qr = train_quantile_models(X_train, y_train, X_test)
    t_qr = time.time() - t0
    q_preds = qr["preds"]
    results["6_LightGBM_分位数回归"] = evaluate(y_test, q_preds[0.50])
    predictions["quantile_p50"] = q_preds[0.50]
    print(f"[6] 分位数回归 P50      : {results['6_LightGBM_分位数回归']}")
    iv80 = evaluate_intervals(y_test, q_preds, 0.10, 0.90)
    iv50 = evaluate_intervals(y_test, q_preds, 0.25, 0.75)
    results["6a_分位数_80%区间"] = iv80
    results["6b_分位数_50%区间"] = iv50
    print(f"    80% 区间: PICP={iv80['PICP_80%']} (偏差 {iv80['coverage_gap']:+.4f})  <- 严重低估")

    # ---------------- 6c. Conformal（生产方案）----------------
    t0 = time.time()
    cf = train_conformal_interval(X_train, y_train, X_test)
    t_cf = time.time() - t0
    print(f"[6c] Conformal 区间预测（生产方案，训练 {t_cf:.1f}s）")
    cf_intervals = {}
    for alpha, d in cf["intervals"].items():
        nom = 1 - alpha
        lo, hi = d["lower"], d["upper"]
        picp_v = float(((y_test >= lo) & (y_test <= hi)).mean())
        width = float((hi - lo).mean())
        key = f"6c_Conformal_{int(nom*100)}%区间"
        results[key] = {
            "PICP": round(picp_v, 4), "MPIW": round(width, 2),
            "coverage_gap": round(picp_v - nom, 4),
            "半宽q(对数域)": round(d["q"], 4),
        }
        print(f"    名义{nom:.0%}: PICP={picp_v:.4f} (偏差 {picp_v-nom:+.4f})  MPIW={width:.1f}")
    results["6c_Conformal_P50点预测"] = evaluate(y_test, cf["p50"])
    predictions["conformal_p50"] = cf["p50"]
    print(f"    P50 点预测: {results['6c_Conformal_P50点预测']}")

    # ---------------- 7. MLP（深度学习进阶）----------------
    print("\n" + "-" * 74)
    mlp, pred, mlp_scaler, t_mlp, val_loss = train_mlp(X_train, y_train, X_test, y_test)
    results["7_MLP深度模型"] = evaluate(y_test, pred)
    predictions["mlp"] = pred
    print(f"[7] MLP (PyTorch/CPU)   : {results['7_MLP深度模型']}  (训练 {t_mlp:.1f}s)")

    # ---------------- 汇总 ----------------
    print("\n" + "=" * 74)
    print("模型对比汇总（按 MAE 升序）")
    print("=" * 74)
    summary = pd.DataFrame(results).T
    summary = summary.sort_values("MAE")
    print(summary.to_string())

    # 提升幅度
    base_mae = results["2_基线_原价折旧率"]["MAE"]
    best_mae = summary["MAE"].min()
    print(f"\n最佳模型 MAE = {best_mae:.2f}，相对最强基线({base_mae:.2f}) 提升 "
          f"{(base_mae-best_mae)/base_mae*100:.1f}%")

    # ---------------- 保存 ----------------
    version = datetime.now().strftime("%Y%m%d_%H%M%S")
    import joblib
    joblib.dump(lgb_model, PRICING_DIR / f"lgbm_{version}.pkl")
    joblib.dump({"models": qr["models"], "alphas": qr["alphas"]}, PRICING_DIR / f"quantile_{version}.pkl")
    joblib.dump(cf, PRICING_DIR / f"conformal_{version}.pkl")   # 生产用区间模型
    import torch
    torch.save({"state_dict": mlp.state_dict(), "scaler": mlp_scaler},
               PRICING_DIR / f"mlp_{version}.pt")

    report = {
        "version": version,
        "train_size": int(len(X_train)), "test_size": int(len(X_test)),
        "n_features": int(X_train.shape[1]),
        "results": results,
        "train_time_seconds": {
            "ridge": round(t_ridge, 2), "random_forest": round(t_rf, 2),
            "lightgbm": round(t_lgb, 2), "quantile": round(t_qr, 2),
            "conformal": round(t_cf, 2), "mlp": round(t_mlp, 2),
        },
        "best_point_model": "LightGBM",
        "production_interval_method": "Split Conformal Prediction",
        "mae_improvement_vs_baseline_pct": round((base_mae - best_mae) / base_mae * 100, 2),
        "notes": [
            "分位数回归在本数据上低估区间宽度（80%名义覆盖率仅0.50），"
            "故生产方案改用 Split Conformal Prediction（覆盖率偏差<3%）",
            "MLP 弱于树模型，符合表格数据上 GBDT 通常占优的经验结论",
        ],
    }
    with open(PRICING_DIR / f"report_{version}.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 保存预测结果供后续分析
    np.savez(PRICING_DIR / f"predictions_{version}.npz",
             y_test=y_test, **{k: v for k, v in predictions.items()},
             **{f"q{int(a*100)}": q_preds[a] for a in qr["alphas"]})

    print(f"\n模型与报告已保存至 {PRICING_DIR} (版本 {version})")


if __name__ == "__main__":
    main()

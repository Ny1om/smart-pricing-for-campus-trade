# -*- coding: utf-8 -*-
"""
区间预测方法对比（解决覆盖率不足问题）

诊断结论回顾：
  LightGBM 分位数回归在本数据上系统性低估区间宽度：名义 80% 区间实际覆盖率
  仅 0.53~0.63，名义 50% 仅 0.23~0.32。根因是分位数目标函数对高阶分位数
  欠拟合（各 α 的最优轮数从 196 到 1226 不等），且正则化使极端分位数向中位数收缩。

本脚本实现并对比三种区间构造方法：
  A. LightGBM 分位数回归（原方案）
  B. 残差分位数法：先训练点预测模型，再对训练集残差取分位数，构造对称区间
  C. Split Conformal Prediction：在独立校准集上计算残差分位数，理论保证覆盖率

方法 C 是学术界处理该问题的标准方案，能在有限样本下给出覆盖率保证
（Vovk et al., 2005; Lei et al., 2018），预期能达成名义覆盖率。
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
from datetime import datetime

import numpy as np
import pandas as pd
import lightgbm as lgb

from config import ARTIFACTS, RANDOM_SEED
from features.build_pricing_features import prepare_dataset

PRICING_DIR = ARTIFACTS / "pricing"


def picp(y, lo, hi):
    return float(((y >= lo) & (y <= hi)).mean())


def mpiw(lo, hi):
    return float((hi - lo).mean())


def train_point_model(X, y_log, params=None):
    p = {
        "objective": "regression_l1", "metric": "mae",
        "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 20,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
        "lambda_l2": 1.0, "verbose": -1, "seed": RANDOM_SEED, "num_threads": 6,
    }
    if params:
        p.update(params)
    return lgb.train(p, lgb.Dataset(X, label=y_log), num_boost_round=900)


def method_a_quantile(X_tr, y_tr, X_cal, y_cal, X_te, n_rounds=800):
    """A. LightGBM 分位数回归（对数域）。"""
    out = {}
    for a in [0.10, 0.25, 0.50, 0.75, 0.90]:
        p = {
            "objective": "quantile", "alpha": a, "metric": "quantile",
            "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 20,
            "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
            "lambda_l2": 1.0, "verbose": -1, "seed": RANDOM_SEED, "num_threads": 6,
        }
        m = lgb.train(p, lgb.Dataset(X_tr, label=np.log1p(y_tr)), num_boost_round=n_rounds)
        out[a] = np.expm1(m.predict(X_te))
    return out


def method_b_residual_quantile(X_tr, y_tr, X_cal, y_cal, X_te, levels=(0.10, 0.90)):
    """B. 残差分位数法：训练集残差分位数 + 点预测。

    注：用训练集残差会低估误差（模型在训练集上偏乐观），
    这里用校准集残差以避免该问题。
    """
    m = train_point_model(X_tr, np.log1p(y_tr))
    p50_te = np.expm1(m.predict(X_te))
    resid_cal = np.log1p(y_cal) - m.predict(X_cal)   # 对数域残差
    res = {}
    for lo_a, hi_a in [(0.10, 0.90), (0.25, 0.75)]:
        q_lo = np.quantile(resid_cal, lo_a)
        q_hi = np.quantile(resid_cal, hi_a)
        res[(lo_a, hi_a)] = (np.expm1(np.log1p(p50_te) + q_lo),
                             np.expm1(np.log1p(p50_te) + q_hi))
    return p50_te, res


def method_c_conformal(X_tr, y_tr, X_cal, y_cal, X_te, alphas=(0.20, 0.50)):
    """C. Split Conformal Prediction（对数域，绝对残差得分）。

    步骤：
      1. 在训练集上拟合点预测模型
      2. 在校准集上计算非一致性得分 s_i = |log(1+y_i) - f(x_i)|
      3. 取得分的 ceil((n+1)(1-alpha))/n 分位数作为区间半宽
      4. 测试区间 = f(x) ± q

    理论保证：在可交换性假设下，P(y_test ∈ C(x_test)) >= 1-alpha。
    """
    m = train_point_model(X_tr, np.log1p(y_tr))
    f_cal = m.predict(X_cal)
    f_te = m.predict(X_te)

    scores = np.abs(np.log1p(y_cal) - f_cal)
    n = len(scores)
    out = {}
    for alpha in alphas:
        # 有限样本修正的分位数
        k = int(np.ceil((n + 1) * (1 - alpha)))
        k = min(k, n)
        q = np.sort(scores)[k - 1]
        lo = np.expm1(f_te - q)
        hi = np.expm1(f_te + q)
        out[alpha] = (np.maximum(lo, 0.01), hi)
    return np.expm1(f_te), out


def main() -> None:
    print("=" * 76)
    print("区间预测方法对比（目标：名义覆盖率达成）")
    print("=" * 76)

    data = prepare_dataset(use_text=True)
    X_train_all, y_train_all = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]

    # 从训练集中划出独立校准集（conformal 方法要求校准集与训练集分离）
    rng = np.random.default_rng(RANDOM_SEED + 7)
    idx = rng.permutation(len(X_train_all))
    n_cal = int(len(X_train_all) * 0.3)
    cal_idx, tr_idx = idx[:n_cal], idx[n_cal:]
    X_tr, y_tr = X_train_all[tr_idx], y_train_all[tr_idx]
    X_cal, y_cal = X_train_all[cal_idx], y_train_all[cal_idx]

    print(f"\n训练集 {X_tr.shape} / 校准集 {X_cal.shape} / 测试集 {X_test.shape}")

    rows = []

    # ---------- A. 分位数回归 ----------
    print("\n[A] LightGBM 分位数回归 ...")
    pa = method_a_quantile(X_tr, y_tr, X_cal, y_cal, X_test)
    for lo_a, hi_a, nom in [(0.10, 0.90, 0.80), (0.25, 0.75, 0.50)]:
        lo, hi = np.minimum(pa[lo_a], pa[hi_a]), np.maximum(pa[lo_a], pa[hi_a])
        rows.append({"方法": "A_分位数回归", "名义覆盖率": nom,
                     "实际PICP": round(picp(y_test, lo, hi), 4),
                     "MPIW": round(mpiw(lo, hi), 2)})
        print(f"    名义{nom:.0%}: PICP={picp(y_test,lo,hi):.4f}  MPIW={mpiw(lo,hi):.1f}")

    # ---------- B. 残差分位数 ----------
    print("\n[B] 残差分位数法 ...")
    p50_b, res_b = method_b_residual_quantile(X_tr, y_tr, X_cal, y_cal, X_test)
    for (lo_a, hi_a), (lo, hi) in res_b.items():
        nom = hi_a - lo_a
        rows.append({"方法": "B_残差分位数", "名义覆盖率": nom,
                     "实际PICP": round(picp(y_test, lo, hi), 4),
                     "MPIW": round(mpiw(lo, hi), 2)})
        print(f"    名义{nom:.0%}: PICP={picp(y_test,lo,hi):.4f}  MPIW={mpiw(lo,hi):.1f}")

    # ---------- C. Conformal ----------
    print("\n[C] Split Conformal Prediction ...")
    p50_c, res_c = method_c_conformal(X_tr, y_tr, X_cal, y_cal, X_test)
    for alpha, (lo, hi) in res_c.items():
        nom = 1 - alpha
        rows.append({"方法": "C_Conformal", "名义覆盖率": nom,
                     "实际PICP": round(picp(y_test, lo, hi), 4),
                     "MPIW": round(mpiw(lo, hi), 2)})
        print(f"    名义{nom:.0%}: PICP={picp(y_test,lo,hi):.4f}  MPIW={mpiw(lo,hi):.1f}")

    print("\n" + "=" * 76)
    df = pd.DataFrame(rows)
    df["覆盖率偏差"] = (df["实际PICP"] - df["名义覆盖率"]).round(4)
    print(df.to_string(index=False))

    # 结论
    print("\n" + "=" * 76)
    for nom in [0.80, 0.50]:
        sub = df[df["名义覆盖率"] == nom]
        best = sub.loc[sub["覆盖率偏差"].abs().idxmin()]
        print(f"名义 {nom:.0%} 区间：最优方法 = {best['方法']} "
              f"(PICP={best['实际PICP']:.4f}, 偏差={best['覆盖率偏差']:+.4f})")
    print("=" * 76)

    df.to_csv(PRICING_DIR / "interval_method_comparison.csv", index=False, encoding="utf-8-sig")
    print(f"\n对比结果已保存 -> {PRICING_DIR / 'interval_method_comparison.csv'}")


if __name__ == "__main__":
    main()

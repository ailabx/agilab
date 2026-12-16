"""
Alpha 源升级：horizon 5/10/20 全景对比

用统一因子池（13 个主力 + 进化产出的低相关因子）在三个 horizon 下：
  1. 分年度 IC（看哪个 horizon 的因子衰减最慢）
  2. 滚动 IC 稳定性（250 日窗口 t-stat 分年）
  3. 诚实向量化回测（滚动权重 + 动态方向 + gate）对比年化/全正

只跑 top20/gate（v3 证明的最优骨架）。
"""

import logging

import numpy as np
import pandas as pd

from alphalab.data.index_weight import apply_pool_mask, build_index_membership_matrix
from alphalab.lab.factors.analysis import FactorAnalyzer, load_all_field_matrices
from alphalab.lab.factors.expression import ExpressionEngine

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

TRADING_DAYS = 252

FACTOR_SET = {
    # 量价主力（进化产出）
    "turnover_ema": "cs_scale(-ts_ema(turnover_rate, 5))",
    "price_pos_40": "cs_rank(-(close - ts_min(low, 40)) / (ts_max(high, 15) - ts_min(low, 40) + 0.001))",
    "mad_delta": "cs_scale(-ts_mad(ts_delta(close, 1), 20))",
    "low_vol": "cs_rank(-ts_std(ts_return(close, 1), 20))",
    "cross_skew": "cs_rank(ts_skew(cs_scale(-ts_ema(turnover_rate, 5)) * ((close - ts_min(low, 20)) / (ts_max(high, 20) - ts_min(low, 20) + 0.001)), 20))",
    "turnover_zscore": "cs_scale(ts_zscore(-ts_ema(turnover_rate, 5), 10))",
    "pe_delta": "cs_rank(-ts_delta(pe_ttm, 20))",
    "volume_ratio_z": "cs_rank(ts_zscore(volume_ratio, 10))",
    "amount_skew": "cs_rank(ts_skew(amount, 20))",
    "vr_mom_cross": "cs_rank(-ts_zscore(volume_ratio, 10) * ts_return(close, 5))",
    "low_pe": "cs_rank(-pe_ttm)",
    "neg_np_yoy": "cs_rank(-netprofit_yoy)",
    "np_yoy_delta": "cs_rank(-ts_delta(netprofit_yoy, 60))",
    # --- 长周期种子（h=10/20 主力军）---
    "rev_20": "cs_rank(-ts_return(close, 20))",
    "mom_60": "cs_rank(ts_return(close, 60))",
    "vol_60": "cs_rank(-ts_std(ts_return(close, 1), 60))",
    "turnover_20": "cs_rank(-ts_mean(turnover_rate, 20))",
    "corr_pv_60": "cs_rank(-ts_corr(close, volume, 60))",
    "skew_60": "cs_rank(-ts_skew(ts_return(close, 1), 60))",
    "reversal_60": "cs_rank(-ts_return(close, 60))",
    "pb_level": "cs_rank(-pb)",
}


def build(horizon: int):
    start_dt = pd.to_datetime("20220101")
    end_dt = pd.to_datetime("20261113")
    years = list(range(2021, 2027))

    fields = load_all_field_matrices(years)
    close = fields["close"].loc[start_dt:end_dt]
    trade_dates = close.index
    all_symbols = sorted(close.columns.tolist())
    mask = build_index_membership_matrix("000300.SH", years, trade_dates, all_symbols)
    close_masked = apply_pool_mask(close, mask)
    forward_h = close_masked.shift(-horizon) / close_masked - 1.0

    engine = ExpressionEngine()
    analyzer = FactorAnalyzer(quantiles=5, min_obs=30)

    mats, ic_panel = {}, {}
    for name, expr in FACTOR_SET.items():
        try:
            mat = engine.eval(expr, fields)
            mats[name] = apply_pool_mask(mat.loc[start_dt:end_dt], mask)
        except Exception:
            continue

    for name, mat in mats.items():
        daily_ic = analyzer.compute_ic(mat, forward_h)
        ic_panel[name] = daily_ic.set_index("date")["rank_ic"]
    ic_panel = pd.DataFrame(ic_panel)

    # 滚动统计（信号 shift horizon 天防前视）
    lookback = 250
    roll_mean = ic_panel.rolling(lookback, min_periods=60).mean()
    roll_std = ic_panel.rolling(lookback, min_periods=60).std()
    roll_mean_s = roll_mean.shift(horizon)

    direction = np.sign(roll_mean_s)
    active = roll_mean_s.abs() > 0.005  # 滚动IC均值门槛
    signed_w = (direction * roll_mean_s.abs() * active).fillna(0)
    n_active = active.fillna(False).sum(axis=1)

    # composite
    composite = None
    for name, mat in mats.items():
        if name not in signed_w.columns:
            continue
        w = signed_w[name].reindex(trade_dates).fillna(0.0)
        contrib = mat.rank(axis=1, pct=True).mul(w, axis=0)
        composite = contrib if composite is None else composite + contrib

    pool_cols = [c for c in mask.columns if mask[c].any()]
    composite = composite[pool_cols]
    close_pool = close_masked[pool_cols]
    close_all_pool = close[pool_cols]

    return {
        "composite": composite, "close_pool": close_pool, "close_all_pool": close_all_pool,
        "trade_dates": trade_dates, "ic_panel": ic_panel, "n_active": n_active,
        "roll_mean": roll_mean,
    }


def vector_backtest(data, horizon, topk=20, gate=True, cost=0.001, rebalance_days=None):
    rebalance_days = rebalance_days or horizon  # 调仓周期对齐 horizon
    composite = data["composite"]
    close_pool = data["close_pool"]
    close_all_pool = data["close_all_pool"]
    n_active = data["n_active"]

    dates = composite.index
    n = len(dates)
    stock_ret = close_pool.shift(-1) / close_pool - 1.0
    pool_momentum = close_all_pool.pct_change(20).mean(axis=1)

    port = pd.Series(0.0, index=dates, dtype=float)
    prev_longs: set = set()

    i = 0
    while i < n - 1:
        t = dates[i]
        scores = composite.loc[t].dropna()
        if len(scores) < topk or (t in n_active.index and n_active.loc[t] < 3):
            prev_longs = set()
            i += rebalance_days
            continue

        ranked = scores.rank(ascending=False)
        longs = set(ranked[ranked <= topk].index)

        if gate and t in pool_momentum.index and pool_momentum.loc[t] <= 0:
            longs = set()

        txn = 0.0
        if longs or prev_longs:
            n_long = max(len(longs), len(prev_longs), 1)
            txn = (len(longs ^ prev_longs) / n_long) * cost * 2

        d_end = min(i + rebalance_days, n - 1)
        for dp in range(i + 1, d_end):
            d = dates[dp]
            r = float(stock_ret.loc[d, list(longs)].mean()) if longs else 0.0
            port.loc[d] = r
        if (longs or prev_longs) and i + 1 < n:
            port.loc[dates[i + 1]] -= txn

        prev_longs = longs
        i += rebalance_days

    return port.iloc[1:]


def stats(port_ret):
    port_ret = port_ret.dropna()
    cum = (1 + port_ret).cumprod()
    years_total = len(port_ret) / TRADING_DAYS
    total = cum.iloc[-1] - 1
    annual = (1 + total) ** (1 / years_total) - 1
    sharpe = port_ret.mean() / port_ret.std() * (TRADING_DAYS ** 0.5) if port_ret.std() > 0 else 0
    mdd = (cum / cum.cummax() - 1).min()
    yearly = {y: (1 + g).prod() - 1 for y, g in port_ret.groupby(port_ret.index.year)}
    all_pos = all(v > 0 for v in yearly.values())
    return {"annual": annual, "sharpe": sharpe, "mdd": mdd,
            "yearly": yearly, "all_positive": all_pos}


def main():
    print("加载因子矩阵（一次）...")
    # 复用因子矩阵：三个 horizon 共享 mats，只重算 IC
    start_dt = pd.to_datetime("20220101")
    end_dt = pd.to_datetime("20261113")
    years = list(range(2021, 2027))

    fields = load_all_field_matrices(years)
    close = fields["close"].loc[start_dt:end_dt]
    trade_dates = close.index
    all_symbols = sorted(close.columns.tolist())
    mask = build_index_membership_matrix("000300.SH", years, trade_dates, all_symbols)
    close_masked = apply_pool_mask(close, mask)
    pool_cols = [c for c in mask.columns if mask[c].any()]

    engine = ExpressionEngine()
    analyzer = FactorAnalyzer(quantiles=5, min_obs=30)

    mats = {}
    for name, expr in FACTOR_SET.items():
        try:
            mat = engine.eval(expr, fields)
            mats[name] = apply_pool_mask(mat.loc[start_dt:end_dt], mask)[pool_cols]
        except Exception:
            continue
    print(f"因子矩阵: {len(mats)} 个")

    results = {}
    for horizon in [5, 10, 20]:
        print(f"\n{'='*70}")
        print(f"HORIZON = {horizon}")
        print(f"{'='*70}")

        forward_h = close_masked[pool_cols].shift(-horizon) / close_masked[pool_cols] - 1.0

        # 1. 分年度 IC
        ic_by_year = {}
        for name, mat in mats.items():
            daily_ic = analyzer.compute_ic(mat, forward_h)
            s = daily_ic.set_index("date")["rank_ic"]
            ic_by_year[name] = {y: s[s.index.year == y].mean() for y in range(2022, 2027)}
        yearly_ic = pd.DataFrame(ic_by_year).T
        yearly_ic.columns = [str(c) for c in yearly_ic.columns]

        print(f"\n分年度 Rank IC（h={horizon}）:")
        print(yearly_ic.round(4).to_string())
        for y in range(2022, 2027):
            col = str(y)
            n_pos = (yearly_ic[col] > 0.01).sum()
            print(f"  {y}: 正IC因子 {n_pos}/{yearly_ic[col].notna().sum()}, 中位数 {yearly_ic[col].median():+.4f}")

        # 2. 滚动 composite + 回测
        ic_panel = pd.DataFrame({
            name: analyzer.compute_ic(mat, forward_h).set_index("date")["rank_ic"]
            for name, mat in mats.items()
        })
        lookback = 250
        roll_mean = ic_panel.rolling(lookback, min_periods=60).mean()
        roll_mean_s = roll_mean.shift(horizon)
        direction = np.sign(roll_mean_s)
        active = roll_mean_s.abs() > 0.005
        signed_w = (direction * roll_mean_s.abs() * active).fillna(0)
        n_active = active.fillna(False).sum(axis=1)

        composite = None
        for name, mat in mats.items():
            w = signed_w[name].reindex(trade_dates).fillna(0.0)
            contrib = mat.rank(axis=1, pct=True).mul(w, axis=0)
            composite = contrib if composite is None else composite + contrib

        data = {
            "composite": composite, "close_pool": close_masked[pool_cols],
            "close_all_pool": close[pool_cols], "trade_dates": trade_dates,
            "n_active": n_active,
        }

        ret = vector_backtest(data, horizon, topk=20, gate=True, cost=0.001,
                              rebalance_days=max(horizon, 5))
        s = stats(ret)
        yr = " ".join(f"{s['yearly'].get(y, 0):>+7.1%}" for y in [2022, 2023, 2024, 2025, 2026])
        print(f"\n诚实回测 (top20/gate/调仓{max(horizon,5)}日):")
        print(f"  年化={s['annual']:+.1%}, 夏普={s['sharpe']:.2f}, 回撤={s['mdd']:.1%}")
        print(f"  年度: {yr}")
        print(f"  年年正收益: {'✓' if s['all_positive'] else '✗'}")
        results[horizon] = s

    # 汇总
    print(f"\n{'='*70}")
    print("HORIZON 对比汇总（top20/gate）")
    print(f"{'='*70}")
    print(f"{'horizon':>8s} | {'年化':>7s} | {'夏普':>5s} | {'回撤':>7s} | 全正?")
    for h, s in results.items():
        print(f"{h:>8d} | {s['annual']:>+7.1%} | {s['sharpe']:>5.2f} | {s['mdd']:>+7.1%} | {'✓' if s['all_positive'] else '✗'}")


if __name__ == "__main__":
    main()

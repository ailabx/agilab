"""
换池子实验：CSI300 vs CSI500 vs CSI1000

同一套因子（21 个主力 + 长周期种子）、同一个诚实框架：
  滚动 250 日 IC 权重 + 动态方向 + top20 + gate + 5 日调仓
三个池子各跑一遍，对比年化 / 夏普 / 回撤 / 分年收益。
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
    "rev_20": "cs_rank(-ts_return(close, 20))",
    "mom_60": "cs_rank(ts_return(close, 60))",
    "vol_60": "cs_rank(-ts_std(ts_return(close, 1), 60))",
    "turnover_20": "cs_rank(-ts_mean(turnover_rate, 20))",
    "corr_pv_60": "cs_rank(-ts_corr(close, volume, 60))",
    "skew_60": "cs_rank(-ts_skew(ts_return(close, 1), 60))",
    "reversal_60": "cs_rank(-ts_return(close, 60))",
    "pb_level": "cs_rank(-pb)",
}


def run_pool(pool_code, pool_name, fields, close_all, engine, analyzer, horizon=5,
             topk=20, gate=True, cost=0.001, rebalance_days=5):
    start_dt = pd.to_datetime("20220101")
    end_dt = pd.to_datetime("20261113")
    years = list(range(2021, 2027))

    close = close_all.loc[start_dt:end_dt]
    trade_dates = close.index
    all_symbols = sorted(close.columns.tolist())
    mask = build_index_membership_matrix(pool_code, years, trade_dates, all_symbols)
    close_masked = apply_pool_mask(close, mask)
    pool_cols = [c for c in mask.columns if mask[c].any()]
    close_pool = close_masked[pool_cols]
    forward_h = close_pool.shift(-horizon) / close_pool - 1.0

    mats, ic_panel = {}, {}
    for name, expr in FACTOR_SET.items():
        try:
            mat = engine.eval(expr, fields)
            mats[name] = apply_pool_mask(mat.loc[start_dt:end_dt], mask)[pool_cols]
            daily_ic = analyzer.compute_ic(mats[name], forward_h)
            ic_panel[name] = daily_ic.set_index("date")["rank_ic"]
        except Exception:
            continue
    ic_panel = pd.DataFrame(ic_panel)

    # 分年度 IC
    yearly_ic = {}
    for name in ic_panel.columns:
        s = ic_panel[name]
        yearly_ic[name] = {y: s[s.index.year == y].mean() for y in range(2022, 2027)}
    yearly_ic = pd.DataFrame(yearly_ic).T
    yearly_ic.columns = [str(c) for c in yearly_ic.columns]

    # 滚动 composite
    lookback = 250
    roll_mean = ic_panel.rolling(lookback, min_periods=60).mean().shift(horizon)
    direction = np.sign(roll_mean)
    active = roll_mean.abs() > 0.005
    signed_w = (direction * roll_mean.abs() * active).fillna(0)
    n_active = active.fillna(False).sum(axis=1)

    composite = None
    for name, mat in mats.items():
        w = signed_w[name].reindex(trade_dates).fillna(0.0)
        contrib = mat.rank(axis=1, pct=True).mul(w, axis=0)
        composite = contrib if composite is None else composite + contrib

    # 回测
    stock_ret = close_pool.shift(-1) / close_pool - 1.0
    pool_momentum = close_pool.pct_change(20).mean(axis=1)
    n = len(trade_dates)
    dates = trade_dates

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
            txn = (len(longs ^ prev_longs) / max(len(longs), len(prev_longs), 1)) * cost * 2
        d_end = min(i + rebalance_days, n - 1)
        for dp in range(i + 1, d_end):
            d = dates[dp]
            port.loc[d] = float(stock_ret.loc[d, list(longs)].mean()) if longs else 0.0
        if (longs or prev_longs) and i + 1 < n:
            port.loc[dates[i + 1]] -= txn
        prev_longs = longs
        i += rebalance_days

    port = port.iloc[1:].dropna()
    cum = (1 + port).cumprod()
    years_total = len(port) / TRADING_DAYS
    annual = (1 + (cum.iloc[-1] - 1)) ** (1 / years_total) - 1
    sharpe = port.mean() / port.std() * (TRADING_DAYS ** 0.5) if port.std() > 0 else 0
    mdd = (cum / cum.cummax() - 1).min()
    yearly = {y: (1 + g).prod() - 1 for y, g in port.groupby(port.index.year)}
    all_pos = all(v > 0 for v in yearly.values())

    # 池子基准
    bench = close_pool.pct_change().mean(axis=1).dropna()
    bench_annual = (1 + (1 + bench).cumprod().iloc[-1] - 1) ** (1 / (len(bench) / TRADING_DAYS)) - 1

    return {
        "yearly_ic": yearly_ic, "annual": annual, "sharpe": sharpe, "mdd": mdd,
        "yearly": yearly, "all_positive": all_pos, "bench_annual": bench_annual,
        "n_factors": len(mats), "pool_size": len(pool_cols),
    }


def main():
    print("加载因子矩阵（一次，三个池子共用）...")
    start_dt = pd.to_datetime("20220101")
    end_dt = pd.to_datetime("20261113")
    years = list(range(2021, 2027))

    fields = load_all_field_matrices(years)
    close_all = fields["close"].loc[start_dt:end_dt]
    engine = ExpressionEngine()
    analyzer = FactorAnalyzer(quantiles=5, min_obs=30)
    print(f"数据就绪: {close_all.shape}")

    results = {}
    for pool_code, pool_name, topk in [
        ("000300.SH", "CSI300", 20),
        ("000905.SH", "CSI500", 20),
        ("000852.SH", "CSI1000", 20),
    ]:
        print(f"\n{'='*70}")
        print(f"POOL = {pool_name} ({pool_code})")
        print(f"{'='*70}")
        r = run_pool(pool_code, pool_name, fields, close_all, engine, analyzer)
        results[pool_name] = r

        # 分年度 IC 摘要
        print(f"池子: {r['pool_size']} 只历史成分, {r['n_factors']} 个有效因子")
        for y in range(2022, 2027):
            col = str(y)
            n_pos = (r["yearly_ic"][col] > 0.01).sum()
            print(f"  {y}: 正IC因子 {n_pos}/{r['yearly_ic'][col].notna().sum()}, 中位数 {r['yearly_ic'][col].median():+.4f}")

        yr = " ".join(f"{r['yearly'].get(y, 0):>+7.1%}" for y in [2022, 2023, 2024, 2025, 2026])
        print(f"  诚实回测: 年化={r['annual']:+.1%}, 夏普={r['sharpe']:.2f}, 回撤={r['mdd']:.1%}, 池基准年化={r['bench_annual']:+.1%}")
        print(f"  年度: {yr} | 全正: {'✓' if r['all_positive'] else '✗'}")

    # 汇总
    print(f"\n{'='*70}")
    print("池子对比汇总（同一因子集，诚实框架）")
    print(f"{'='*70}")
    print(f"{'池子':>8s} | {'成分数':>6s} | {'年化':>7s} | {'夏普':>5s} | {'回撤':>7s} | {'池基准':>7s} | 全正?")
    for name, r in results.items():
        print(f"{name:>8s} | {r['pool_size']:>6d} | {r['annual']:>+7.1%} | {r['sharpe']:>5.2f} | {r['mdd']:>+7.1%} | {r['bench_annual']:>+7.1%} | {'✓' if r['all_positive'] else '✗'}")

    # 保存
    import json
    from pathlib import Path
    out = {}
    for name, r in results.items():
        out[name] = {
            "annual": r["annual"], "sharpe": r["sharpe"], "mdd": r["mdd"],
            "yearly": {str(k): v for k, v in r["yearly"].items()},
            "all_positive": r["all_positive"],
            "yearly_ic": {idx: {c: (None if pd.isna(v) else v) for c, v in row.items()}
                          for idx, row in r["yearly_ic"].iterrows()},
        }
    (Path.home() / ".agilab" / "alphaminer" / "pool_scan.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

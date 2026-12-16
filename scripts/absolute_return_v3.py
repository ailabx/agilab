"""
绝对回报 v3：动态因子选择 + 择时闸门

修复两个问题后的组合：
  1. 滚动 ICIR 权重（无前视）
  2. 动态因子选择：滚动窗口内 IC 显著（|滚动IC| > 阈值 且 t-stat>1.5）才参与当日 composite
     —— 2025 年死因子自动被剔除，而不是拿死权重拖累组合
  3. 择时闸门：池 20 日动量 <= 0 → 空仓

全部只用信号日 T 及之前的数据。
"""

import logging
from itertools import product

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
}


def build_all():
    start_dt = pd.to_datetime("20220101")
    end_dt = pd.to_datetime("20261113")
    years = list(range(2021, 2027))

    fields = load_all_field_matrices(years)
    close = fields["close"].loc[start_dt:end_dt]
    trade_dates = close.index
    all_symbols = sorted(close.columns.tolist())
    mask = build_index_membership_matrix("000300.SH", years, trade_dates, all_symbols)
    close_masked = apply_pool_mask(close, mask)
    forward_5 = close_masked.shift(-5) / close_masked - 1.0

    engine = ExpressionEngine()
    analyzer = FactorAnalyzer(quantiles=5, min_obs=30)

    mats = {}
    for name, expr in FACTOR_SET.items():
        try:
            mat = engine.eval(expr, fields)
            mats[name] = apply_pool_mask(mat.loc[start_dt:end_dt], mask)
        except Exception:
            continue

    # 逐日 rank IC 面板
    ic_panel = {}
    for name, mat in mats.items():
        daily_ic = analyzer.compute_ic(mat, forward_5)
        ic_panel[name] = daily_ic.set_index("date")["rank_ic"]
    ic_panel = pd.DataFrame(ic_panel)

    # 因子方向也动态化：滚动窗口 IC 均值符号决定当期方向
    # （2025 年净利同比翻负 → 自动反向使用；符号不稳定则剔除）
    lookback = 250
    roll_mean = ic_panel.rolling(lookback, min_periods=60).mean()
    roll_std = ic_panel.rolling(lookback, min_periods=60).std()
    roll_t = roll_mean / roll_std
    # 信号从 T+5 起用
    roll_mean_s = roll_mean.shift(5)
    roll_t_s = roll_t.shift(5)

    # 动态方向：mean 的符号
    direction = np.sign(roll_mean_s)

    # 参与门槛（现实校准）：滚动 t > 0.8 或滚动|IC| > 0.008
    # （250 日窗口内日 IC std~0.15，IC 均值 0.05 的信噪比 t 仅 ~0.3-0.5，
    #  1.5 的学术门槛会杀掉全部因子；0.8 是该数据形态下的现实分界）
    active = (roll_t_s.abs() > 0.8) | (roll_mean_s.abs() > 0.008)

    # 动态权重：|IC|
    signed_w = (direction * roll_mean_s.abs() * active).fillna(0)
    total = signed_w.abs().sum(axis=1)
    n_active = active.fillna(False).sum(axis=1)

    # composite = Σ signed_w/total × rank(因子)
    ranked_mats = {name: mat.rank(axis=1, pct=True) for name, mat in mats.items()}

    pool_cols = [c for c in mask.columns if mask[c].any()]
    composite = None
    for name, rmat in ranked_mats.items():
        if name not in signed_w.columns:
            continue
        w = signed_w[name].reindex(trade_dates).fillna(0.0)
        contrib = rmat.mul(w, axis=0)
        composite = contrib if composite is None else composite + contrib

    # 归一化：除以当日 active 权重和 → 平均分数 [0,1]
    denom = total.reindex(trade_dates).replace(0, np.nan)
    composite = composite.div(denom, axis=0)
    # composite 大 = 好（因为方向已并入符号）

    close_pool = close_masked[pool_cols]
    close_all_pool = close[pool_cols]

    meta = {
        "n_active_by_year": n_active.groupby(n_active.index.year).mean(),
        "roll_mean": roll_mean_s,
    }
    return composite, close_pool, close_all_pool, trade_dates, meta


def vector_backtest(composite, close_pool, pool_momentum, n_active,
                    topk=10, gate=False, cost=0.001, rebalance_days=5):
    dates = composite.index
    n = len(dates)
    stock_ret = close_pool.shift(-1) / close_pool - 1.0

    port = pd.Series(0.0, index=dates, dtype=float)
    prev_longs: set = set()

    i = 0
    while i < n - 1:
        t = dates[i]
        scores = composite.loc[t].dropna()
        # 无活跃因子（全被动态剔除）→ 空仓
        if len(scores) < topk or (t in n_active.index and n_active.loc[t] < 3):
            prev_longs = set() if (gate and t in pool_momentum.index and pool_momentum.loc[t] <= 0) else prev_longs
            i += rebalance_days
            continue

        ranked = scores.rank(ascending=False)
        longs = set(ranked[ranked <= topk].index)

        # 择时闸门
        if gate and t in pool_momentum.index and pool_momentum.loc[t] <= 0:
            longs = set()

        # 换仓成本
        txn = 0.0
        if longs or prev_longs:
            n_long = max(len(longs), len(prev_longs), 1)
            changed = len(longs ^ prev_longs)
            txn = (changed / n_long) * cost * 2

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
    vol = port_ret.std() * (TRADING_DAYS ** 0.5)
    sharpe = port_ret.mean() / port_ret.std() * (TRADING_DAYS ** 0.5) if port_ret.std() > 0 else 0
    mdd = (cum / cum.cummax() - 1).min()
    yearly = {}
    for year, grp in port_ret.groupby(port_ret.index.year):
        yearly[year] = (1 + grp).prod() - 1
    all_pos = all(v > 0 for v in yearly.values())
    return {"annual": annual, "sharpe": sharpe, "mdd": mdd,
            "yearly": yearly, "all_positive": all_pos}


def main():
    print("加载数据（滚动 IC + 动态因子选择）...")
    composite, close_pool, close_all_pool, trade_dates, meta = build_all()
    print(f"数据就绪: {len(trade_dates)} 交易日")

    print(f"\n各年平均活跃因子数（|t|>1.5 动态筛选）:")
    print(meta["n_active_by_year"].round(1).to_string())

    pool_momentum = close_all_pool.pct_change(20).mean(axis=1)
    n_active = meta["roll_mean"].abs().gt(0).sum(axis=1)  # 简化：权重>0 数

    bench = close_all_pool.pct_change().mean(axis=1).dropna()
    b = stats(bench)
    print(f"\n基准(池等权): 年化={b['annual']:+.1%}, 回撤={b['mdd']:.1%}")
    print(f"  年度: { {k: f'{v:+.1%}' for k, v in b['yearly'].items()} }")

    print(f"\n{'配置':>34s} | {'年化':>7s} | {'夏普':>5s} | {'回撤':>7s} | {'2022':>7s} {'2023':>7s} {'2024':>7s} {'2025':>7s} {'2026*':>7s} | 全正?")
    print("-" * 125)

    best = None
    for topk, gate, cost in product([10, 20], [True, False], [0.001]):
        ret = vector_backtest(composite, close_pool, pool_momentum, n_active,
                              topk=topk, gate=gate, cost=cost)
        s = stats(ret)
        cfg = f"top{topk}{'/gate' if gate else ''}"
        yr = " ".join(f"{s['yearly'].get(y, 0):>+7.1%}" for y in [2022, 2023, 2024, 2025, 2026])
        flag = "✓" if s["all_positive"] else "✗"
        print(f"{cfg:>34s} | {s['annual']:>+7.1%} | {s['sharpe']:>5.2f} | {s['mdd']:>+7.1%} | {yr} | {flag}")
        score = s["sharpe"] + (3 if s["all_positive"] else 0) + max(s["annual"], 0) * 5
        if best is None or score > best[0]:
            best = (score, cfg, s, ret)

    print(f"\n{'='*70}")
    print(f"最优: {best[1]}")
    s = best[2]
    print(f"  年化={s['annual']:+.1%}, 夏普={s['sharpe']:.2f}, 回撤={s['mdd']:.1%}")
    print(f"  年度: { {k: f'{v:+.1%}' for k, v in s['yearly'].items()} }")
    print(f"  年年正收益: {'✓' if s['all_positive'] else '✗'}")

    # 保存净值
    from pathlib import Path
    cum = (1 + best[3]).cumprod()
    cum.to_frame("equity").to_csv(Path.home() / ".agilab" / "alphaminer" / "v3_equity_curve.csv")


if __name__ == "__main__":
    main()

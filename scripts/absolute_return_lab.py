"""
绝对回报武器库 v2：正确的持仓期向量化回测

模型：
  信号日 T（用 T 及以前数据，无未来函数）
  执行：T+1 收盘买入
  持有：rebalance_days 个交易日（期内每日等权再平衡）
  换仓：按持仓变化比例扣双边成本

武器：
  W1 集中度: top10 vs top20
  W2 择时闸门: 池20日动量<=0 → 空仓（躲熊市）
  W3 多空: 多头 top-k − 空头 bottom-k（剥离 beta）

区间：2022-01 ~ 2026-11（近5年）
组合：13 因子 ICIR 加权 composite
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


def build_matrices():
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
        except Exception:
            continue
        mats[name] = apply_pool_mask(mat.loc[start_dt:end_dt], mask)

    # 滚动 ICIR 权重（只用过去 lookback 日数据，无前视）
    # 每个信号日的权重 = 过去 lookback 天内各因子 rank IC 的均值/标准差
    daily_rank_ic = {}
    for name, mat in mats.items():
        daily_ic = analyzer.compute_ic(mat, forward_5)
        daily_rank_ic[name] = daily_ic.set_index("date")["rank_ic"]

    ic_panel = pd.DataFrame(daily_rank_ic)

    def rolling_icir_weights(lookback=250, min_periods=60):
        mean = ic_panel.rolling(lookback, min_periods=min_periods).mean()
        std = ic_panel.rolling(lookback, min_periods=min_periods).std()
        icir = (mean / std).clip(lower=0).fillna(0)
        # 权重归一（每行和为 1；全部无正 ICIR 时等权）
        total = icir.sum(axis=1)
        weights = icir.div(total.replace(0, np.nan), axis=0)
        n_pos = (icir > 0).sum(axis=1)
        eq_row = 1.0 / len(ic_panel.columns)
        weights = weights.where(n_pos > 0, other=eq_row)
        # 注意：T 日的 IC 需要 T+5 才知道 → 信号只能从 T+5 起用（shift 5 天防前视）
        weights = weights.shift(5)
        return weights

    weight_panel = rolling_icir_weights(lookback=250)

    # composite：每日用当日权重加权各因子 rank
    ranked_mats = {name: mat.rank(axis=1, pct=True) for name, mat in mats.items()}

    # 只保留 pool 内出现的列
    pool_cols = [c for c in mask.columns if mask[c].any()]

    composite = None
    for name, rmat in ranked_mats.items():
        w = weight_panel[name].reindex(trade_dates).fillna(0.0)
        contrib = rmat.mul(w, axis=0)
        composite = contrib if composite is None else composite + contrib
    # composite rank（分数越大越好）
    composite = composite[pool_cols].rank(axis=1, pct=True)

    close_pool = close_masked[pool_cols]
    close_all_pool = close[pool_cols]

    return composite, close_pool, close_all_pool, trade_dates


def vector_backtest(composite, close_pool, pool_momentum,
                    topk=10, mode="long", gate=False, cost=0.001,
                    rebalance_days=5):
    """
    持仓期模型：
    信号 T → T+1 收盘建仓 → 持有 rebalance_days 日 → 下一次信号 T'
    期内持仓固定，日收益 = 持仓股日收益均值（等权日再平衡近似）
    换仓成本按持仓变动比例 × 单边 cost（买卖合计 2x）
    """
    dates = composite.index
    n = len(dates)
    stock_ret = close_pool.shift(-1) / close_pool - 1.0  # 行 d: close[d+1]/close[d]-1

    port = pd.Series(0.0, index=dates, dtype=float)
    prev_longs: set = set()
    prev_shorts: set = set()

    i = 0
    while i < n - 1:
        t = dates[i]
        # --- 信号（用 t 日数据）---
        scores = composite.loc[t].dropna()
        if len(scores) < topk * 2:
            i += rebalance_days
            continue
        ranked = scores.rank(ascending=False)
        longs = set(ranked[ranked <= topk].index)
        shorts = set()
        if mode == "lsh":
            shorts = set(ranked[ranked > len(ranked) - topk].index)

        # --- 择时闸门（t 日池动量，无未来函数）---
        if gate:
            mom = pool_momentum.loc[t] if t in pool_momentum.index else 0.0
            if not (mom > 0):
                longs, shorts = set(), set()

        # --- 换仓成本（建仓日扣）---
        if longs or prev_longs or shorts or prev_shorts:
            n_long = max(len(longs), len(prev_longs), 1)
            changed_l = len(longs ^ prev_longs)
            turnover_l = changed_l / n_long
            n_short = max(len(shorts), len(prev_shorts), 1)
            changed_s = len(shorts ^ prev_shorts)
            turnover_s = changed_s / n_short
            txn = (turnover_l + turnover_s) * cost * 2  # 买+卖双边

        # --- 持有期收益（d 从 i+1 到 i+rebalance_days-1，行 d 需要 d+1 存在）---
        d_end = min(i + rebalance_days, n - 1)
        for dp in range(i + 1, d_end):
            d = dates[dp]
            r = 0.0
            if longs:
                r += float(stock_ret.loc[d, list(longs)].mean())
            if shorts:
                r -= float(stock_ret.loc[d, list(shorts)].mean())
            port.loc[d] = r
        # 成本记在建仓首日
        if (longs or prev_longs or shorts or prev_shorts) and i + 1 < n:
            first_d = dates[i + 1]
            port.loc[first_d] -= txn

        prev_longs, prev_shorts = longs, shorts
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
    return {
        "annual": annual, "total": total, "sharpe": sharpe, "mdd": mdd, "vol": vol,
        "yearly": yearly, "all_positive": all_pos,
    }


def main():
    print("加载数据...")
    composite, close_pool, close_all_pool, trade_dates = build_matrices()
    print(f"数据就绪: {len(trade_dates)} 交易日 ({trade_dates[0].date()} ~ {trade_dates[-1].date()})")

    # 池动量（等权池20日收益均值，t 日可见）
    pool_momentum = close_all_pool.pct_change(20).mean(axis=1)

    # 基准
    bench = close_all_pool.pct_change().mean(axis=1).dropna()
    b = stats(bench)
    print(f"\n基准(池等权): 年化={b['annual']:+.1%}, 回撤={b['mdd']:.1%}")
    print(f"  年度: { {k: f'{v:+.1%}' for k, v in b['yearly'].items()} }")

    print(f"\n{'配置':>44s} | {'年化':>7s} | {'夏普':>5s} | {'回撤':>7s} | {'2022':>7s} {'2023':>7s} {'2024':>7s} {'2025':>7s} {'2026*':>7s} | 全正?")
    print("-" * 135)

    best = None
    rows = []
    for topk, mode, gate, cost in product(
        [10, 20], ["long", "lsh"], [False, True], [0.001]
    ):
        ret = vector_backtest(
            composite, close_pool, pool_momentum,
            topk=topk, mode=mode, gate=gate, cost=cost, rebalance_days=5,
        )
        s = stats(ret)
        cfg = f"top{topk}/{mode}{'/gate' if gate else ''}"
        yr = " ".join(f"{s['yearly'].get(y, 0):>+7.1%}" for y in [2022, 2023, 2024, 2025, 2026])
        flag = "✓" if s["all_positive"] else "✗"
        print(f"{cfg:>44s} | {s['annual']:>+7.1%} | {s['sharpe']:>5.2f} | {s['mdd']:>+7.1%} | {yr} | {flag}")
        rows.append((cfg, s))
        score = s["sharpe"] + (3 if s["all_positive"] else 0) + max(s["annual"], 0) * 5
        if best is None or score > best[0]:
            best = (score, cfg, s)

    print(f"\n{'='*80}")
    print(f"最优: {best[1]}")
    s = best[2]
    print(f"  年化={s['annual']:+.1%}, 夏普={s['sharpe']:.2f}, 回撤={s['mdd']:.1%}")
    print(f"  年度: { {k: f'{v:+.1%}' for k, v in s['yearly'].items()} }")
    print(f"  年年正收益: {'✓' if s['all_positive'] else '✗'}")

    # 保存全部结果
    import json
    from pathlib import Path
    out = {cfg: {k: (v if not isinstance(v, dict) else {str(kk): vv for kk, vv in v.items()})
                 for k, v in s.items()} for cfg, s in rows}
    (Path.home() / ".agilab" / "alphaminer" / "absolute_return_scan.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

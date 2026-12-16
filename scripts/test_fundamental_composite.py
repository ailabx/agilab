"""
基本面因子注入回测：加 vs 不加

Group A: 当前进化精英池 10 因子（量价族）
Group B: A + 3 个有增量价值的基本面因子（低PE / 净利同比取反 / 净利增速变化）
组合方式：ICIR 加权 + 截面 rank 合成，top20 周调仓
"""

import logging
import time

import numpy as np
import pandas as pd

from alphalab.data.index_weight import apply_pool_mask, build_index_membership_matrix
from alphalab.data.storage import Storage
from alphalab.lab.factors.analysis import FactorAnalyzer, load_all_field_matrices
from alphalab.lab.factors.expression import ExpressionEngine
from alphalab.backtest.engine import Engine
from alphalab.backtest.performance import PerformanceOne
from alphalab.backtest.strategy import StrategyConfig
from alphalab.backtest.data_provider import DataProvider

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


def build_and_backtest(factor_set, label, start_date, end_date, pool, topk, rebalance, benchmark):
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    years = list(range(start_dt.year - 1, end_dt.year + 1))

    fields = load_all_field_matrices(years)
    close = fields["close"]
    close_window = close.loc[start_dt:end_dt]
    trade_dates = close_window.index
    all_symbols = sorted(close.columns.tolist())
    mask = build_index_membership_matrix(pool, years, trade_dates, all_symbols)
    close_masked = apply_pool_mask(close_window, mask)
    forward_5 = close_masked.shift(-5) / close_masked - 1.0

    engine = ExpressionEngine()
    analyzer = FactorAnalyzer(quantiles=5, min_obs=30)

    factor_matrices = {}
    ic_weights = {}
    for name, expr in factor_set.items():
        try:
            mat = engine.eval(expr, fields)
        except Exception as e:
            logger.warning(f"{name}: 表达式失败 {e}")
            continue
        mat = apply_pool_mask(mat.loc[start_dt:end_dt], mask)
        if mat.notna().sum().sum() < 100:
            logger.warning(f"{name}: 数据不足")
            continue
        factor_matrices[name] = mat
        daily_ic = analyzer.compute_ic(mat, forward_5)
        valid = daily_ic.dropna(subset=["rank_ic"])
        if len(valid) > 0:
            mean_ic = valid["rank_ic"].mean()
            ic_std = valid["rank_ic"].std()
            icir = mean_ic / ic_std if ic_std > 0 else 0
            ic_weights[name] = max(0, icir)

    total_icir = sum(ic_weights.values())
    composite = None
    for name, mat in factor_matrices.items():
        w = ic_weights.get(name, 0) / total_icir if total_icir > 0 else 0
        ranked = mat.rank(axis=1, pct=True)
        composite = ranked * w if composite is None else composite + ranked * w
    composite = composite.rank(axis=1, pct=True)

    daily_ic_comp = analyzer.compute_ic(composite, forward_5)
    valid_comp = daily_ic_comp.dropna(subset=["rank_ic"])
    comp_ic = valid_comp["rank_ic"].mean()
    comp_icir = comp_ic / valid_comp["rank_ic"].std()

    # 回测
    pool_symbols = set()
    for col in mask.columns:
        if mask[col].any():
            pool_symbols.add(col)

    comp_long = composite.stack().reset_index()
    comp_long.columns = ["date", "symbol", "composite_score"]
    comp_long["date"] = comp_long["date"].dt.strftime("%Y%m%d")
    comp_long = comp_long[comp_long["symbol"].isin(pool_symbols)]

    storage = Storage()
    parts = []
    for year in range(int(start_date[:4]), int(end_date[:4]) + 1):
        df = storage.load_daily(year)
        if not df.empty:
            parts.append(df)
    df_bars = pd.concat(parts, ignore_index=True)
    df_bars["trade_date"] = pd.to_datetime(df_bars["trade_date"])
    df_bars = df_bars.rename(columns={"trade_date": "date"})
    df_bars["date"] = df_bars["date"].dt.strftime("%Y%m%d")
    df_bars = df_bars[df_bars["symbol"].isin(pool_symbols)]
    df_bars = df_bars[(df_bars["date"] >= start_date) & (df_bars["date"] <= end_date)]
    if "factor" in df_bars.columns:
        for col in ["open", "high", "low", "close", "amount"]:
            if col in df_bars.columns:
                df_bars[col] = df_bars[col] * df_bars["factor"]
    if "amount" in df_bars.columns and "volume" in df_bars.columns:
        df_bars["vwap"] = df_bars["amount"] * 10 / df_bars["volume"]
    else:
        df_bars["vwap"] = df_bars["close"]
    df_bars = df_bars.merge(comp_long, on=["symbol", "date"], how="left")

    class P(DataProvider):
        def __init__(self, bars_df):
            self.bars_df = bars_df
        def load_bars(self, symbols, start_date, end_date=None):
            df = self.bars_df[self.bars_df["symbol"].isin(symbols)].copy()
            df = df[(df["date"] >= start_date) & (df["date"] <= (end_date or "20991231"))]
            return df.sort_values(["symbol", "date"])
        def load_benchmark(self, benchmark, start_date, end_date=None):
            return pd.Series(dtype=float)

    config = StrategyConfig()
    config.id = label
    config.name = label
    config.symbols = sorted(pool_symbols)
    config.start_date = start_date
    config.end_date = end_date
    config.benchmark = benchmark
    config.order_by = "composite_score"
    config.order_by_topk = topk
    config.order_by_topk_buffer = 5
    config.order_by_topk_strict = True
    config.period = rebalance
    config.weight = "WeightEqually"
    config.capital = 1000000.0
    config.commission = 0.0003

    engine_bt = Engine(data_provider=P(df_bars))
    engine_bt.run(config)
    perf = PerformanceOne(engine_bt)
    metrics, _, _, _ = perf.calculate_statistics()

    return metrics, comp_ic, comp_icir, len(factor_matrices)


if __name__ == "__main__":
    # A: 进化引擎精英池（量价族）
    A = {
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
    }
    # B: A + 3 个基本面因子
    B = dict(A)
    B.update({
        "low_pe": "cs_rank(-pe_ttm)",
        "neg_netprofit_yoy": "cs_rank(-netprofit_yoy)",       # 取反（高成长跑输）
        "np_yoy_delta": "cs_rank(-ts_delta(netprofit_yoy, 60))",  # 取反
    })

    for label, factors in [("A 纯量价10因子", A), ("B +3基本面因子", B)]:
        m, ic, icir, n = build_and_backtest(
            factors, label, "20220101", "20240101", "000300.SH", 20, "RunWeekly", "510300.SH"
        )
        print(f"\n[{label}] n={n}, IC={ic:+.4f}, ICIR={icir:+.3f}")
        print(f"  年化={m['annual_return']:+.2%}, 夏普={m['sharpe_ratio']:.2f}, 回撤={m['mdd']:.2%}, 累计={m['total_return']:+.2%}")

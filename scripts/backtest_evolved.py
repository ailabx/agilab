"""
用进化产出的因子重新组合回测

对比两组：
  A) 原始 5 种子因子的 ICIR 加权组合（baseline）
  B) 加入进化产出低相关因子后的组合（evolved）
"""

import json
import logging
import time
from pathlib import Path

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

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)


def build_and_backtest(factor_set, label, start_date, end_date, pool, topk, rebalance, benchmark):
    """构建 composite 并回测"""
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    years = list(range(start_dt.year - 1, end_dt.year + 1))

    logger.info(f"\n加载因子宽表 {years}...")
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

    # 计算所有因子
    factor_matrices = {}
    ic_weights = {}

    logger.info(f"\n[{label}] 计算 {len(factor_set)} 个因子...")
    for name, expr in factor_set.items():
        mat = engine.eval(expr, fields)
        mat = apply_pool_mask(mat.loc[start_dt:end_dt], mask)
        factor_matrices[name] = mat
        daily_ic = analyzer.compute_ic(mat, forward_5)
        valid_ic = daily_ic.dropna(subset=["rank_ic"])
        if len(valid_ic) > 0:
            mean_ic = valid_ic["rank_ic"].mean()
            ic_std = valid_ic["rank_ic"].std()
            icir = mean_ic / ic_std if ic_std > 0 else 0
            ic_weights[name] = max(0, icir)
            logger.info(f"  {name}: IC={mean_ic:+.4f}, ICIR={icir:+.3f}")

    # ICIR 加权
    total_icir = sum(ic_weights.values())
    composite = None
    for name, mat in factor_matrices.items():
        w = ic_weights[name] / total_icir if total_icir > 0 else 1.0 / len(factor_matrices)
        ranked = mat.rank(axis=1, pct=True)
        if composite is None:
            composite = ranked * w
        else:
            composite = composite + ranked * w
        logger.info(f"  weight: {name} = {w:.3f}")

    composite = composite.rank(axis=1, pct=True)

    # 验证 composite
    daily_ic_comp = analyzer.compute_ic(composite, forward_5)
    valid_comp = daily_ic_comp.dropna(subset=["rank_ic"])
    comp_ic = valid_comp["rank_ic"].mean()
    comp_icir = comp_ic / valid_comp["rank_ic"].std() if valid_comp["rank_ic"].std() > 0 else 0
    logger.info(f"\n[{label}] Composite: IC={comp_ic:+.4f}, ICIR={comp_icir:+.3f}, Positive={((valid_comp['rank_ic']>0).mean()):.1%}")

    # 回测
    pool_symbols = set()
    for col in mask.columns:
        if mask[col].any():
            pool_symbols.add(col)

    comp_long = composite.stack().reset_index()
    comp_long.columns = ["date", "symbol", "composite_score"]
    comp_long["date"] = comp_long["date"].dt.strftime("%Y%m%d")
    comp_long = comp_long[comp_long["symbol"].isin(pool_symbols)]

    # 加载行情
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

    class PrecomputedDataProvider(DataProvider):
        def __init__(self, bars_df):
            self.bars_df = bars_df

        def load_bars(self, symbols, start_date, end_date=None):
            df = self.bars_df[self.bars_df["symbol"].isin(symbols)].copy()
            df = df[(df["date"] >= start_date) & (df["date"] <= (end_date or "20991231"))]
            return df.sort_values(["symbol", "date"])

        def load_benchmark(self, benchmark, start_date, end_date=None):
            # 用沪深300指数的 close 算收益
            df = self.bars_df[self.bars_df["symbol"] == benchmark].copy()
            if df.empty:
                # 尝试用池子均值做基准
                return pd.Series(dtype=float)
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").set_index("date")
            return df["close"].pct_change().fillna(0)

    provider = PrecomputedDataProvider(df_bars)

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

    logger.info(f"\n[{label}] 回测: topk={topk}, rebalance={rebalance}")
    engine_bt = Engine(data_provider=provider)
    engine_bt.run(config)

    perf = PerformanceOne(engine_bt)
    metrics, _, _, _ = perf.calculate_statistics()

    print(f"\n{'='*60}")
    print(f"[{label}]")
    print(f"{'='*60}")
    print(f"因子数:       {len(factor_set)}")
    print(f"Composite IC: {comp_ic:+.4f}")
    print(f"Composite ICIR: {comp_icir:+.3f}")
    print(f"累计收益:     {metrics['total_return']:+.2%}")
    print(f"年化收益:     {metrics['annual_return']:+.2%}")
    print(f"年化波动:     {metrics['return_std']:.2%}")
    print(f"夏普比率:     {metrics['sharpe_ratio']:.2f}")
    print(f"最大回撤:     {metrics['mdd']:.2%}")

    return metrics, comp_ic, comp_icir


if __name__ == "__main__":
    start_date = "20220101"
    end_date = "20240101"
    pool = "000300.SH"
    benchmark = "510300.SH"

    # A) 原始种子因子
    baseline_factors = {
        "turnover_anomaly": "cs_rank(-ts_mean(turnover_rate, 5))",
        "atr_ratio": "cs_rank(ts_atr(high, low, close, 14) / close)",
        "low_volatility": "cs_rank(-ts_std(ts_return(close, 1), 20))",
        "rev_10": "cs_rank(-ts_return(close, 10))",
        "price_position": "cs_rank(-(close - ts_min(low, 20)) / (ts_max(high, 20) - ts_min(low, 20) + 0.001))",
    }

    # B) 加入进化产出的低相关因子
    evolved_factors = dict(baseline_factors)
    evolved_factors.update({
        # 结构变异：换手率 EMA 变异（ICIR 0.350，比原始 0.315 高）
        "turnover_ema": "cs_scale(-ts_ema(turnover_rate, 5))",
        # 结构变异：价格位置窗口变异（IC 0.051，换手极低）
        "price_pos_40": "cs_rank(-(close - ts_min(low, 40)) / (ts_max(high, 15) - ts_min(low, 40) + 0.001))",
        # LLM 交叉：换手率×价格位置的偏度（corr=0.40，低相关）
        "turnover_price_skew": "cs_rank(ts_skew(cs_scale(-ts_ema(turnover_rate, 5)) * ((close - ts_min(low, 20)) / (ts_max(high, 20) - ts_min(low, 20) + 0.001)), 20))",
        # LLM 变异：价格位置的偏度（corr=0.42，低相关）
        "price_pos_skew": "cs_rank(ts_skew((close - ts_min(low, 40)) / (ts_max(high, 15) - ts_min(low, 40) + 0.001), 20))",
        # LLM 变异：换手率 zscore 时序平滑（corr=0.40，低相关）
        "turnover_zscore_smooth": "cs_scale(ts_zscore(-ts_ema(turnover_rate, 5), 10))",
        # 结构变异：线性衰减换手率（ICIR 0.343，单调性 0.975）
        "turnover_decay": "cs_zscore(-ts_decay_linear(turnover_rate, 5))",
    })

    # 回测对比
    configs = [
        {"topk": 20, "rebalance": "RunWeekly"},
        {"topk": 30, "rebalance": "RunWeekly"},
    ]

    all_results = []
    for cfg in configs:
        print(f"\n{'#'*60}")
        print(f"配置: topk={cfg['topk']}, rebalance={cfg['rebalance']}")
        print(f"{'#'*60}")

        m_base, ic_base, icir_base = build_and_backtest(
            baseline_factors, f"baseline_5f", start_date, end_date, pool,
            cfg["topk"], cfg["rebalance"], benchmark
        )

        m_evol, ic_evol, icir_evol = build_and_backtest(
            evolved_factors, f"evolved_11f", start_date, end_date, pool,
            cfg["topk"], cfg["rebalance"], benchmark
        )

        all_results.append({
            "config": cfg,
            "baseline": {"ic": ic_base, "icir": icir_base, "annual": m_base["annual_return"], "sharpe": m_base["sharpe_ratio"], "mdd": m_base["mdd"]},
            "evolved": {"ic": ic_evol, "icir": icir_evol, "annual": m_evol["annual_return"], "sharpe": m_evol["sharpe_ratio"], "mdd": m_evol["mdd"]},
        })

    # 汇总
    print(f"\n{'='*80}")
    print("Baseline vs Evolved 对比")
    print(f"{'='*80}")
    print(f"{'配置':>25s} | {'版本':>8s} | {'IC':>7s} | {'ICIR':>6s} | {'年化':>7s} | {'夏普':>6s} | {'回撤':>7s} | {'超额':>7s}")
    print("-" * 90)
    for r in all_results:
        cfg_str = f"topk={r['config']['topk']}, {r['config']['rebalance']}"
        for version in ["baseline", "evolved"]:
            d = r[version]
            alpha = d["annual"] - r["baseline"]["annual"] if version == "evolved" else 0
            print(f"{cfg_str:>25s} | {version:>8s} | {d['ic']:>+7.4f} | {d['icir']:>+6.3f} | {d['annual']:>+7.2%} | {d['sharpe']:>6.2f} | {d['mdd']:>+7.2%} | {alpha:>+7.2%}")

"""
多因子组合回测

流程:
  1. 加载因子宽表，计算 6 个种子因子的矩阵
  2. ICIR 加权合成 composite score
  3. 用 backtest 引擎回测：每日选 top-20，等权持仓，5日换仓
"""

import logging
import time

import numpy as np
import pandas as pd

from alphalab.backtest import backtest
from alphalab.data.index_weight import apply_pool_mask, build_index_membership_matrix
from alphalab.data.storage import Storage
from alphalab.lab.factors.analysis import FactorAnalyzer, load_all_field_matrices
from alphalab.lab.factors.expression import ExpressionEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)


def build_composite_factor(
    start_date="20220101",
    end_date="20240101",
    pool="000300.SH",
    horizon=5,
    topk=20,
):
    """构建 ICIR 加权的 composite 因子，返回 (composite_matrix, close_matrix, pool_symbols)"""

    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    years = list(range(start_dt.year - 1, end_dt.year + 1))

    logger.info(f"加载因子宽表 {years}...")
    t0 = time.time()
    fields = load_all_field_matrices(years)
    logger.info(f"加载耗时 {time.time()-t0:.1f}s")

    close = fields["close"]
    close_window = close.loc[start_dt:end_dt]
    trade_dates = close_window.index
    all_symbols = sorted(close.columns.tolist())

    # pool mask
    logger.info(f"构建 {pool} 成分股 mask...")
    mask = build_index_membership_matrix(pool, years, trade_dates, all_symbols)
    close_masked = apply_pool_mask(close_window, mask)
    forward_h = close_masked.shift(-horizon) / close_masked - 1.0

    # 种子因子（方向已调整为正向 IC）
    seed_factors = {
        "turnover_anomaly": "cs_rank(-ts_mean(turnover_rate, 5))",
        "atr_ratio": "cs_rank(ts_atr(high, low, close, 14) / close)",
        "low_volatility": "cs_rank(-ts_std(ts_return(close, 1), 20))",
        "rev_10": "cs_rank(-ts_return(close, 10))",
        "price_position": "cs_rank(-(close - ts_min(low, 20)) / (ts_max(high, 20) - ts_min(low, 20) + 0.001))",
    }

    engine = ExpressionEngine()
    analyzer = FactorAnalyzer(quantiles=5, min_obs=30)

    # 计算每个因子 IC + 矩阵
    factor_matrices = {}
    ic_weights = {}

    logger.info(f"\n计算 {len(seed_factors)} 个种子因子...")
    for name, expr in seed_factors.items():
        mat = engine.eval(expr, fields)
        mat = apply_pool_mask(mat.loc[start_dt:end_dt], mask)
        factor_matrices[name] = mat

        daily_ic = analyzer.compute_ic(mat, forward_h)
        valid_ic = daily_ic.dropna(subset=["rank_ic"])
        if len(valid_ic) > 0:
            mean_ic = valid_ic["rank_ic"].mean()
            ic_std = valid_ic["rank_ic"].std()
            icir = mean_ic / ic_std if ic_std > 0 else 0
            ic_weights[name] = max(0, icir)
            logger.info(f"  {name}: IC={mean_ic:+.4f}, ICIR={icir:+.3f}, weight={icir/max(sum(v for v in ic_weights.values()), 0.001):.3f}")

    # ICIR 加权合成
    total_icir = sum(ic_weights.values())
    logger.info(f"\nICIR 加权合成 (total ICIR={total_icir:.3f})...")

    composite = None
    for name, mat in factor_matrices.items():
        w = ic_weights[name] / total_icir if total_icir > 0 else 1.0 / len(factor_matrices)
        ranked = mat.rank(axis=1, pct=True)
        if composite is None:
            composite = ranked * w
        else:
            composite = composite + ranked * w
        logger.info(f"  {name}: weight={w:.3f}")

    # 最终 rank
    composite = composite.rank(axis=1, pct=True)

    # 验证
    daily_ic_comp = analyzer.compute_ic(composite, forward_h)
    valid_comp = daily_ic_comp.dropna(subset=["rank_ic"])
    comp_ic = valid_comp["rank_ic"].mean()
    comp_icir = comp_ic / valid_comp["rank_ic"].std() if valid_comp["rank_ic"].std() > 0 else 0
    logger.info(f"\nComposite Factor:")
    logger.info(f"  Mean Rank IC: {comp_ic:+.4f}")
    logger.info(f"  ICIR: {comp_icir:+.3f}")
    logger.info(f"  Positive rate: {(valid_comp['rank_ic'] > 0).mean():.2%}")

    return composite, close_window, mask, years


def run_backtest(
    composite_matrix,
    close_window,
    pool_symbols,
    start_date="20220101",
    end_date="20240101",
    topk=20,
    rebalance="RunDaily",
    benchmark="510300.SH",
):
    """用预计算的 composite 因子跑回测"""

    # 把 composite 从 date×symbol 矩阵转为长表
    comp_long = composite_matrix.stack().reset_index()
    comp_long.columns = ["date", "symbol", "composite_score"]
    comp_long["date"] = comp_long["date"].dt.strftime("%Y%m%d")

    # 只保留 pool 内的 symbol
    pool_sym_list = sorted(pool_symbols)
    comp_long = comp_long[comp_long["symbol"].isin(pool_sym_list)]

    # 加载行情数据
    storage = Storage()
    start_year = int(start_date[:4])
    end_year = int(end_date[:4])

    parts = []
    for year in range(start_year, end_year + 1):
        df = storage.load_daily(year)
        if not df.empty:
            parts.append(df)
    df_bars = pd.concat(parts, ignore_index=True)
    df_bars["trade_date"] = pd.to_datetime(df_bars["trade_date"])
    df_bars = df_bars.rename(columns={"trade_date": "date"})
    df_bars["date"] = df_bars["date"].dt.strftime("%Y%m%d")

    # 只保留 pool 内的 symbol
    df_bars = df_bars[df_bars["symbol"].isin(pool_sym_list)]
    df_bars = df_bars[(df_bars["date"] >= start_date) & (df_bars["date"] <= end_date)]

    # 后复权
    if "factor" in df_bars.columns:
        for col in ["open", "high", "low", "close", "amount"]:
            if col in df_bars.columns:
                df_bars[col] = df_bars[col] * df_bars["factor"]

    # vwap
    if "amount" in df_bars.columns and "volume" in df_bars.columns:
        df_bars["vwap"] = df_bars["amount"] * 10 / df_bars["volume"]
    else:
        df_bars["vwap"] = df_bars["close"]

    # 注入 composite_score
    df_bars = df_bars.merge(comp_long, on=["symbol", "date"], how="left")

    logger.info(f"回测数据: {len(df_bars)} 条, {df_bars['symbol'].nunique()} 只股票")
    logger.info(f"composite_score 非空率: {df_bars['composite_score'].notna().mean():.2%}")

    # 用自定义 DataProvider 注入 composite
    from alphalab.backtest.data_provider import DataProvider

    class PrecomputedDataProvider(DataProvider):
        def __init__(self, bars_df, comp_df):
            self.bars_df = bars_df
            self.comp_df = comp_df

        def load_bars(self, symbols, start_date, end_date=None):
            df = self.bars_df[self.bars_df["symbol"].isin(symbols)].copy()
            df = df[(df["date"] >= start_date) & (df["date"] <= (end_date or "20991231"))]
            return df.sort_values(["symbol", "date"])

        def load_benchmark(self, benchmark, start_date, end_date=None):
            # 从行情数据中加载基准
            df = self.bars_df[self.bars_df["symbol"] == benchmark].copy()
            if df.empty:
                return pd.Series(dtype=float)
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").set_index("date")
            return df["close"].pct_change().fillna(0)

    provider = PrecomputedDataProvider(df_bars, comp_long)

    # 回测配置
    config_dict = {
        "id": "composite_factor",
        "name": "CSI300_h5_composite",
        "symbols": pool_sym_list,
        "start_date": start_date,
        "end_date": end_date,
        "benchmark": benchmark,
        "order_by": "composite_score",
        "order_by_topk": topk,
        "order_by_topk_buffer": 5,
        "order_by_topk_strict": True,
        "period": rebalance,
        "weight": "WeightEqually",
        "capital": 1000000.0,
        "commission": 0.0003,
    }

    logger.info(f"\n开始回测: topk={topk}, rebalance={rebalance}")
    logger.info(f"区间: {start_date} ~ {end_date}")

    # 用自定义 provider 跑回测
    from alphalab.backtest.engine import Engine
    from alphalab.backtest.performance import PerformanceOne
    from alphalab.backtest.strategy import StrategyConfig

    config = StrategyConfig()
    for k, v in config_dict.items():
        setattr(config, k, v)

    engine = Engine(data_provider=provider)
    engine.run(config)

    perf = PerformanceOne(engine)
    metrics, equity_dict, benchmark_dict, drawdown_dict = perf.calculate_statistics()

    # 打印结果
    print("\n" + "=" * 60)
    print("回测结果")
    print("=" * 60)
    print(f"策略名称:     {config_dict['name']}")
    print(f"回测区间:     {start_date} ~ {end_date}")
    print(f"持仓数量:     top-{topk}")
    print(f"调仓频率:     {rebalance}")
    print(f"佣金率:       {config_dict['commission']}")
    print(f"初始资金:     {config_dict['capital']:,.0f}")
    print("-" * 60)
    print(f"累计收益:     {metrics['total_return']:+.2%}")
    print(f"年化收益:     {metrics['annual_return']:+.2%}")
    print(f"年化波动:     {metrics['return_std']:.2%}")
    print(f"夏普比率:     {metrics['sharpe_ratio']:.2f}")
    print(f"最大回撤:     {metrics['mdd']:.2%}")
    print(f"回撤起点:     {metrics['mdd_start']}")
    print(f"回撤终点:     {metrics['mdd_end']}")
    print(f"盈利天数:     {metrics['profit_days']}")
    print(f"亏损天数:     {metrics['loss_days']}")
    if metrics.get("annual_return_benchmark"):
        print(f"基准年化:     {metrics['annual_return_benchmark']:+.2%}")
        alpha = metrics["annual_return"] - metrics["annual_return_benchmark"]
        print(f"超额年化:     {alpha:+.2%}")
    print("-" * 60)

    # 保存净值曲线
    df_equity = pd.DataFrame({
        "strategy": pd.Series(equity_dict, dtype=float),
        "benchmark": pd.Series(benchmark_dict, dtype=float),
    })
    df_equity.index.name = "date"
    df_equity.index = pd.to_datetime(df_equity.index, format="%Y%m%d")

    # 保存
    output_path = f"~/.agilab/alphaminer/backtest_{start_date}_{end_date}.csv"
    import os
    output_path = os.path.expanduser(output_path)
    df_equity.to_csv(output_path)
    print(f"净值曲线已保存: {output_path}")

    return metrics, df_equity


if __name__ == "__main__":
    # 1. 构建 composite 因子
    composite, close_window, mask, years = build_composite_factor(
        start_date="20220101",
        end_date="20240101",
        pool="000300.SH",
        horizon=5,
    )

    # 获取 pool 内的 symbol 列表
    pool_symbols = set()
    for col in mask.columns:
        if mask[col].any():
            pool_symbols.add(col)

    # 2. 回测多组参数对比
    configs = [
        {"topk": 20, "rebalance": "RunWeekly"},
        {"topk": 30, "rebalance": "RunWeekly"},
        {"topk": 50, "rebalance": "RunWeekly"},
        {"topk": 30, "rebalance": "RunMonthly"},
        {"topk": 50, "rebalance": "RunMonthly"},
    ]

    results = []
    for cfg in configs:
        print(f"\n{'='*60}")
        print(f"回测配置: topk={cfg['topk']}, rebalance={cfg['rebalance']}")
        print(f"{'='*60}")
        metrics, df_equity = run_backtest(
            composite_matrix=composite,
            close_window=close_window,
            pool_symbols=pool_symbols,
            start_date="20220101",
            end_date="20240101",
            topk=cfg["topk"],
            rebalance=cfg["rebalance"],
            benchmark="510300.SH",
        )
        results.append({
            "config": cfg,
            "annual_return": metrics["annual_return"],
            "sharpe": metrics["sharpe_ratio"],
            "mdd": metrics["mdd"],
            "total_return": metrics["total_return"],
            "benchmark_annual": metrics.get("annual_return_benchmark", 0),
        })

    # 汇总对比
    print(f"\n{'='*60}")
    print("参数对比汇总")
    print(f"{'='*60}")
    print(f"{'配置':>25s} | {'年化':>8s} | {'夏普':>6s} | {'回撤':>8s} | {'基准年化':>8s} | {'超额':>8s}")
    print("-" * 80)
    for r in results:
        cfg_str = f"topk={r['config']['topk']}, {r['config']['rebalance']}"
        alpha = r["annual_return"] - r["benchmark_annual"]
        print(f"{cfg_str:>25s} | {r['annual_return']:>+7.2%} | {r['sharpe']:>6.2f} | {r['mdd']:>+7.2%} | {r['benchmark_annual']:>+7.2%} | {alpha:>+7.2%}")

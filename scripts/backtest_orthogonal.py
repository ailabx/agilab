"""
正交化因子组合回测

对因子矩阵做截面 Gram-Schmidt 正交化，只保留每个因子的独立信息分量，
然后用正交化后的 ICIR 加权组合。
对比三组：
  A) baseline 5 因子（无正交）
  B) evolved 11 因子（无正交）
  C) evolved 11 因子（正交化后）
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)


def orthogonalize_factors(factor_matrices, forward_returns, min_obs=30):
    """
    截面 Gram-Schmidt 正交化。

    按 ICIR 从高到低排序，逐个正交化：
    每个因子减去与前面所有因子的截面回归残差。

    Returns:
        正交化后的因子矩阵 dict，保留的因子名列表
    """
    analyzer = FactorAnalyzer(quantiles=5, min_obs=min_obs)

    # 1. 计算每个因子的 ICIR
    ic_stats = {}
    for name, mat in factor_matrices.items():
        daily_ic = analyzer.compute_ic(mat, forward_returns)
        valid = daily_ic.dropna(subset=["rank_ic"])
        if len(valid) > 0:
            mean_ic = valid["rank_ic"].mean()
            ic_std = valid["rank_ic"].std()
            icir = mean_ic / ic_std if ic_std > 0 else 0
            ic_stats[name] = {"ic": mean_ic, "icir": icir}
        else:
            ic_stats[name] = {"ic": 0, "icir": 0}

    # 2. 按 |ICIR| 降序排序
    sorted_names = sorted(ic_stats.keys(), key=lambda n: abs(ic_stats[n]["icir"]), reverse=True)
    logger.info(f"\n正交化顺序 (按 |ICIR| 降序):")
    for i, name in enumerate(sorted_names):
        logger.info(f"  {i+1}. {name}: IC={ic_stats[name]['ic']:+.4f}, ICIR={ic_stats[name]['icir']:+.3f}")

    # 3. Gram-Schmidt 正交化
    ortho_matrices = {}
    retained = []
    residual_factors = []  # 已保留的正交因子矩阵

    for name in sorted_names:
        mat = factor_matrices[name].copy()

        # 减去与前面所有因子的截面回归残差
        for prev_mat in residual_factors:
            # 对齐
            common_dates = mat.index.intersection(prev_mat.index)
            common_cols = mat.columns.intersection(prev_mat.columns)
            if len(common_dates) < 10 or len(common_cols) < 10:
                continue

            # 逐日截面回归：mat = beta * prev_mat + residual
            # 向量化：对每个日期，beta = cov(mat, prev) / var(prev)
            m = mat.loc[common_dates, common_cols]
            p = prev_mat.loc[common_dates, common_cols]

            # rank 后做回归（更稳健）
            m_ranked = m.rank(axis=1, pct=True)
            p_ranked = p.rank(axis=1, pct=True)

            # 截面 beta: cov / var
            m_mean = m_ranked.mean(axis=1)
            p_mean = p_ranked.mean(axis=1)
            m_centered = m_ranked.sub(m_mean, axis=0)
            p_centered = p_ranked.sub(p_mean, axis=0)

            cov = (m_centered * p_centered).sum(axis=1)
            var_p = (p_centered ** 2).sum(axis=1)
            beta = cov / var_p.replace(0, np.nan)

            # 残差 = m_ranked - beta * p_ranked
            residual = m_ranked.sub(beta * p_ranked.sum(axis=1), axis=0)  # 不对

            # 正确：逐日做 residual = m - beta * p
            # beta 是 series (逐日), p 是 DataFrame
            mat_aligned = mat.loc[common_dates, common_cols]
            prev_aligned = prev_mat.loc[common_dates, common_cols]

            m_r = mat_aligned.rank(axis=1, pct=True)
            p_r = prev_aligned.rank(axis=1, pct=True)

            m_c = m_r.sub(m_r.mean(axis=1), axis=0)
            p_c = p_r.sub(p_r.mean(axis=1), axis=0)

            cov_dp = (m_c * p_c).sum(axis=1)
            var_dp = (p_c ** 2).sum(axis=1)
            beta_dp = cov_dp / var_dp.replace(0, np.nan)

            # residual = m_r - beta_dp * p_r (broadcast)
            mat.loc[common_dates, common_cols] = m_r.sub(beta_dp, axis=0) * 0 + m_r  # placeholder
            # 直接算
            ortho = m_r.sub(beta_dp * p_r.mean(axis=1), axis=0)  # 不对

            # 重写：简单的逐日截面回归
            for dt in common_dates:
                m_row = mat_aligned.loc[dt]
                p_row = prev_aligned.loc[dt]
                valid_mask = m_row.notna() & p_row.notna()
                if valid_mask.sum() < min_obs:
                    continue
                m_v = m_row[valid_mask]
                p_v = p_row[valid_mask]
                # beta = cov(m,p) / var(p)
                if p_v.std() == 0:
                    continue
                beta_scalar = m_v.cov(p_v) / p_v.var()
                mat.loc[dt, valid_mask.index[valid_mask]] = m_v - beta_scalar * p_v

        ortho_matrices[name] = mat
        retained.append(name)
        residual_factors.append(mat)

        # 重新计算正交化后的 IC
        daily_ic = analyzer.compute_ic(mat, forward_returns)
        valid = daily_ic.dropna(subset=["rank_ic"])
        if len(valid) > 0:
            new_ic = valid["rank_ic"].mean()
            new_icir = new_ic / valid["rank_ic"].std() if valid["rank_ic"].std() > 0 else 0
            logger.info(f"  正交化后 {name}: IC={new_ic:+.4f}, ICIR={new_icir:+.3f}")

    return ortho_matrices, retained, ic_stats


def build_composite_and_backtest(
    factor_set, label, start_date, end_date, pool, topk, rebalance, benchmark,
    orthogonalize=False,
):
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

    # 计算因子矩阵
    factor_matrices = {}
    logger.info(f"\n[{label}] 计算 {len(factor_set)} 个因子...")
    for name, expr in factor_set.items():
        mat = engine.eval(expr, fields)
        mat = apply_pool_mask(mat.loc[start_dt:end_dt], mask)
        factor_matrices[name] = mat

    # 正交化
    if orthogonalize:
        logger.info(f"\n[{label}] 执行正交化...")
        factor_matrices, retained, ic_stats = orthogonalize_factors(factor_matrices, forward_5)
        # 过滤掉正交化后 ICIR 太低的
        factor_matrices = {k: v for k, v in factor_matrices.items()
                          if abs(ic_stats.get(k, {}).get("icir", 0)) > 0.05}
        logger.info(f"正交化后保留 {len(factor_matrices)} 个因子")

    # 计算 ICIR 权重
    ic_weights = {}
    for name, mat in factor_matrices.items():
        daily_ic = analyzer.compute_ic(mat, forward_5)
        valid = daily_ic.dropna(subset=["rank_ic"])
        if len(valid) > 0:
            mean_ic = valid["rank_ic"].mean()
            ic_std = valid["rank_ic"].std()
            icir = mean_ic / ic_std if ic_std > 0 else 0
            ic_weights[name] = max(0, icir)
            logger.info(f"  {name}: IC={mean_ic:+.4f}, ICIR={icir:+.3f}")

    # ICIR 加权合成
    total_icir = sum(ic_weights.values())
    composite = None
    for name, mat in factor_matrices.items():
        w = ic_weights[name] / total_icir if total_icir > 0 else 1.0 / len(factor_matrices)
        ranked = mat.rank(axis=1, pct=True)
        if composite is None:
            composite = ranked * w
        else:
            composite = composite + ranked * w
    composite = composite.rank(axis=1, pct=True)

    # 验证
    daily_ic_comp = analyzer.compute_ic(composite, forward_5)
    valid_comp = daily_ic_comp.dropna(subset=["rank_ic"])
    comp_ic = valid_comp["rank_ic"].mean()
    comp_icir = comp_ic / valid_comp["rank_ic"].std() if valid_comp["rank_ic"].std() > 0 else 0
    logger.info(f"\n[{label}] Composite: IC={comp_ic:+.4f}, ICIR={comp_icir:+.3f}")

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

    class PrecomputedDataProvider(DataProvider):
        def __init__(self, bars_df):
            self.bars_df = bars_df
        def load_bars(self, symbols, start_date, end_date=None):
            df = self.bars_df[self.bars_df["symbol"].isin(symbols)].copy()
            df = df[(df["date"] >= start_date) & (df["date"] <= (end_date or "20991231"))]
            return df.sort_values(["symbol", "date"])
        def load_benchmark(self, benchmark, start_date, end_date=None):
            df = self.bars_df[self.bars_df["symbol"] == benchmark].copy()
            if df.empty:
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
    print(f"夏普比率:     {metrics['sharpe_ratio']:.2f}")
    print(f"最大回撤:     {metrics['mdd']:.2%}")

    return metrics, comp_ic, comp_icir


if __name__ == "__main__":
    start_date = "20220101"
    end_date = "20240101"
    pool = "000300.SH"
    benchmark = "510300.SH"
    topk = 20
    rebalance = "RunWeekly"

    baseline_factors = {
        "turnover_anomaly": "cs_rank(-ts_mean(turnover_rate, 5))",
        "atr_ratio": "cs_rank(ts_atr(high, low, close, 14) / close)",
        "low_volatility": "cs_rank(-ts_std(ts_return(close, 1), 20))",
        "rev_10": "cs_rank(-ts_return(close, 10))",
        "price_position": "cs_rank(-(close - ts_min(low, 20)) / (ts_max(high, 20) - ts_min(low, 20) + 0.001))",
    }

    evolved_factors = dict(baseline_factors)
    evolved_factors.update({
        "turnover_ema": "cs_scale(-ts_ema(turnover_rate, 5))",
        "price_pos_40": "cs_rank(-(close - ts_min(low, 40)) / (ts_max(high, 15) - ts_min(low, 40) + 0.001))",
        "turnover_price_skew": "cs_rank(ts_skew(cs_scale(-ts_ema(turnover_rate, 5)) * ((close - ts_min(low, 20)) / (ts_max(high, 20) - ts_min(low, 20) + 0.001)), 20))",
        "price_pos_skew": "cs_rank(ts_skew((close - ts_min(low, 40)) / (ts_max(high, 15) - ts_min(low, 40) + 0.001), 20))",
        "turnover_zscore_smooth": "cs_scale(ts_zscore(-ts_ema(turnover_rate, 5), 10))",
        "turnover_decay": "cs_zscore(-ts_decay_linear(turnover_rate, 5))",
    })

    # A) baseline 无正交
    m_a, ic_a, icir_a = build_composite_and_backtest(
        baseline_factors, "A_baseline_5f", start_date, end_date, pool,
        topk, rebalance, benchmark, orthogonalize=False
    )

    # B) evolved 无正交
    m_b, ic_b, icir_b = build_composite_and_backtest(
        evolved_factors, "B_evolved_11f_no_orth", start_date, end_date, pool,
        topk, rebalance, benchmark, orthogonalize=False
    )

    # C) evolved 正交化
    m_c, ic_c, icir_c = build_composite_and_backtest(
        evolved_factors, "C_evolved_11f_orth", start_date, end_date, pool,
        topk, rebalance, benchmark, orthogonalize=True
    )

    # 汇总
    print(f"\n{'='*80}")
    print("三组对比")
    print(f"{'='*80}")
    print(f"{'版本':>25s} | {'因子数':>5s} | {'IC':>7s} | {'ICIR':>6s} | {'年化':>7s} | {'夏普':>6s} | {'回撤':>7s}")
    print("-" * 80)
    for label, m, ic, icir, nf in [
        ("A baseline 5f", m_a, ic_a, icir_a, 5),
        ("B evolved 11f no-orth", m_b, ic_b, icir_b, 11),
        ("C evolved 11f orth", m_c, ic_c, icir_c, 11),
    ]:
        print(f"{label:>25s} | {nf:>5d} | {ic:>+7.4f} | {icir:>+6.3f} | {m['annual_return']:>+7.2%} | {m['sharpe_ratio']:>6.2f} | {m['mdd']:>+7.2%}")

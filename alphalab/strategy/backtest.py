"""向量化回测引擎

回测流程：
1. 读取因子矩阵
2. 生成信号
3. 构建目标权重
4. 按日收益率计算组合收益
5. 输出收益曲线、回撤、夏普等指标
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import BacktestConfig, StrategyConfig
from .portfolio import PortfolioBuilder
from .signal import SignalGenerator


def _load_factor_matrix(name: str, years: List[int]) -> pd.DataFrame:
    """从 factor 宽表加载因子矩阵"""
    from alphalab.config import DATALAKE_DIR

    parts = []
    for year in years:
        path = DATALAKE_DIR / "parquet" / "factors" / f"year={year}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        if name not in df.columns:
            continue
        parts.append(df[["symbol", "trade_date", name]])
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df.pivot(index="trade_date", columns="symbol", values=name)


def _load_close_matrix(years: List[int]) -> pd.DataFrame:
    """加载后复权收盘价矩阵"""
    from alphalab.data.storage import Storage

    parts = []
    storage = Storage()
    for year in years:
        df = storage.load_daily(year)
        if df.empty:
            continue
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    # 后复权
    if "factor" in df.columns and "close" in df.columns:
        df["close_hfq"] = df["close"] * df["factor"]
    else:
        df["close_hfq"] = df["close"]
    return df.pivot(index="trade_date", columns="symbol", values="close_hfq")


@dataclass
class BacktestResult:
    """回测结果"""

    strategy_name: str
    dates: pd.DatetimeIndex = field(default_factory=lambda: pd.DatetimeIndex([]))
    daily_return: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    cumulative_return: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    nav: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    turnover: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    benchmark_return: Optional[pd.Series] = None
    benchmark_cum: Optional[pd.Series] = None
    metrics: Dict[str, float] = field(default_factory=dict)
    holdings: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())
    weights: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())
    trades: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())

    def summary(self) -> Dict[str, float]:
        return self.metrics


class BacktestEngine:
    """向量化回测引擎"""

    def __init__(self, config: StrategyConfig):
        self.config = config
        self.signal_generator = SignalGenerator(config.signal)
        self.portfolio_builder = PortfolioBuilder(config.weight)

    def run(self, years: Optional[List[int]] = None) -> BacktestResult:
        """执行回测"""
        bt = self.config.backtest
        start = pd.to_datetime(bt.start_date)
        end = pd.to_datetime(bt.end_date)

        if years is None:
            years = list(range(start.year, end.year + 1))

        # 1. 读取因子/收盘价
        factor_name = self.config.signal.factor or ""
        score = _load_factor_matrix(factor_name, years)
        close = _load_close_matrix(years)

        if score.empty:
            raise ValueError(f"因子 {factor_name} 数据为空，请先计算因子")
        if close.empty:
            raise ValueError("行情数据为空")

        # 对齐日期和列
        common_dates = score.index.intersection(close.index)
        score = score.loc[common_dates]
        close = close.loc[common_dates]

        # 统一列顺序，避免 reindex_like 错位
        common_cols = score.columns.intersection(close.columns)
        score = score[common_cols]
        close = close[common_cols]

        # 过滤异常收益率（除权/复权导致的跳空）
        returns = close.pct_change()
        returns = returns.where(returns.abs() < 0.5, np.nan)

        # 2. 生成信号
        # TODO: 后续可加入更复杂的可交易 mask 和过滤
        signal_result = self.signal_generator.generate(score, price_df=close)

        # 3. 构建权重
        portfolio_result = self.portfolio_builder.build(
            signal_result.direction, score=signal_result.raw_score, returns=returns
        )
        weights = portfolio_result.weights

        # 4. 计算组合收益
        # 简化假设：信号在 t 日收盘后生成，t+1 日开盘按目标权重建仓，t+1 日收益为 weights[t] * returns[t+1]
        # 为避免 lookahead，权重对齐到前一天
        target_weights = weights.shift(1)
        daily_return = (target_weights * returns).sum(axis=1)

        # 扣除交易成本与滑点
        if bt.commission or bt.slippage:
            traded = target_weights.diff().abs().sum(axis=1)
            cost = (bt.commission or 0) * traded + (bt.slippage or 0) * traded
            daily_return = daily_return - cost.shift(1).fillna(0)

        # 5. 计算基准
        benchmark_return = None
        benchmark_cum = None
        if bt.benchmark:
            benchmark_return = self._load_benchmark(bt.benchmark, years)
            if benchmark_return is not None:
                benchmark_cum = (1 + benchmark_return).cumprod()

        # 6. 汇总指标
        nav = (1 + daily_return).cumprod()
        metrics = self._calc_metrics(daily_return, nav, benchmark_return)

        return BacktestResult(
            strategy_name=self.config.name,
            dates=daily_return.index,
            daily_return=daily_return,
            cumulative_return=nav - 1,
            nav=nav,
            turnover=portfolio_result.turnover,
            benchmark_return=benchmark_return,
            benchmark_cum=benchmark_cum,
            metrics=metrics,
            holdings=(weights != 0).astype(int),
            weights=weights,
            trades=target_weights.diff().abs(),
        )

    def _load_benchmark(self, benchmark_code: str, years: List[int]) -> Optional[pd.Series]:
        """加载基准收益序列"""
        from alphalab.data.storage import Storage

        storage = Storage()
        parts = []
        for year in years:
            df = storage.load_daily(year)
            if df.empty:
                continue
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            parts.append(df)
        if not parts:
            return None
        df = pd.concat(parts, ignore_index=True)
        df["close_hfq"] = df["close"] * df.get("factor", 1)
        bench_df = df[df["symbol"] == benchmark_code]
        if bench_df.empty:
            return None
        bench_df = bench_df.sort_values("trade_date")
        returns = bench_df.set_index("trade_date")["close_hfq"].pct_change().fillna(0)
        return returns

    def _calc_metrics(
        self,
        daily_return: pd.Series,
        nav: pd.Series,
        benchmark_return: Optional[pd.Series],
    ) -> Dict[str, float]:
        """计算回测指标"""
        metrics = {}
        total_return = nav.iloc[-1] - 1 if len(nav) > 0 else 0.0
        annual_return = (1 + total_return) ** (252 / len(daily_return)) - 1 if len(daily_return) > 1 else 0.0
        volatility = daily_return.std() * np.sqrt(252)
        sharpe = (annual_return / volatility) if volatility != 0 else 0.0

        # 最大回撤
        cummax = nav.cummax()
        drawdown = (nav - cummax) / cummax
        max_drawdown = drawdown.min()

        metrics["total_return"] = total_return
        metrics["annual_return"] = annual_return
        metrics["annual_volatility"] = volatility
        metrics["sharpe_ratio"] = sharpe
        metrics["max_drawdown"] = max_drawdown
        metrics["trading_days"] = len(daily_return)
        metrics["calmar_ratio"] = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0.0

        # 胜率
        win_rate = (daily_return > 0).sum() / (daily_return != 0).sum() if (daily_return != 0).any() else 0.0
        metrics["win_rate"] = win_rate

        # 基准相关
        if benchmark_return is not None:
            bench_nav = (1 + benchmark_return).cumprod()
            metrics["benchmark_total_return"] = bench_nav.iloc[-1] - 1 if len(bench_nav) > 0 else 0.0
            metrics["excess_return"] = total_return - metrics["benchmark_total_return"]

        return metrics

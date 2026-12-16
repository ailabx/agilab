"""
事件驱动回测引擎
"""

from typing import Optional

import numpy as np
import pandas as pd

from alphalab.backtest.account import PortfolioAccount
from alphalab.backtest.data_provider import DataProvider, StorageDataProvider
from alphalab.backtest.strategy import StrategyConfig, StrategyAlgo
from alphalab.backtest.utils import BarData, df_to_bars


try:
    from loguru import logger as _logger
except ImportError:
    import logging

    _logger = logging.getLogger(__name__)


class Engine:
    def __init__(self, data_provider: Optional[DataProvider] = None):
        self.data_provider = data_provider or StorageDataProvider()
        self.latest_bars: dict[str, BarData] = {}
        self.history_data: dict[tuple, BarData] = {}
        self.dts: list = []
        self.config: Optional[StrategyConfig] = None
        self.portfolio_account: Optional[PortfolioAccount] = None
        self.strategy: Optional[StrategyAlgo] = None

    def _render_factor_expr(self, expr: str) -> str:
        if not self.config:
            return expr
        for param in getattr(self.config, "optimize_params", []) or []:
            name = param.get("name", "")
            default = param.get("default", "")
            if name and "{" + name + "}" in expr:
                expr = expr.replace("{" + name + "}", str(default))
        return expr

    def _calculate_expression(self, df: pd.DataFrame, expr: str) -> pd.Series:
        """使用 ExpressionEngine 计算表达式"""
        from alphalab.backtest.expression_engine import ExpressionEvaluator

        evaluator = ExpressionEvaluator()
        return evaluator.calculate(df, expr)

    def _init_backtest(self, config: StrategyConfig):
        self.config = config
        self.portfolio_account = PortfolioAccount(
            capital=config.capital, commission=getattr(config, "commission", 0.0001)
        )

        _logger.info(f"加载数据: {len(config.symbols)}只，{config.start_date}至{config.end_date}")

        df = self.data_provider.load_bars(config.symbols, config.start_date, config.end_date)
        if df is None or df.empty:
            raise ValueError("未加载到行情数据")

        # 确保 df 有 symbol, date 列
        df = df.copy()
        df["date"] = df["date"].astype(str)
        df = df.set_index(["symbol", "date"])

        # 计算因子
        if self.config.factors:
            for factor_name, factor_expr in self.config.factors:
                if "{" in str(factor_expr):
                    factor_expr = self._render_factor_expr(factor_expr)
                if factor_name not in df.columns:
                    df[factor_name] = self._calculate_expression(df.reset_index(), factor_expr)

        # order_by
        if self.config.order_by:
            if self.config.order_by not in df.columns:
                if "{" in self.config.order_by:
                    expr = self._render_factor_expr(self.config.order_by)
                else:
                    expr = self.config.order_by
                df[self.config.order_by] = self._calculate_expression(df.reset_index(), expr)
            self.config.order_by_signal = df.reset_index()[["symbol", "date", self.config.order_by]]

        # filters
        if self.config.filters:
            filter_cols = [f for f in self.config.filters if f in df.columns]
            if filter_cols:
                where_series_list = []
                for sym, group in df.groupby(level="symbol", sort=False):
                    buy = group[filter_cols].all(axis=1)
                    signal = np.where(buy, 1.0, 0.0)
                    signal = pd.Series(signal, index=group.index)
                    signal = signal.ffill().fillna(0)
                    where_series_list.append(signal)
                where_result = pd.concat(where_series_list)
                where_result = where_result.reindex(df.index)
                df["where"] = where_result
                self.config.filter_signal = df.reset_index()[["where", "symbol", "date"]]

        # buy/sell rules
        buy_rules = self.config.buy_rules or []
        sell_rules = self.config.sell_rules or []
        if buy_rules or sell_rules:
            buy_at_least = self.config.buy_at_least_count
            sell_at_least = self.config.sell_at_least_count

            buy_signals = []
            for rule in buy_rules:
                name = f"__buy_{len(buy_signals)}"
                df[name] = self._calculate_expression(df.reset_index(), rule)
                buy_signals.append(name)

            sell_signals = []
            for rule in sell_rules:
                name = f"__sell_{len(sell_signals)}"
                df[name] = self._calculate_expression(df.reset_index(), rule)
                sell_signals.append(name)

            where_series_list = []
            for sym, group in df.groupby(level="symbol", sort=False):
                buy = group[buy_signals].sum(axis=1) >= buy_at_least if buy_signals else pd.Series(True, index=group.index)
                sell = group[sell_signals].sum(axis=1) >= sell_at_least if sell_signals else pd.Series(False, index=group.index)

                signal = np.where(buy, 1.0, np.nan)
                signal = np.where(sell, 0.0, signal)
                signal = pd.Series(signal, index=group.index)
                signal = signal.ffill().fillna(0)
                where_series_list.append(signal)

            where_result = pd.concat(where_series_list)
            where_result = where_result.reindex(df.index)
            df["where"] = where_result

            for col in buy_signals + sell_signals:
                df = df.drop(columns=[col])

            self.config.filter_signal = df.reset_index()[["where", "symbol", "date"]]

        df = df.reset_index()
        self.history_data = df_to_bars(df)
        self.dts = sorted(set(date for (date, symbol) in self.history_data.keys()))
        _logger.info(f"加载数据: {len(self.dts)}天")

    def _fix_missing_bar(self, current_date: str, bars: dict[str, BarData]):
        if len(bars.keys()) != len(self.config.symbols):
            missing_in_bars = list(set(self.config.symbols) - set(bars.keys()))
            for symbol_missing in missing_in_bars:
                if symbol_missing in self.latest_bars:
                    bars[symbol_missing] = self.latest_bars[symbol_missing]
                    bars[symbol_missing].is_missing = True

    def run(self, config: StrategyConfig):
        self._init_backtest(config)
        self.strategy = StrategyAlgo(config, self)

        for dt in self.dts:
            bars = {symbol: bar for (date, symbol), bar in self.history_data.items() if date == dt}
            self._fix_missing_bar(dt, bars)
            self.portfolio_account.update_market_value(dt, bars)
            self.strategy.on_bar(dt, bars)
            self.latest_bars = bars

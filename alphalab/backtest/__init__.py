"""
backtest 包 —— 事件驱动回测引擎（ETF / A 股适用）

数据层通过 :class:`DataProvider` 注入，默认实现为 :class:`StorageDataProvider`，
也可替换为任意符合接口的实现，避免与 alphalab/data 强耦合。
"""

from alphalab.backtest.strategy import StrategyConfig
from alphalab.backtest.engine import Engine
from alphalab.backtest.performance import PerformanceOne, Performance
from alphalab.backtest.data_provider import DataProvider, StorageDataProvider
from alphalab.backtest.backtest import backtest


__all__ = [
    "StrategyConfig",
    "Engine",
    "PerformanceOne",
    "Performance",
    "DataProvider",
    "StorageDataProvider",
    "backtest",
]

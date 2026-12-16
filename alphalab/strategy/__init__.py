"""策略工坊：因子驱动型策略回测框架"""

from .config import StrategyConfig, load_strategy_config
from .signal import SignalGenerator, SignalType
from .portfolio import PortfolioBuilder, WeightMethod
from .backtest import BacktestEngine, BacktestResult

__all__ = [
    "StrategyConfig",
    "load_strategy_config",
    "SignalGenerator",
    "SignalType",
    "PortfolioBuilder",
    "WeightMethod",
    "BacktestEngine",
    "BacktestResult",
]

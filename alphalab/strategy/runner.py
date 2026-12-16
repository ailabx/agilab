"""策略运行入口"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from .backtest import BacktestEngine, BacktestResult
from .config import StrategyConfig, load_strategy_config


class StrategyRunner:
    """策略运行器"""

    def __init__(self):
        pass

    def run_file(self, path: str | Path, years: Optional[List[int]] = None) -> BacktestResult:
        """从 TOML 文件运行回测"""
        config = load_strategy_config(path)
        return self.run_config(config, years)

    def run_config(self, config: StrategyConfig, years: Optional[List[int]] = None) -> BacktestResult:
        """从配置对象运行回测"""
        engine = BacktestEngine(config)
        return engine.run(years)


def run_backtest(path: str) -> BacktestResult:
    """便捷函数：从 TOML 文件运行回测"""
    runner = StrategyRunner()
    return runner.run_file(path)


if __name__ == "__main__":
    import sys

    config_path = sys.argv[1] if len(sys.argv) > 1 else "examples/ma_momentum.toml"
    result = run_backtest(config_path)
    print(result.metrics)

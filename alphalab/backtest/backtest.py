"""
backtest 入口函数
"""

from datetime import datetime

import pandas as pd

from alphalab.backtest.engine import Engine
from alphalab.backtest.performance import PerformanceOne
from alphalab.backtest.strategy import StrategyConfig


def backtest(config_dict: dict) -> dict:
    """
    从配置字典运行回测。

    Args:
        config_dict: 配置字典，字段与 StrategyConfig 对应

    Returns:
        {
            "df_equity": pd.DataFrame,
            "stats": dict,
            "weights": dict,
            "history_weights": dict,
            "equity_dict": dict,
            "benchmark_dict": dict,
            "drawdown_dict": dict,
        }
    """
    config = StrategyConfig()
    for k, v in config_dict.items():
        if k == "end_date" and not v:
            v = datetime.now().strftime("%Y%m%d")
        setattr(config, k, v)

    if config.start_date and config.start_date < "20200101":
        config.start_date = "20200101"

    engine = Engine()
    engine.run(config)

    perf = PerformanceOne(engine)
    metrics, equity_dict, benchmark_dict, drawdown_dict = perf.calculate_statistics()

    df_equity = pd.DataFrame({
        "策略": pd.Series(equity_dict, dtype=float),
        "基准": pd.Series(benchmark_dict, dtype=float),
    })
    df_equity.index.name = "date"
    df_equity.index = pd.to_datetime(df_equity.index, format="%Y%m%d")

    start_date = metrics.get("start_date", "")
    end_date = metrics.get("end_date", "")
    if hasattr(start_date, "strftime"):
        start_date = start_date.strftime("%Y%m%d")
    if hasattr(end_date, "strftime"):
        end_date = end_date.strftime("%Y%m%d")

    eq_items = sorted(equity_dict.items())
    yearly_return = 0.0
    if len(eq_items) >= 2:
        recent = eq_items[-252:] if len(eq_items) >= 252 else eq_items
        start_val = recent[0][1]
        end_val = recent[-1][1]
        if start_val and start_val != 0:
            yearly_return = round(end_val / start_val - 1, 4)

    stats_strategy = {
        "name": "策略",
        "annual_return": metrics.get("annual_return", 0),
        "cumulative_return": metrics.get("total_return", 0),
        "annual_volatility": metrics.get("return_std", 0),
        "sharpe_ratio": metrics.get("sharpe_ratio", 0),
        "max_drawdown": metrics.get("mdd", 0),
        "win_rate": 0,
        "profit_days": metrics.get("profit_days", 0),
        "loss_days": metrics.get("loss_days", 0),
        "mdd_start": str(metrics.get("mdd_start", "")),
        "mdd_end": str(metrics.get("mdd_end", "")),
        "yearly_return": yearly_return,
        "backtest_period": {"start_date": start_date, "end_date": end_date},
    }

    stats_benchmark = {
        "name": "基准",
        "annual_return": metrics.get("annual_return_benchmark", 0),
        "backtest_period": {"start_date": start_date, "end_date": end_date},
    }

    stats = {"策略": stats_strategy, "基准": stats_benchmark}

    weights = {}
    positions = perf.show_positions()
    for pos in positions:
        weights[pos["symbol"]] = round(pos["pos"] / 100 if pos["pos"] > 1 else pos["pos"], 4)

    history_weights = {}
    trades = perf.show_trades(max_rows=9999)
    for trade in trades:
        date_str = str(trade.get("date", ""))
        if date_str not in history_weights:
            history_weights[date_str] = []
        history_weights[date_str].append({
            "symbol": trade.get("symbol", ""),
            "desc": trade.get("desc", ""),
            "pos_from": round(trade.get("percent_from", 0), 4),
            "pos_to": round(trade.get("percent_to", 0), 4),
            "commission": trade.get("commission", 0),
        })

    return {
        "df_equity": df_equity,
        "stats": stats,
        "weights": weights,
        "history_weights": history_weights,
        "equity_dict": equity_dict,
        "benchmark_dict": benchmark_dict,
        "drawdown_dict": drawdown_dict,
    }

"""
回测绩效计算
"""

from dataclasses import asdict
from typing import List, Optional

import numpy as np
import pandas as pd

from alphalab.backtest.engine import Engine


def _annual_return(returns: pd.Series) -> float:
    r = returns.dropna()
    if len(r) == 0:
        return 0.0
    cum = (1 + r).prod()
    years = len(r) / 252
    return float(cum ** (1 / years) - 1) if years > 0 else 0.0


def _annual_volatility(returns: pd.Series) -> float:
    r = returns.dropna()
    if len(r) == 0:
        return 0.0
    return float(r.std() * (252 ** 0.5))


def _max_drawdown(returns: pd.Series) -> float:
    r = returns.dropna()
    if len(r) == 0:
        return 0.0
    cum = (1 + r).cumprod()
    return float((cum / cum.cummax() - 1).min())


def _sharpe_ratio(returns: pd.Series, risk_free: float = 0.0) -> float:
    r = returns.dropna()
    if len(r) == 0 or r.std() == 0:
        return 0.0
    excess = r - risk_free / 252
    return float(excess.mean() / r.std() * (252 ** 0.5))


def _find_mdd_period(returns: pd.Series):
    cum = (1 + returns).cumprod()
    peak = cum.cummax()
    dd = (cum - peak) / peak
    mdd_end = dd.idxmin()
    mdd_start = cum.loc[:mdd_end].idxmax()
    return (
        str(mdd_start.date()) if hasattr(mdd_start, "date") else str(mdd_start),
        str(mdd_end.date()) if hasattr(mdd_end, "date") else str(mdd_end),
    )


class PerformanceOne:
    def __init__(self, engine: Engine):
        self.engine = engine
        self.df = pd.DataFrame([asdict(item) for item in engine.portfolio_account.daily_results])
        self.df.set_index("date", inplace=True)
        self.df.index = pd.to_datetime(self.df.index)
        self.returns = self.df["total_value"].pct_change().dropna()

        benchmark_returns = engine.data_provider.load_benchmark(
            engine.config.benchmark, engine.config.start_date, engine.config.end_date
        )
        self.returns_benchmark = benchmark_returns

    def show_positions(self):
        holdings = self.engine.portfolio_account.holdings

        # 基金名称查询（DataProvider 提供，查不到时退回 symbol）
        name_map = {}
        try:
            for symbol in holdings:
                name_map[symbol] = self.engine.data_provider.query_symbol_name(symbol)
        except Exception:
            pass

        positions = []
        for symbol, pos in holdings.items():
            position = {
                "symbol": symbol,
                "name": name_map.get(symbol) or symbol,
                "pos": round(
                    self.engine.portfolio_account.get_symbol_holding_value(symbol)
                    / self.engine.portfolio_account.get_portfolio_value(),
                    2,
                ),
            }
            positions.append(position)
        return positions

    def show_trades(self, max_rows: int = 20):
        trades = self.engine.portfolio_account.trades
        if not trades:
            return []
        df = pd.DataFrame([asdict(trade) for trade in trades])
        df["desc"] = [trade.desc for trade in trades]
        df = df.iloc[-max_rows:, :]
        for col in ["percent_from", "percent_to", "commission"]:
            df[col] = df[col].apply(lambda x: round(x, 2))
        trades_dict = df.to_dict(orient="records")
        trades_dict.sort(key=lambda x: x["date"], reverse=True)
        return trades_dict

    def calculate_statistics(self, output: bool = True):
        df = self.df
        returns = self.returns

        end_balance = df["total_value"].iloc[-1]
        total_return = end_balance / self.engine.config.capital - 1
        cagr = _annual_return(returns)
        return_std = _annual_volatility(returns)
        mdd = _max_drawdown(returns)
        profit_days = (returns > 0).sum()
        loss_days = (returns < 0).sum()
        sharpe = _sharpe_ratio(returns, risk_free=0.0)
        mdd_start, mdd_end = _find_mdd_period(returns)

        metrics = {
            "start_date": self.df.index[0],
            "end_date": self.df.index[-1],
            "total_return": float(round(total_return, 2)),
            "annual_return": float(round(cagr, 2)),
            "sharpe_ratio": round(sharpe, 2),
            "return_std": round(return_std, 2),
            "mdd": round(mdd, 2),
            "profit_days": int(profit_days),
            "loss_days": int(loss_days),
            "mdd_start": mdd_start,
            "mdd_end": mdd_end,
            "annual_return_benchmark": 0.0,
        }

        if self.returns_benchmark is not None and not self.returns_benchmark.empty:
            metrics["annual_return_benchmark"] = float(round(_annual_return(self.returns_benchmark), 2))

        equity = (returns + 1).cumprod()
        equity.index = equity.index.strftime("%Y%m%d")
        equity_dict = equity.fillna(0).round(3).to_dict()

        if self.returns_benchmark is not None and not self.returns_benchmark.empty:
            equity_benchmark = (self.returns_benchmark + 1).cumprod()
            equity_benchmark.index = equity_benchmark.index.strftime("%Y%m%d")
            benchmark_dict = equity_benchmark.fillna(0).round(3).to_dict()
        else:
            benchmark_dict = {}

        drawdown_series = _to_drawdown_series(returns)
        drawdown_series.index = drawdown_series.index.strftime("%Y%m%d")
        drawdown_dict = drawdown_series.fillna(0).round(3).to_dict()

        return metrics, equity_dict, benchmark_dict, drawdown_dict


class Performance:
    """多策略复合绩效"""

    def __init__(self, engines: List[Engine], weights: Optional[List[float]] = None):
        self.engines = engines
        self.weights = weights or [1.0 / len(engines)] * len(engines)
        dfs = []
        for e in self.engines:
            df = pd.DataFrame([asdict(item) for item in e.portfolio_account.daily_results])
            df.set_index("date", inplace=True)
            df.index = pd.to_datetime(df.index)
            df = df["total_value"]
            df.name = e.config.name
            dfs.append(df)
        self.df = pd.concat(dfs, axis=1)
        self.combined_equity = self.df.ffill().sum(axis=1)
        self.returns = self.combined_equity.pct_change().dropna()

        e0 = self.engines[0]
        self.returns_benchmark = e0.data_provider.load_benchmark(
            e0.config.benchmark, e0.config.start_date, e0.config.end_date
        )

    def calculate_statistics(self, output: bool = True):
        returns = self.returns
        combined = self.combined_equity

        end_balance = combined.iloc[-1]
        total_capital = sum(e.config.capital for e in self.engines)
        total_return = end_balance / total_capital - 1
        cagr = _annual_return(returns)
        return_std = _annual_volatility(returns)
        mdd = _max_drawdown(returns)
        profit_days = (returns > 0).sum()
        loss_days = (returns < 0).sum()
        sharpe = _sharpe_ratio(returns, risk_free=0.0)
        mdd_start, mdd_end = _find_mdd_period(returns)

        metrics = {
            "start_date": combined.index[0],
            "end_date": combined.index[-1],
            "total_return": float(round(total_return, 2)),
            "annual_return": float(round(cagr, 2)),
            "sharpe_ratio": round(sharpe, 2),
            "return_std": round(return_std, 2),
            "mdd": round(mdd, 2),
            "profit_days": int(profit_days),
            "loss_days": int(loss_days),
            "mdd_start": mdd_start,
            "mdd_end": mdd_end,
            "annual_return_benchmark": 0.0,
        }

        if self.returns_benchmark is not None and not self.returns_benchmark.empty:
            metrics["annual_return_benchmark"] = float(round(_annual_return(self.returns_benchmark), 2))

        equity = (returns + 1).cumprod()
        equity.index = equity.index.strftime("%Y%m%d")
        equity_benchmark = None
        if self.returns_benchmark is not None and not self.returns_benchmark.empty:
            equity_benchmark = (self.returns_benchmark + 1).cumprod()
            equity_benchmark.index = equity_benchmark.index.strftime("%Y%m%d")
            benchmark_dict = equity_benchmark.fillna(0).round(3).to_dict()
        else:
            benchmark_dict = {}

        drawdown_series = _to_drawdown_series(returns)
        drawdown_series.index = drawdown_series.index.strftime("%Y%m%d")
        drawdown_dict = drawdown_series.fillna(0).round(3).to_dict()

        return metrics, equity.to_dict(), benchmark_dict, drawdown_dict


def _to_drawdown_series(returns: pd.Series) -> pd.Series:
    cum = (1 + returns).cumprod()
    peak = cum.cummax()
    return (cum - peak) / peak

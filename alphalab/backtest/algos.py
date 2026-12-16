"""
回测算法组件：调仓周期、选股、权重、再平衡
"""

from datetime import datetime

import numpy as np
import pandas as pd

from alphalab.backtest.strategy import StrategyBase
from alphalab.backtest.utils import BarData


try:
    from loguru import logger as _logger
except ImportError:
    import logging

    _logger = logging.getLogger(__name__)


class RunWeekly:
    def __init__(self):
        self.last_week = None

    def __call__(self, strategy: StrategyBase, bars: dict[str, BarData]) -> bool:
        current_date = datetime.strptime(strategy.current_dt, "%Y%m%d")
        current_year, current_week, _ = current_date.isocalendar()
        current_identifier = (current_year, current_week)
        if current_identifier != self.last_week:
            self.last_week = current_identifier
            return True
        return False


class RunMonthly:
    def __init__(self):
        self.last_month = None

    def __call__(self, strategy: StrategyBase, bars: dict[str, BarData]) -> bool:
        current_date = datetime.strptime(strategy.current_dt, "%Y%m%d")
        current_year = current_date.year
        current_month = current_date.month
        current_identifier = (current_year, current_month)
        if current_identifier != self.last_month:
            self.last_month = current_identifier
            return True
        return False


class RunQuarterly:
    def __init__(self):
        self.last_quarter = None

    def __call__(self, strategy: StrategyBase, bars: dict[str, BarData]) -> bool:
        current_date = datetime.strptime(strategy.current_dt, "%Y%m%d")
        current_year = current_date.year
        current_month = current_date.month
        current_quarter = (current_month - 1) // 3 + 1
        current_identifier = (current_year, current_quarter)
        if current_identifier != self.last_quarter:
            self.last_quarter = current_identifier
            return True
        return False


class RunYearly:
    def __init__(self):
        self.last_year = None

    def __call__(self, strategy: StrategyBase, bars: dict[str, BarData]) -> bool:
        current_date = datetime.strptime(strategy.current_dt, "%Y%m%d")
        current_year = current_date.year
        if current_year != self.last_year:
            self.last_year = current_year
            return True
        return False


class RunDaily:
    def __call__(self, strategy: StrategyBase, bars: dict[str, BarData]) -> bool:
        return True


class RunEveryNdays:
    """每 N 个交易日调仓（对齐信号半衰期，如短动量 5 日换仓）"""

    def __init__(self, n: int = 5):
        self.n = max(1, int(n))
        self._count = -1

    def __call__(self, strategy: StrategyBase, bars: dict[str, BarData]) -> bool:
        self._count += 1
        return self._count % self.n == 0


class RunOnce:
    def __init__(self):
        self.has_run = False

    def __call__(self, strategy: StrategyBase, bars: dict[str, BarData]) -> bool:
        if not self.has_run:
            self.has_run = True
            return True
        return False


class SelectAll:
    def __call__(self, strategy: StrategyBase, bars: dict[str, BarData]) -> bool:
        selected = strategy.temp.get("selected", list(bars.keys()))
        strategy.temp["selected"] = selected
        return True


class SelectWhere:
    def __init__(self, signal: pd.DataFrame):
        self.signal = signal

    def __call__(self, strategy: StrategyBase, bars: dict[str, BarData]) -> bool:
        selected_symbols = strategy.temp.get("selected", list(bars.keys()))
        df_filter = self.signal[self.signal["date"] == strategy.current_dt]
        df_filter = df_filter[df_filter["symbol"].isin(selected_symbols)]
        selected = df_filter[df_filter["where"] == True]["symbol"].tolist()
        strategy.temp["selected"] = selected
        return True


class SelectTopK:
    def __init__(self, signal, K: int = 1, X: int = 1, strict: bool = True):
        self.K = K
        self.X = X
        self.strict = strict
        self.signal = signal

    def __call__(self, strategy: StrategyBase, bars: dict[str, BarData]) -> bool:
        selected_symbols = strategy.temp.get("selected", list(bars.keys()))
        if len(selected_symbols) == 0:
            strategy.temp["selected"] = []
            return True

        df_filter = self.signal[self.signal["date"] == strategy.current_dt]
        df_filter = df_filter[df_filter["symbol"].isin(selected_symbols)]
        if df_filter.empty:
            strategy.temp["selected"] = []
            return True

        order_by = strategy.config.order_by
        df_filter = df_filter.sort_values(by=order_by, ascending=False)
        ranked = df_filter["symbol"].tolist()

        top = ranked[: self.K]
        buffer = ranked[self.K : self.K + self.X] if self.X > 0 else []

        if not buffer:
            strategy.temp["selected"] = top
            return True

        holding = set()
        account = getattr(strategy, "engine", None)
        if account is not None and hasattr(account, "portfolio_account"):
            holding = set(account.portfolio_account.get_holding_symbols())

        keep = [s for s in buffer if s in holding]
        if not keep:
            strategy.temp["selected"] = top
            return True

        if self.strict:
            to_drop = set()
            for s in reversed(top):
                if len(to_drop) >= len(keep):
                    break
                if s not in holding:
                    to_drop.add(s)
            top = [s for s in top if s not in to_drop]

        strategy.temp["selected"] = top + keep
        return True


class WeightEqually:
    def __init__(self, max_weight: float = 1.0):
        self.max_weight = max_weight

    def __call__(self, strategy: StrategyBase, bars: dict[str, BarData]) -> bool:
        selected = strategy.temp.get("selected", [])

        for symbol, bar in bars.items():
            if bar.is_missing and symbol in selected:
                _logger.info(f"{strategy.current_dt}-{symbol} 停牌，不参与调仓")
                selected.remove(symbol)

        n = len(selected)
        if n == 0:
            strategy.temp["weights"] = {}
        else:
            w = round(0.98 / n, 3)
            weights = {x: w for x in selected}
            if self.max_weight and self.max_weight < 1.0 / n:
                weights = {x: round(self.max_weight, 3) for x in selected}
            strategy.temp["weights"] = weights
        return True


class WeightEquallyVolTarget:
    """等权 + 组合级波动率目标仓位。

    组合近 lookback 日已实现年化波动 > target 时按 target/realized 比例
    缩减总仓位（下限 min_scale），低波动满仓（不加杠杆）。
    已实现波动用组合日收益序列（账户净值变动）计算——引擎运行时逐日可得。
    """

    def __init__(self, target: float = 0.15, min_scale: float = 0.3,
                 lookback: int = 20, max_weight: float = 1.0):
        self.target = target
        self.min_scale = min_scale
        self.lookback = lookback
        self.max_weight = max_weight
        self._prev_nav: list = []
        self._prev_scale = 1.0

    def __call__(self, strategy: StrategyBase, bars: dict[str, BarData]) -> bool:
        selected = strategy.temp.get("selected", [])

        for symbol, bar in bars.items():
            if bar.is_missing and symbol in selected:
                selected.remove(symbol)

        n = len(selected)
        if n == 0:
            strategy.temp["weights"] = {}
            return True

        # 组合已实现波动（账户净值序列）
        account = getattr(strategy, "engine", None)
        scale = 1.0
        if account is not None and hasattr(account, "portfolio_account"):
            pa = account.portfolio_account
            navs = [r.total_value for r in pa.daily_results]
            if len(navs) > self.lookback + 1 and navs[-1]:
                recent = pd.Series(navs[-(self.lookback + 1):])
                rets = recent.pct_change().dropna()
                realized = rets.std() * np.sqrt(252) if len(rets) > 10 else 0.0
                if pd.notna(realized) and realized > self.target:
                    scale = max(self.min_scale, self.target / realized)
        self._prev_scale = scale

        w = round(0.98 * scale / n, 3)
        weights = {x: w for x in selected}
        if self.max_weight and self.max_weight < w:
            weights = {x: round(self.max_weight, 3) for x in selected}
        strategy.temp["weights"] = weights
        return True


class WeightInvVol:
    def __init__(self, lookback: int = 63, lag: int = 0, annualization_factor: int = 252):
        self.lookback = lookback
        self.lag = lag
        self.annualization_factor = annualization_factor

    def __call__(self, strategy: StrategyBase, bars: dict[str, BarData]) -> bool:
        selected = strategy.temp.get("selected", [])
        if len(selected) == 0:
            strategy.temp["weights"] = {}
            return True
        if len(selected) == 1:
            strategy.temp["weights"] = {selected[0]: 1.0}
            return True

        closes = self._get_close_prices(strategy, selected)
        if closes.shape[0] < self.lookback + self.lag + 1:
            _logger.warning("WeightInvVol: 历史数据不足，退化为等权")
            w = round(0.98 / len(selected), 3)
            strategy.temp["weights"] = {x: w for x in selected}
            return True

        if self.lag > 0:
            prc_window = closes.iloc[-(self.lookback + self.lag) : -self.lag]
        else:
            prc_window = closes.iloc[-self.lookback :]
        returns = prc_window.pct_change(fill_method=None).dropna()
        vol = 1.0 / returns.std(axis=0, ddof=1)
        vol = vol.replace([np.inf, -np.inf], np.nan).dropna()

        if len(vol) == 0:
            w = round(0.98 / len(selected), 3)
            strategy.temp["weights"] = {x: w for x in selected}
            return True

        tw = (vol / vol.sum()).round(3)
        strategy.temp["weights"] = {k: v for k, v in tw.items() if v > 0}
        return True

    def _get_close_prices(self, strategy, selected):
        history_data = strategy.engine.history_data
        records = []
        for (dt, sym), bar in history_data.items():
            if sym in selected:
                records.append({"date": dt, "symbol": sym, "close": bar.close})
        df = pd.DataFrame(records)
        if df.empty:
            return pd.DataFrame()
        df = df.sort_values("date")
        pivot = df.pivot(index="date", columns="symbol", values="close")
        return pivot.reindex(columns=selected)


class Rebalance:
    def __call__(self, strategy: StrategyBase, bars: dict[str, BarData]) -> bool:
        weights = strategy.temp.get("weights", {})
        holding_symbols = strategy.engine.portfolio_account.get_holding_symbols()

        selected = list(weights.keys())
        threshold = getattr(strategy.config, "rebalance_threshold", 0.0005)

        if set(holding_symbols) == set(weights.keys()):
            need_rebalance = False
            for s in selected:
                current_pct = strategy.engine.portfolio_account.get_symbol_holding_percent(s)
                if abs(current_pct - weights[s]) > threshold:
                    need_rebalance = True
                    break
            if not need_rebalance:
                return False

        # 1) 平掉不在目标组合中的持仓
        for s in holding_symbols:
            if s not in weights or weights.get(s, 0) == 0:
                strategy.order_target_percent(s, 0, bars[s].close)

        # 2) 减仓超过阈值的持仓
        for s in selected:
            if s in strategy.engine.portfolio_account.get_holding_symbols():
                current_pct = strategy.engine.portfolio_account.get_symbol_holding_percent(s)
                if current_pct > weights[s] and (current_pct - weights[s]) > threshold:
                    strategy.order_target_percent(s, weights[s], bars[s].close)

        # 3) 加仓低于阈值的持仓（包括空仓建仓）
        for s in selected:
            if weights[s] > 0:
                current_pct = strategy.engine.portfolio_account.get_symbol_holding_percent(s)
                diff = weights[s] - current_pct
                if diff > threshold:
                    strategy.order_target_percent(s, weights[s], bars[s].close)

        return True

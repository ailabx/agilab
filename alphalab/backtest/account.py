"""
回测账户模块

提供 PortfolioAccount 记录持仓、现金、交易。
"""

from dataclasses import dataclass, field
from typing import Dict, List

from alphalab.backtest.utils import BarData

try:
    from loguru import logger as _logger
except ImportError:
    import logging

    _logger = logging.getLogger(__name__)


class Direction:
    BUY = "buy"
    SELL = "sell"


@dataclass
class Order:
    symbol: str
    direction: str = Direction.BUY


@dataclass
class Position:
    symbol: str
    volume: float = 0
    close: float = 0


@dataclass
class Trade:
    symbol: str
    date: str
    percent_from: float = 0
    percent_to: float = 0
    commission: float = 0

    @property
    def desc(self) -> str:
        if self.percent_from == 0:
            return "开仓"
        elif self.percent_to == 0:
            return "平仓"
        elif self.percent_to > self.percent_from:
            return "加仓"
        elif self.percent_to < self.percent_from:
            return "减仓"
        else:
            return "持仓不变"


@dataclass
class PortfolioDaily:
    date: str = ""
    cash: float = 0
    holdings_value: float = 0
    total_value: float = 0
    commission: float = 0


class PortfolioAccount:
    def __init__(self, capital: float = 1000000.0, commission: float = 0.0001):
        self.cash: float = capital
        self.commission: float = commission
        self.holdings: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.current_dt: str = ""
        self.daily_results: List[PortfolioDaily] = []

    def update_market_value(self, date: str, bars: Dict[str, BarData]) -> None:
        self.current_dt = date
        for symbol, pos in self.holdings.items():
            if symbol in bars:
                pos.close = bars[symbol].close

        self.daily_results.append(
            PortfolioDaily(
                date=date,
                cash=self.cash,
                holdings_value=self.get_holding_value(),
                total_value=self.get_portfolio_value(),
            )
        )

    def _sell(self, symbol: str, volume: float, price: float = 0.0) -> None:
        if volume <= 0:
            return
        if symbol not in self.holdings:
            _logger.warning(f"未持仓，无需减仓：{symbol}")
            return
        if volume > self.holdings[symbol].volume:
            _logger.warning(f"减仓量大于持仓量，调整为全部平仓：{symbol}")
            volume = self.holdings[symbol].volume

        value = self.holdings[symbol].close * volume
        commission = value * self.commission
        self.cash = self.cash + value - commission

        if volume == self.holdings[symbol].volume:
            self.holdings.pop(symbol)
        else:
            self.holdings[symbol].volume -= volume

    def _buy(self, symbol: str, volume: float, price: float) -> None:
        if volume <= 0:
            return
        value = volume * price
        commission = value * self.commission
        if self.cash < value + commission:
            if self.cash <= 0:
                return
            affordable_value = self.cash / (1 + self.commission)
            volume = int(affordable_value / price)
            if volume <= 0:
                return
            value = volume * price
            commission = value * self.commission

        self.cash = self.cash - value - commission

        if symbol not in self.holdings:
            self.holdings[symbol] = Position(symbol=symbol, volume=volume, close=price)
        else:
            self.holdings[symbol].volume += volume

    def order_target_percent(self, symbol: str, percent: float, price: float) -> None:
        if percent < 0 or percent > 1:
            _logger.error(f"percent 必须在 0 到 1 之间，当前为 {percent}")
            return

        percent_from = self.get_symbol_holding_percent(symbol)
        commission = self.get_portfolio_value() * abs(percent_from - percent) * self.commission
        trade = Trade(symbol=symbol, date=self.current_dt, percent_from=percent_from, percent_to=percent, commission=commission)
        self.trades.append(trade)

        if percent == 0:
            if symbol in self.holdings:
                self._sell(symbol, self.holdings[symbol].volume)
            return

        current_value = self.get_symbol_holding_value(symbol)
        total_value = self.get_portfolio_value()
        current_percent = current_value / total_value
        diff = percent - current_percent
        diff_value = self.get_portfolio_value() * diff
        volume = abs(diff_value // price)

        if diff > 0:
            self._buy(symbol, volume, price)
        else:
            self._sell(symbol, volume, price)

    def get_symbol_holding_percent(self, symbol: str) -> float:
        return self.get_symbol_holding_value(symbol) / self.get_portfolio_value()

    def get_cash(self) -> float:
        return self.cash

    def get_holding_value(self) -> float:
        return sum(pos.volume * pos.close for pos in self.holdings.values())

    def get_symbol_holding_volume(self, symbol: str) -> float:
        if symbol in self.holdings:
            return self.holdings[symbol].volume
        return 0

    def get_symbol_holding_value(self, symbol: str) -> float:
        if symbol in self.holdings:
            return self.holdings[symbol].volume * self.holdings[symbol].close
        return 0

    def get_holding_symbols(self) -> List[str]:
        return list(self.holdings.keys())

    def get_portfolio_value(self) -> float:
        return self.cash + self.get_holding_value()

    def get_total_commission(self) -> float:
        return sum(trade.commission for trade in self.trades)

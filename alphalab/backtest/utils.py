"""
backtest 工具模块

提供 BarData 数据结构和 df_to_bars 转换。
"""

from dataclasses import dataclass
from datetime import date

import pandas as pd


@dataclass
class BarData:
    symbol: str
    date: str
    volume: float = 0
    amount: float = 0
    vwap: float = 0
    open: float = 0
    high: float = 0
    low: float = 0
    close: float = 0
    is_missing: bool = False


def df_to_bars(df: pd.DataFrame) -> dict[tuple, BarData]:
    """把长表转换为 {(date, symbol): BarData} 字典"""
    bars: dict[tuple, BarData] = {}
    for index, row in df.iterrows():
        bar = BarData(
            symbol=row["symbol"],
            date=str(row["date"]),
            open=row["open"],
            high=row["high"],
            low=row["low"],
            close=row["close"],
            volume=row["volume"],
            amount=row.get("amount", 0),
            vwap=row.get("vwap", row.get("close", 0)),
        )
        bars[(bar.date, bar.symbol)] = bar
    return bars

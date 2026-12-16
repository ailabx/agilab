"""
数据提供层抽象与默认实现

核心回测引擎只依赖 :class:`DataProvider` 接口，不直接耦合 alphalab/data 模块。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import List, Optional

import pandas as pd


class DataProvider(ABC):
    """回测数据提供器接口"""

    @abstractmethod
    def load_bars(
        self,
        symbols: List[str],
        start_date: str,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        加载日线行情数据。

        返回长表 DataFrame，必须包含以下列：
        symbol, date, open, high, low, close, volume
        可选列：amount, vwap 等。
        date 列为字符串格式 %Y%m%d。
        """
        ...

    @abstractmethod
    def load_benchmark(
        self,
        benchmark: str,
        start_date: str,
        end_date: Optional[str] = None,
    ) -> pd.Series:
        """
        加载基准的日收益率序列。

        返回 pd.Series，index 为 datetime，values 为日收益率。
        """
        ...

    def query_symbol_name(self, symbol: str) -> str:
        """查询标的名称，默认返回 symbol"""
        return symbol


class StorageDataProvider(DataProvider):
    """
    基于 alphalab.data.Storage 的默认数据提供器。

    数据存放在 ~/.agilab/datalake/parquet/daily_bars/year={yyyy}.parquet。
    价格使用复权因子计算后复权价，适合 ETF 和 A 股 long-only 回测。
    """

    def __init__(self):
        self._storage = None

    @property
    def storage(self):
        if self._storage is None:
            from alphalab.data.storage import Storage

            self._storage = Storage()
        return self._storage

    def load_bars(
        self,
        symbols: List[str],
        start_date: str,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        if end_date is None:
            end_date = datetime.now().strftime("%Y%m%d")

        start_year = int(start_date[:4])
        end_year = int(end_date[:4])

        parts = []
        for year in range(start_year, end_year + 1):
            df = self.storage.load_daily(year)
            if df.empty:
                continue
            parts.append(df)

        if not parts:
            return pd.DataFrame(columns=["symbol", "date", "open", "high", "low", "close", "volume", "amount"])

        df = pd.concat(parts, ignore_index=True)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df.rename(columns={"trade_date": "date"})
        df["date"] = df["date"].dt.strftime("%Y%m%d")

        # 过滤 symbol 和日期
        df = df[df["symbol"].isin(symbols)]
        df = df[(df["date"] >= start_date) & (df["date"] <= end_date)]

        # 后复权
        if "factor" in df.columns:
            for col in ["open", "high", "low", "close", "amount"]:
                if col in df.columns:
                    df[col] = df[col] * df["factor"]

        # 计算 vwap
        if "amount" in df.columns and "volume" in df.columns:
            df["vwap"] = df["amount"] * 10 / df["volume"]
        else:
            df["vwap"] = df["close"]

        df = df.sort_values(["symbol", "date"])
        return df

    def load_benchmark(
        self,
        benchmark: str,
        start_date: str,
        end_date: Optional[str] = None,
    ) -> pd.Series:
        df = self.load_bars([benchmark], start_date, end_date)
        if df.empty:
            return pd.Series(dtype=float)

        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").set_index("date")
        returns = df["close"].pct_change().fillna(0)
        return returns

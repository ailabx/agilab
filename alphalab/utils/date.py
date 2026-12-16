"""
交易日历工具

提供交易日相关的常用工具函数。
"""

from datetime import datetime, timedelta
from typing import List, Optional

import pandas as pd

from alphalab.data.storage import Storage


class TradeDateUtils:
    """交易日历工具类"""

    def __init__(self, storage: Optional[Storage] = None):
        """
        初始化

        Args:
            storage: 存储对象，默认新建
        """
        self.storage = storage or Storage()

    def get_trade_dates(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> List[str]:
        """
        获取指定区间内的所有交易日

        Args:
            start_date: 开始日期，如 20240101
            end_date: 结束日期，如 20241231

        Returns:
            交易日列表
        """
        df = self.storage.read_trade_cal()
        if df.empty:
            return []
        df = df[df["is_open"] == 1].copy()
        if start_date:
            df = df[df["trade_date"] >= start_date]
        if end_date:
            df = df[df["trade_date"] <= end_date]
        # 显式按日期升序，保证构建/更新按时间正序处理
        return sorted(df["trade_date"].tolist())

    def get_latest_trade_date(self, date_str: Optional[str] = None) -> Optional[str]:
        """
        获取指定日期（含）之前的最近一个交易日

        Args:
            date_str: 日期字符串，如 20240101，默认今天

        Returns:
            最近交易日字符串
        """
        if date_str is None:
            date_str = datetime.now().strftime("%Y%m%d")
        df = self.storage.read_trade_cal()
        if df.empty:
            return None
        df = df[df["is_open"] == 1]
        df = df[df["trade_date"] <= date_str]
        if df.empty:
            return None
        return df["trade_date"].max()

    def offset_trade_date(self, date_str: str, n: int) -> Optional[str]:
        """
        获取指定日期偏移 n 个交易日后的日期

        Args:
            date_str: 基准日期，如 20240101
            n: 偏移量，正数向后，负数向前

        Returns:
            偏移后的交易日
        """
        dates = self.get_trade_dates()
        if date_str not in dates:
            return None
        idx = dates.index(date_str)
        target_idx = idx + n
        if target_idx < 0 or target_idx >= len(dates):
            return None
        return dates[target_idx]


if __name__ == "__main__":
    # 独立测试
    utils = TradeDateUtils()
    print("交易日数量:", len(utils.get_trade_dates("20240101", "20240110")))
    print("最近交易日:", utils.get_latest_trade_date("20240110"))
    print("偏移 1 日:", utils.offset_trade_date("20240102", 1))

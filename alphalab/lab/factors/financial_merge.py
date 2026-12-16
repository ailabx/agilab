"""
PIT 财务字段合并模块

在因子计算阶段，将 pit_events 中的财务字段按 (symbol, trade_date)
合并到行情数据中。财务字段本身不需要复权。
"""

from datetime import date, datetime
from typing import Optional

import pandas as pd

from alphalab.data.pit_financials import PITSnapshot


class FinancialMerger:
    """把 PIT 财务字段合并到行情数据"""

    def __init__(self, snapshot: Optional[PITSnapshot] = None):
        self.snapshot = snapshot or PITSnapshot()
        self._cache: dict[str, pd.DataFrame] = {}

    def _cache_key(self, trade_date: date) -> str:
        return trade_date.strftime("%Y%m%d")

    def get_snapshot(self, trade_date: date) -> pd.DataFrame:
        """获取某交易日的 PIT 财务截面，带缓存"""
        key = self._cache_key(trade_date)
        if key not in self._cache:
            self._cache[key] = self.snapshot.at_trade_date(trade_date)
        return self._cache[key]

    def merge(self, df_bars: pd.DataFrame) -> pd.DataFrame:
        """
        将 PIT 财务字段合并到行情长表

        Args:
            df_bars: 行情长表，含 symbol, trade_date

        Returns:
            合并后的长表
        """
        if df_bars.empty:
            return df_bars

        # 确保日期格式正确（保持 datetime64[ns]，与 compute_year 一致）
        df_bars = df_bars.copy()
        df_bars["trade_date"] = pd.to_datetime(df_bars["trade_date"])

        # 按交易日合并 PIT 截面
        all_dates = sorted(df_bars["trade_date"].dt.date.unique())
        snapshot_parts = []
        for d in all_dates:
            snap = self.get_snapshot(d)
            if snap.empty:
                continue
            snap = snap.copy()
            snap["trade_date"] = pd.Timestamp(d)
            snapshot_parts.append(snap)

        if not snapshot_parts:
            return df_bars

        df_fin = pd.concat(snapshot_parts, ignore_index=True)

        # 只保留财务字段
        fin_cols = [c for c in df_fin.columns if c not in ["symbol", "trade_date", "ann_date", "report_period", "available_at"]]
        merge_cols = ["symbol", "trade_date"] + fin_cols
        df_fin = df_fin[merge_cols]

        # 合并
        df_bars = df_bars.merge(df_fin, on=["symbol", "trade_date"], how="left")
        return df_bars

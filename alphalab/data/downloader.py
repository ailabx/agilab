"""
数据下载器

封装从 Tushare 下载 A 股基础数据、日线数据的流程。
按日下载全市场数据，按年合并为 Parquet。

ETF 数据链路见 etf_downloader.py，两者共用 BaseDownloader 骨架。
"""

import os
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from alphalab.config import DATALAKE_DIR
from alphalab.data.schema import DAILY_COLUMNS
from alphalab.data.storage import Storage
from alphalab.data.tushare_client import TushareClient
from alphalab.utils.date import TradeDateUtils

# 日志回调类型：接收单条消息字符串
LogFunc = Callable[[str], None]


class BaseDownloader:
    """下载主循环骨架

    子类需声明:
        - category: Parquet 存储分区名
    子类需实现:
        - _refresh_basic(): 刷新基础信息表
        - _download_one_day(trade_date): 下载单日数据并写入
    """

    category: str = "daily_bars"

    def __init__(
        self,
        client: Optional[TushareClient] = None,
        storage: Optional[Storage] = None,
        log: Optional[LogFunc] = None,
    ):
        """
        初始化下载器

        Args:
            client: Tushare 客户端
            storage: 本地存储对象
            log: 日志回调（默认 print，GUI 可注入界面日志函数）
        """
        self.client = client or TushareClient()
        self.storage = storage or Storage()
        self.utils = TradeDateUtils(self.storage)
        self._log_func = log or print

    def _log(self, message: str) -> None:
        """输出日志（子类统一经此方法打日志）"""
        self._log_func(message)

    def build(self, start_date: str, end_date: Optional[str] = None):
        """
        构建历史行情数据

        Args:
            start_date: 开始日期，如 20100101
            end_date: 结束日期，默认今天
        """
        if end_date is None:
            end_date = datetime.now().strftime("%Y%m%d")

        # 更新元数据（交易日历共用，基础信息表由子类实现）
        self._refresh_trade_cal(start_date, end_date)
        self._refresh_basic()

        # 获取交易日列表
        trade_dates = self.utils.get_trade_dates(start_date, end_date)
        if not trade_dates:
            self._log(f"指定区间 {start_date} ~ {end_date} 无交易日")
            return

        self._log(f"共 {len(trade_dates)} 个交易日需要下载")

        for trade_date in trade_dates:
            self._download_one_day(trade_date)

        self._log(f"[{self.category}] 历史数据构建完成")

    def update(self):
        """增量更新行情数据到今天；本地无历史数据时自动全量构建"""
        today = datetime.now().strftime("%Y%m%d")

        # 更新元数据
        self._refresh_trade_cal("20100101", today)
        self._refresh_basic()

        # 找到已下载的最新日期，无历史则自动全量构建
        latest = self._latest_downloaded_date()
        if latest is None:
            self._log(f"未找到 [{self.category}] 历史数据，自动从 20100101 开始全量构建...")
            self.build("20100101", today)
            return

        self._log(f"从 {latest} 开始增量更新到 {today}")
        self.build(latest, today)

    def _refresh_trade_cal(self, start_date: str, end_date: str):
        """下载或更新交易日历（个股/ETF 共用一张表）"""
        self._log(f"更新交易日历: {start_date} ~ {end_date}")
        df = self.client.query("trade_cal", start_date=start_date, end_date=end_date)
        if df.empty:
            raise RuntimeError("无法获取交易日历")
        self.storage.insert_trade_cal(df)
        self.storage.log_download("trade_cal", f"{start_date}-{end_date}", len(df))
        self._log(f"交易日历更新完成，共 {len(df)} 条")

    def _latest_downloaded_date(self) -> Optional[str]:
        """获取已下载的最新交易日期（按 category 分区查找）"""
        latest = None
        for path in (DATALAKE_DIR / "parquet" / self.category).glob("year=*.parquet"):
            df = pd.read_parquet(path)
            if not df.empty:
                date = df["trade_date"].max()
                if latest is None or date > latest:
                    latest = date
        return latest

    def _validate_bars(self, df: pd.DataFrame) -> bool:
        """通用行情校验：主键唯一、OHLC 包含性、非负、复权因子正值"""
        if df.empty:
            return False

        # 主键唯一
        if df.duplicated(["symbol", "trade_date"]).any():
            self._log("主键 (symbol, trade_date) 不唯一")
            return False

        # OHLC 包含性
        if not (df["high"] >= df[["open", "close"]].max(axis=1)).all():
            self._log("high 小于 open 或 close")
            return False
        if not (df["low"] <= df[["open", "close"]].min(axis=1)).all():
            self._log("low 大于 open 或 close")
            return False

        # 非负
        for col in ["open", "high", "low", "close", "volume", "amount"]:
            if (df[col] < 0).any():
                self._log(f"{col} 存在负值")
                return False

        # 复权因子
        if (df["factor"] <= 0).any():
            self._log("factor 存在非正值")
            return False

        return True


class Downloader(BaseDownloader):
    """A 股个股数据下载器"""

    category = "daily_bars"

    def _refresh_basic(self):
        """下载或更新股票基础信息"""
        self._log("更新 A 股基础信息...")
        df = self.client.query("stock_basic", exchange="", list_status="L", fields="ts_code,name,list_date,delist_date,industry,exchange")
        if df.empty:
            raise RuntimeError("无法获取股票基础信息")
        df = df.rename(columns={"ts_code": "symbol"})
        self.storage.insert_stock_basic(df)
        self.storage.log_download("stock_basic", "list_status=L", len(df))
        self._log(f"股票基础信息更新完成，共 {len(df)} 条")

    def _download_one_day(self, trade_date: str):
        """下载单日的日线数据、复权因子和估值指标，合并后写入"""
        year = int(trade_date[:4])

        # 检查是否已存在
        existing = self.storage.load_daily(year)
        if not existing.empty and trade_date in existing["trade_date"].values:
            self._log(f"{trade_date} 已存在，跳过")
            return

        self._log(f"下载 {trade_date} 数据...")

        # 下载日线
        df_daily = self.client.query("daily", trade_date=trade_date)
        if df_daily.empty:
            self._log(f"{trade_date} 无日线数据")
            self.storage.log_download("daily", f"trade_date={trade_date}", 0, status="empty")
            return

        # 下载复权因子
        df_adj = self.client.query("adj_factor", trade_date=trade_date)
        if df_adj.empty:
            self._log(f"{trade_date} 无复权因子数据")
            self.storage.log_download("adj_factor", f"trade_date={trade_date}", 0, status="empty")
            return

        # 下载每日指标
        df_basic = self.client.query("daily_basic", trade_date=trade_date)
        if df_basic.empty:
            self._log(f"{trade_date} 无估值指标数据，继续")
            df_basic = pd.DataFrame()

        # 合并
        df = self._merge_daily_adj_basic(df_daily, df_adj, df_basic)

        # 校验
        if not self._validate_bars(df) or not self._validate(df):
            raise RuntimeError(f"{trade_date} 数据校验失败")

        # 保存
        self.storage.save_daily(df, year)
        self.storage.log_download("daily", f"trade_date={trade_date}", len(df))
        self._log(f"{trade_date} 写入完成，共 {len(df)} 条")

        # 限速
        time.sleep(0.2)

    @staticmethod
    def _merge_daily_adj_basic(df_daily: pd.DataFrame, df_adj: pd.DataFrame, df_basic: pd.DataFrame) -> pd.DataFrame:
        """合并日线、复权因子和估值指标"""
        df_daily = df_daily.rename(columns={
            "ts_code": "symbol",
            "vol": "volume",
        })
        df_adj = df_adj.rename(columns={
            "ts_code": "symbol",
            "adj_factor": "factor",
        })

        # 日线 + 复权因子
        df = df_daily.merge(df_adj[["symbol", "trade_date", "factor"]], on=["symbol", "trade_date"], how="left")

        # 合并估值指标
        if not df_basic.empty:
            df_basic = df_basic.rename(columns={
                "ts_code": "symbol",
                "turnover_rate": "turnover_rate",
                "turnover_rate_f": "turnover_rate_f",
                "volume_ratio": "volume_ratio",
                "pe": "pe",
                "pe_ttm": "pe_ttm",
                "pb": "pb",
                "ps": "ps",
                "ps_ttm": "ps_ttm",
                "dv_ratio": "dv_ratio",
                "dv_ttm": "dv_ttm",
                "total_share": "total_share",
                "float_share": "float_share",
                "free_share": "free_share",
                "total_mv": "total_mv",
                "circ_mv": "circ_mv",
            })
            basic_cols = [
                "symbol", "trade_date", "turnover_rate", "turnover_rate_f", "volume_ratio",
                "pe", "pe_ttm", "pb", "ps", "ps_ttm", "dv_ratio", "dv_ttm",
                "total_share", "float_share", "free_share", "total_mv", "circ_mv"
            ]
            df = df.merge(df_basic[[c for c in basic_cols if c in df_basic.columns]], on=["symbol", "trade_date"], how="left")

        # 选择字段
        indicator_cols = [
            "turnover_rate", "turnover_rate_f", "volume_ratio",
            "pe", "pe_ttm", "pb", "ps", "ps_ttm", "dv_ratio", "dv_ttm",
            "total_share", "float_share", "free_share", "total_mv", "circ_mv", "limit_status"
        ]
        cols = ["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount", "factor"]
        for col in indicator_cols:
            if col not in df.columns:
                df[col] = None
        df = df[cols + indicator_cols]

        # 类型转换
        numeric_cols = ["open", "high", "low", "close", "volume", "amount", "factor"] + indicator_cols
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    def _validate(self, df: pd.DataFrame) -> bool:
        """校验个股数据列完整性（通用行情规则见 BaseDownloader._validate_bars）"""
        if df.empty:
            return False

        # 字段完整
        if not set(DAILY_COLUMNS).issubset(df.columns):
            self._log(f"字段不完整，缺少: {set(DAILY_COLUMNS) - set(df.columns)}")
            return False

        return True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AlphaLab 数据下载器")
    parser.add_argument("--build", action="store_true", help="构建历史数据")
    parser.add_argument("--update", action="store_true", help="增量更新")
    parser.add_argument("--start", type=str, default="20100101", help="开始日期")
    parser.add_argument("--end", type=str, help="结束日期")
    args = parser.parse_args()

    downloader = Downloader()

    if args.build:
        downloader.build(args.start, args.end)
    elif args.update:
        downloader.update()
    else:
        parser.print_help()

"""
PIT 财务数据模块

提供 Tushare fin_indicator 的下载、标准化存储与 Point-in-Time 截面查询。
数据统一存放在 ~/.agilab/datalake/parquet/pits/。
"""

from __future__ import annotations

import os
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from alphalab.config import DATALAKE_DIR
from alphalab.data.tushare_client import TushareClient


# PIT 数据根目录
PIT_DIR = DATALAKE_DIR / "parquet" / "pits"
RAW_DIR = PIT_DIR / "raw_fin_indicator"
EVENTS_PATH = PIT_DIR / "pit_events.parquet"

PIT_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)


# 第一期保留的核心财务字段
FINANCIAL_FIELDS = {
    # 股票标识与时间
    "ts_code": "symbol",
    "ann_date": "ann_date",
    "end_date": "report_period",
    # 盈利能力
    "roe": "roe",
    "roe_yoy": "roe_yoy",
    "eps": "eps",
    "bps": "bps",
    "netprofit_yoy": "netprofit_yoy",
    "revenue_yoy": "revenue_yoy",
    "profit_dedt_yoy": "profit_dedt_yoy",
    "op_yoy": "op_yoy",
    "grossprofit": "grossprofit",
    "debt_to_assets": "debt_to_assets",
}


class PITDataDownloader:
    """PIT 财务数据下载器"""

    def __init__(self, client: Optional[TushareClient] = None):
        self.client = client or TushareClient()

    def download_year(self, year: int) -> pd.DataFrame:
        """
        下载某一年 fin_indicator 全部数据（含更正版本）。

        Tushare fin_indicator 按报告期 end_date 查询，一次返回一个报告期的全量股票。
        我们对该年内所有报告期分别查询，再合并。
        """
        # A 股固定报告期截止日
        periods = [
            f"{year}0331",
            f"{year}0630",
            f"{year}0930",
            f"{year}1231",
        ]
        parts: list[pd.DataFrame] = []
        for period in periods:
            df = self._fetch_period(period)
            if not df.empty:
                parts.append(df)
            time.sleep(0.2)
        if not parts:
            return pd.DataFrame(columns=list(FINANCIAL_FIELDS.values()))
        return pd.concat(parts, ignore_index=True)

    def _fetch_period(self, period: str) -> pd.DataFrame:
        """下载单个报告期的 fina_indicator_vip 数据，分页获取"""
        print(f"下载 fina_indicator_vip end_date={period}")
        all_rows: list[pd.DataFrame] = []
        offset = 0
        page_size = 100
        while True:
            df = self.client.query(
                "fina_indicator_vip",
                period=period,
                offset=offset,
                limit=page_size,
            )
            if df.empty:
                break
            all_rows.append(df)
            if len(df) < page_size:
                break
            offset += page_size
            time.sleep(0.05)
        if not all_rows:
            print(f"  end_date={period} 无数据")
            return pd.DataFrame(columns=list(FINANCIAL_FIELDS.values()))
        df = pd.concat(all_rows, ignore_index=True)

        # 字段重命名与筛选
        df = df.rename(columns={k: v for k, v in FINANCIAL_FIELDS.items() if k in df.columns})
        keep_cols = [v for v in FINANCIAL_FIELDS.values() if v in df.columns]
        df = df[keep_cols].copy()
        return df


class PITStore:
    """PIT 财务数据本地存储"""

    @staticmethod
    def raw_path(year: int) -> Path:
        return RAW_DIR / f"{year}.parquet"

    def save_raw(self, year: int, df: pd.DataFrame) -> None:
        """保存某年原始数据"""
        path = self.raw_path(year)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        df.to_parquet(tmp_path, index=False)
        pd.read_parquet(tmp_path)  # 校验
        os.replace(tmp_path, path)

    def load_raw(self, year: int) -> pd.DataFrame:
        """读取某年原始数据"""
        path = self.raw_path(year)
        if not path.exists():
            return pd.DataFrame(columns=list(FINANCIAL_FIELDS.values()))
        return pd.read_parquet(path)

    def load_all_raw(self) -> pd.DataFrame:
        """读取所有年份原始数据"""
        paths = sorted(RAW_DIR.glob("*.parquet"))
        if not paths:
            return pd.DataFrame(columns=list(FINANCIAL_FIELDS.values()))
        return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)

    def save_events(self, df: pd.DataFrame) -> None:
        """保存标准化后的 PIT 事件表"""
        path = EVENTS_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        df.to_parquet(tmp_path, index=False)
        pd.read_parquet(tmp_path)
        os.replace(tmp_path, path)

    def load_events(self) -> pd.DataFrame:
        """读取 PIT 事件表"""
        if not EVENTS_PATH.exists():
            return pd.DataFrame(columns=list(FINANCIAL_FIELDS.values()))
        return pd.read_parquet(EVENTS_PATH)


class PITSnapshot:
    """PIT 财务截面查询引擎"""

    def __init__(self, events: Optional[pd.DataFrame] = None):
        self.events = events
        self._lazy_events: Optional[pd.DataFrame] = None

    def _get_events(self) -> pd.DataFrame:
        if self.events is not None:
            return self.events
        if self._lazy_events is None:
            self._lazy_events = PITStore().load_events()
        return self._lazy_events

    def at(self, cutoff: datetime) -> pd.DataFrame:
        """
        返回 cutoff 时刻可见的最新财务截面。

        逻辑：
        1. 过滤 available_at <= cutoff 的事件
        2. 对每 (symbol, report_period) 取最新更正版本
        3. 对每 symbol 取最新 report_period
        """
        events = self._get_events()
        if events.empty:
            return pd.DataFrame(columns=list(FINANCIAL_FIELDS.values()))

        # 1. 时间截断
        df = events[events["available_at"] <= cutoff].copy()
        if df.empty:
            return pd.DataFrame(columns=list(FINANCIAL_FIELDS.values()))

        # 2. 取每个 (symbol, report_period) 的最新更正版本
        df = df.sort_values("available_at")
        df = df.drop_duplicates(subset=["symbol", "report_period"], keep="last")

        # 3. 取每 symbol 最新 report_period
        df = df.sort_values("report_period")
        df = df.drop_duplicates(subset=["symbol"], keep="last")

        return df

    def at_trade_date(self, trade_date: date | str) -> pd.DataFrame:
        """
        给定交易日，返回收盘后可用的财务截面（cutoff 取 15:00:00）。
        """
        if isinstance(trade_date, str):
            trade_date = datetime.strptime(trade_date, "%Y%m%d").date()
        cutoff = datetime.combine(trade_date, datetime.min.time().replace(hour=15))
        return self.at(cutoff)

    def at_trade_dates(self, trade_dates: pd.DatetimeIndex) -> pd.DataFrame:
        """
        批量返回多个交易日的财务截面。
        使用 asof 合并方式，比循环调用 at 快得多。
        """
        events = self._get_events()
        if events.empty:
            return pd.DataFrame(columns=list(FINANCIAL_FIELDS.values()))

        # 构造 (symbol, available_at, 财务字段) 视图
        df = events.copy()
        df = df.sort_values("available_at")
        df = df.drop_duplicates(subset=["symbol", "report_period"], keep="last")

        # 对每个 symbol，找到每个 trade_date 之前最新的 report_period
        # 先把 trade_dates 转成 DataFrame，和 events 做 merge_asof
        financial_cols = [c for c in df.columns if c not in ["symbol", "report_period", "ann_date", "available_at"]]

        results = []
        for symbol, group in df.groupby("symbol"):
            group = group.sort_values("available_at")
            dates_df = pd.DataFrame({"cutoff": trade_dates})
            dates_df["cutoff"] = pd.to_datetime(dates_df["cutoff"])
            merged = pd.merge_asof(
                dates_df.sort_values("cutoff"),
                group[["available_at"] + financial_cols].rename(columns={"available_at": "cutoff"}),
                on="cutoff",
                direction="backward",
            )
            merged["symbol"] = symbol
            results.append(merged)

        if not results:
            return pd.DataFrame(columns=list(FINANCIAL_FIELDS.values()))

        return pd.concat(results, ignore_index=True)


def build_pit_events(years: Optional[list[int]] = None) -> pd.DataFrame:
    """
    构建标准化 PIT 事件表。
    默认合并所有已下载年份的 raw 数据。
    """
    store = PITStore()
    if years is None:
        df = store.load_all_raw()
    else:
        parts = [store.load_raw(y) for y in sorted(years)]
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    if df.empty:
        return df

    # 统一字段类型
    df["symbol"] = df["symbol"].astype(str)
    df["ann_date"] = df["ann_date"].astype(str)
    df["report_period"] = pd.to_datetime(df["report_period"], format="%Y%m%d").dt.date

    # available_at = 公告日 20:00:00
    df["available_at"] = pd.to_datetime(
        df["ann_date"] + " 20:00:00",
        format="%Y%m%d %H:%M:%S",
    )

    # 数值字段转 float
    numeric_cols = [v for k, v in FINANCIAL_FIELDS.items() if v not in ("symbol", "ann_date", "report_period")]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 去重：同一 symbol/report_period/available_at 只保留一条
    df = df.drop_duplicates(subset=["symbol", "report_period", "available_at"], keep="last")

    # 保存
    store.save_events(df)
    return df


def main():
    import argparse

    parser = argparse.ArgumentParser(description="PIT 财务数据下载与构建")
    parser.add_argument("--download", action="store_true", help="下载指定年份 raw 数据")
    parser.add_argument("--build", action="store_true", help="构建 pit_events.parquet")
    parser.add_argument("--year", type=int, default=datetime.now().year, help="年份")
    args = parser.parse_args()

    if args.download:
        dl = PITDataDownloader()
        df = dl.download_year(args.year)
        if not df.empty:
            PITStore().save_raw(args.year, df)
            print(f"已保存 {args.year} 年 raw 数据，共 {len(df)} 条")
        else:
            print(f"{args.year} 年无数据")
    elif args.build:
        df = build_pit_events()
        print(f"pit_events 构建完成，共 {len(df)} 条")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

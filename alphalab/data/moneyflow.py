"""
个股资金流数据模块（tushare moneyflow）

提供大单/中单/小单/超大单资金流的下载与本地 Parquet 存储。
数据统一存放在 ~/.agilab/datalake/parquet/moneyflow/year={yyyy}.parquet

字段（金额单位：万元）：
  buy_sm/sell_sm   小单（<4万股 或 <2万元）
  buy_md/sell_md   中单
  buy_lg/sell_lg   大单（20-100万股）
  buy_elg/sell_elg 超大单（>100万股 或 >50万元）
  net_mf_amount    净流入（全部单型合计）
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

import pandas as pd

from alphalab.config import DATALAKE_DIR
from alphalab.data.storage import Storage
from alphalab.data.tushare_client import TushareClient
from alphalab.utils.date import TradeDateUtils


MONEYFLOW_DIR = DATALAKE_DIR / "parquet" / "moneyflow"
MONEYFLOW_DIR.mkdir(parents=True, exist_ok=True)

# 资金流字段（amount 单位万元）
MONEYFLOW_COLUMNS = [
    "symbol", "trade_date",
    "buy_sm_amount", "sell_sm_amount",
    "buy_md_amount", "sell_md_amount",
    "buy_lg_amount", "sell_lg_amount",
    "buy_elg_amount", "sell_elg_amount",
    "net_mf_amount",
]


class MoneyflowDownloader:
    """资金流数据下载器（按日下载全市场，按年合并 Parquet）"""

    def __init__(self, client: Optional[TushareClient] = None, storage: Optional[Storage] = None):
        self.client = client or TushareClient()
        self.storage = storage or Storage()
        self.utils = TradeDateUtils(self.storage)

    def build(self, start_date: str, end_date: Optional[str] = None):
        """构建历史资金流数据"""
        if end_date is None:
            end_date = time.strftime("%Y%m%d")

        trade_dates = self.utils.get_trade_dates(start_date, end_date)
        if not trade_dates:
            print(f"区间 {start_date} ~ {end_date} 无交易日")
            return
        print(f"共 {len(trade_dates)} 个交易日需要下载")

        for trade_date in trade_dates:
            self._download_one_day(trade_date)

        print("资金流数据构建完成")

    def _download_one_day(self, trade_date: str):
        """下载单日资金流数据"""
        year = int(trade_date[:4])

        existing = self._load_year(year)
        if not existing.empty and trade_date in existing["trade_date"].values:
            return  # 已存在，跳过

        df = self.client.query("moneyflow", trade_date=trade_date)
        if df.empty:
            print(f"{trade_date} 无资金流数据")
            return

        df = df.rename(columns={"ts_code": "symbol"})
        df = df[[c for c in MONEYFLOW_COLUMNS if c in df.columns]]

        # 数值转换
        for col in MONEYFLOW_COLUMNS:
            if col not in ("symbol", "trade_date"):
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # 合并去重写入
        if not existing.empty:
            df = pd.concat([existing, df], ignore_index=True)
            df = df.drop_duplicates(subset=["symbol", "trade_date"], keep="last")

        df = df.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
        self._save_year(year, df)

        n = len(df)
        if n % 500 == 0 or trade_date == df["trade_date"].max():
            print(f"{trade_date} 完成，{year} 年累计 {len(df)} 条")

        time.sleep(0.15)  # 限速

    @staticmethod
    def _year_path(year: int) -> Path:
        return MONEYFLOW_DIR / f"year={year}.parquet"

    def _load_year(self, year: int) -> pd.DataFrame:
        path = self._year_path(year)
        if not path.exists():
            return pd.DataFrame(columns=MONEYFLOW_COLUMNS)
        return pd.read_parquet(path)

    def _save_year(self, year: int, df: pd.DataFrame):
        """原子写入年度 Parquet"""
        path = self._year_path(year)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        pd.read_parquet(tmp)  # 校验
        os.replace(tmp, path)

    def load_year(self, year: int) -> pd.DataFrame:
        """公开读取接口"""
        return self._load_year(year)

    def load_range(self, start: str, end: str) -> pd.DataFrame:
        """读取日期范围"""
        parts = []
        for year in range(int(start[:4]), int(end[:4]) + 1):
            df = self._load_year(year)
            if not df.empty:
                parts.append(df)
        if not parts:
            return pd.DataFrame(columns=MONEYFLOW_COLUMNS)
        df = pd.concat(parts, ignore_index=True)
        df["trade_date"] = df["trade_date"].astype(str)
        return df[(df["trade_date"] >= start) & (df["trade_date"] <= end)].reset_index(drop=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AlphaLab 资金流数据下载器")
    parser.add_argument("--build", action="store_true", help="构建历史数据")
    parser.add_argument("--update", action="store_true", help="增量更新")
    parser.add_argument("--start", type=str, default="20200101")
    parser.add_argument("--end", type=str)
    args = parser.parse_args()

    dl = MoneyflowDownloader()
    if args.build:
        dl.build(args.start, args.end)
    elif args.update:
        # 找最新日期增量更新
        latest = None
        for p in sorted(MONEYFLOW_DIR.glob("year=*.parquet"), reverse=True):
            df = pd.read_parquet(p)
            if not df.empty:
                latest = df["trade_date"].max()
                break
        if latest:
            print(f"从 {latest} 增量更新")
            dl.build(str(latest))
        else:
            print("无历史数据，请先 --build")
    else:
        parser.print_help()

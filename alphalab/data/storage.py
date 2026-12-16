"""
数据存储模块

提供 Parquet 和 SQLite 的读写封装，统一管理本地数据。
数据统一存放在 ~/.agilab/datalake 下。
"""

import os
import shutil
from pathlib import Path
from typing import Optional

import pandas as pd
import sqlite_utils

from alphalab.config import DATALAKE_DIR
from alphalab.data.schema import (
    CB_DAILY_COLUMNS,
    DAILY_COLUMNS,
    ETF_DAILY_COLUMNS,
    FUND_NAV_COLUMNS,
    FUT_DAILY_COLUMNS,
    SQLITE_SCHEMA,
)

# 数据子目录
PARQUET_DIR = DATALAKE_DIR / "parquet"
SQLITE_DIR = DATALAKE_DIR / "sqlite"

PARQUET_DIR.mkdir(parents=True, exist_ok=True)
SQLITE_DIR.mkdir(parents=True, exist_ok=True)


class Storage:
    """本地数据存储管理"""

    def __init__(self, db_path: Optional[Path] = None):
        """
        初始化存储

        Args:
            db_path: SQLite 数据库路径，默认使用 ~/.agilab/datalake/sqlite/metadata.db
        """
        self.db_path = db_path or (SQLITE_DIR / "metadata.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_tables()

    @property
    def db(self):
        """返回 sqlite_utils 数据库对象"""
        return sqlite_utils.Database(str(self.db_path))

    def _init_tables(self):
        """初始化元数据表"""
        with self.db as db:
            for table_name, sql in SQLITE_SCHEMA.items():
                if table_name not in db.table_names():
                    db.execute(sql)

    # ------------------ SQLite 操作 ------------------

    def insert_trade_cal(self, df: pd.DataFrame):
        """写入交易日历"""
        records = df.copy()
        if "cal_date" in records.columns:
            records = records.rename(columns={"cal_date": "trade_date"})
        records["is_open"] = records["is_open"].astype(int)
        # 只保留需要的字段
        records = records[["trade_date", "is_open"]]
        with self.db as db:
            db["trade_cal"].insert_all(records.to_dict("records"), pk="trade_date", replace=True)

    def insert_stock_basic(self, df: pd.DataFrame):
        """写入股票基础信息"""
        records = df.to_dict("records")
        with self.db as db:
            db["stock_basic"].insert_all(records, pk="symbol", replace=True)

    def read_trade_cal(self) -> pd.DataFrame:
        """读取交易日历（按 trade_date 升序，保证构建顺序正确）

        注意: TEXT 主键表的物理行序由插入批次决定，不保证有序，
        必须显式 ORDER BY（否则 build 会从最新日期倒序处理）。
        """
        with self.db as db:
            return pd.DataFrame(
                db.execute("SELECT trade_date, is_open FROM trade_cal ORDER BY trade_date ASC").fetchall(),
                columns=["trade_date", "is_open"],
            )

    def insert_etf_basic(self, df: pd.DataFrame):
        """写入场内基金基础信息"""
        records = df.to_dict("records")
        with self.db as db:
            db["etf_basic"].insert_all(records, pk="symbol", replace=True)

    def insert_fund_basic(self, df: pd.DataFrame):
        """写入场外基金基础信息"""
        records = df.to_dict("records")
        with self.db as db:
            db["fund_basic"].insert_all(records, pk="symbol", replace=True)

    def read_fund_basic(self) -> pd.DataFrame:
        """读取场外基金基础信息"""
        with self.db as db:
            return pd.DataFrame(db["fund_basic"].rows)

    def insert_fut_basic(self, df: pd.DataFrame):
        """写入期货合约基础信息"""
        records = df.to_dict("records")
        with self.db as db:
            db["fut_basic"].insert_all(records, pk="symbol", replace=True)

    def read_fut_basic(self) -> pd.DataFrame:
        """读取期货合约基础信息"""
        with self.db as db:
            return pd.DataFrame(db["fut_basic"].rows)

    def insert_cb_basic(self, df: pd.DataFrame):
        """写入可转债基础信息"""
        records = df.to_dict("records")
        with self.db as db:
            db["cb_basic"].insert_all(records, pk="symbol", replace=True)

    def read_cb_basic(self) -> pd.DataFrame:
        """读取可转债基础信息"""
        with self.db as db:
            return pd.DataFrame(db["cb_basic"].rows)

    def read_stock_basic(self) -> pd.DataFrame:
        """读取股票基础信息"""
        with self.db as db:
            return pd.DataFrame(db["stock_basic"].rows)

    def read_etf_basic(self) -> pd.DataFrame:
        """读取场内基金基础信息"""
        with self.db as db:
            return pd.DataFrame(db["etf_basic"].rows)

    def log_download(self, api_name: str, params: str, record_count: int, status: str = "success", error: str = ""):
        """记录下载日志"""
        with self.db as db:
            db["download_log"].insert({
                "api_name": api_name,
                "params": params,
                "record_count": record_count,
                "status": status,
                "error": error,
            })

    # ------------------ Parquet 操作 ------------------

    @staticmethod
    def _yearly_parquet_path(year: int, category: str = "daily_bars") -> Path:
        """构建年度 Parquet 文件路径"""
        path = PARQUET_DIR / category
        path.mkdir(parents=True, exist_ok=True)
        return path / f"year={year}.parquet"

    def _category_columns(self, category: str) -> list:
        """按存储分区返回数据契约列"""
        if category == "etf_bars":
            return ETF_DAILY_COLUMNS
        if category == "fund_nav":
            return FUND_NAV_COLUMNS
        if category == "fut_bars":
            return FUT_DAILY_COLUMNS
        if category == "cb_bars":
            return CB_DAILY_COLUMNS
        return DAILY_COLUMNS

    def save_daily(self, df: pd.DataFrame, year: int, category: str = "daily_bars"):
        """
        保存年度行情数据（追加模式）

        如果当年文件已存在，则合并后去重写入。
        category: 存储分区，"daily_bars"（个股）或 "etf_bars"（ETF）。
        """
        columns = self._category_columns(category)
        path = self._yearly_parquet_path(year, category)
        existing = self.load_daily(year, category) if path.exists() else pd.DataFrame(columns=columns)

        merged = pd.concat([existing, df], ignore_index=True)
        merged = merged.drop_duplicates(subset=["symbol", "trade_date"], keep="last")
        self._write_parquet_atomic(merged, path)

    def load_daily(self, year: int, category: str = "daily_bars") -> pd.DataFrame:
        """读取年度行情数据，category 同 save_daily"""
        path = self._yearly_parquet_path(year, category)
        if not path.exists():
            return pd.DataFrame(columns=self._category_columns(category))
        return pd.read_parquet(path)

    @staticmethod
    def _write_parquet_atomic(df: pd.DataFrame, target_path: Path):
        """原子写入 Parquet 文件"""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(".tmp")
        df.to_parquet(tmp_path, index=False)
        # 校验可读性
        pd.read_parquet(tmp_path)
        os.replace(tmp_path, target_path)


if __name__ == "__main__":
    # 独立测试
    storage = Storage()
    print("数据库路径:", storage.db_path)
    print("表名:", storage.db.table_names())

    # 测试写入/读取交易日历
    test_df = pd.DataFrame({
        "trade_date": ["20240101", "20240102"],
        "is_open": [0, 1],
    })
    storage.insert_trade_cal(test_df)
    print(storage.read_trade_cal())

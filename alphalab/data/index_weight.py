"""
指数成分权重数据模块

提供指数成分股的下载、标准化存储与 Point-in-Time 查询。
数据统一存放在 ~/.agilab/datalake/parquet/index_weight/。

参考 tualpha：
- index_weight 表结构：index_code, con_code, trade_date, weight
- 按 (index_code, year) 分区存储
- 每日截面取最新 trade_date <= 当日的成分股快照
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

from alphalab.config import DATALAKE_DIR
from alphalab.data.tushare_client import TushareClient


# 指数成分股数据根目录
INDEX_WEIGHT_DIR = DATALAKE_DIR / "parquet" / "index_weight"
INDEX_WEIGHT_DIR.mkdir(parents=True, exist_ok=True)

# 默认跟踪的指数
DEFAULT_INDEX_CODES = {
    "000300.SH": "沪深300",
    "000905.SH": "中证500",
    "000852.SH": "中证1000",
    "000016.SH": "上证50",
}

# 指数成分股表字段
INDEX_WEIGHT_COLUMNS = ["index_code", "con_code", "trade_date", "weight"]


def _index_weight_path(index_code: str, year: int) -> Path:
    """指数成分股年度分区路径"""
    code = index_code.upper().replace(".", "_")
    return INDEX_WEIGHT_DIR / f"index_code={code}" / f"year={year}.parquet"


class IndexWeightStore:
    """指数成分股权重存储"""

    def __init__(self):
        self.client = TushareClient()

    def download_year(self, index_code: str, year: int) -> pd.DataFrame:
        """下载某指数全年的成分股数据（按交易日逐日拉取）"""
        from alphalab.data.storage import Storage

        storage = Storage()
        cal = storage.read_trade_cal()
        if cal.empty:
            raise ValueError("trade_cal 为空，请先下载交易日历")

        # 筛选当年开市交易日
        cal["trade_date"] = pd.to_datetime(cal["trade_date"])
        cal = cal[cal["is_open"] == 1]
        cal = cal[(cal["trade_date"] >= f"{year}-01-01") & (cal["trade_date"] <= f"{year}-12-31")]
        dates = cal["trade_date"].dt.strftime("%Y%m%d").tolist()

        rows = []
        for trade_date in dates:
            try:
                df = self.client.query(
                    "index_weight",
                    index_code=index_code,
                    trade_date=trade_date,
                )
                if df is None or df.empty:
                    continue
                df = df.rename(columns={
                    "index_code": "index_code",
                    "con_code": "con_code",
                    "trade_date": "trade_date",
                    "weight": "weight",
                })
                df = df[INDEX_WEIGHT_COLUMNS]
                rows.append(df)
            except Exception as e:
                # 接口可能权限不足或频率限制，继续
                print(f"下载 {index_code} {trade_date} 失败: {e}")
                continue

        if not rows:
            return pd.DataFrame(columns=INDEX_WEIGHT_COLUMNS)
        return pd.concat(rows, ignore_index=True)

    def save(self, index_code: str, year: int, df: pd.DataFrame) -> None:
        """保存某指数某年数据"""
        path = _index_weight_path(index_code, year)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        df.to_parquet(tmp_path, index=False)
        pd.read_parquet(tmp_path)  # 校验
        os.replace(tmp_path, path)

    def load(self, index_code: str, year: int) -> pd.DataFrame:
        """读取某指数某年数据"""
        path = _index_weight_path(index_code, year)
        if not path.exists():
            return pd.DataFrame(columns=INDEX_WEIGHT_COLUMNS)
        return pd.read_parquet(path)

    def load_range(self, index_code: str, years: Sequence[int]) -> pd.DataFrame:
        """读取某指数多年数据"""
        parts = []
        for year in years:
            df = self.load(index_code, year)
            if not df.empty:
                parts.append(df)
        if not parts:
            return pd.DataFrame(columns=INDEX_WEIGHT_COLUMNS)
        return pd.concat(parts, ignore_index=True)


def build_index_membership_matrix(
    index_code: str,
    years: Sequence[int],
    trade_dates: pd.DatetimeIndex,
    all_symbols: Sequence[str],
) -> pd.DataFrame:
    """
    构造 date × symbol 的成分股布尔 mask 矩阵。

    规则：每个交易日取最新 trade_date <= 当日的成分股快照。
    """
    store = IndexWeightStore()
    df = store.load_range(index_code, years)
    if df.empty:
        # 无数据时返回全 False
        return pd.DataFrame(False, index=trade_dates, columns=all_symbols)

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values("trade_date")

    # 对每个交易日，找到最新快照
    snap_dates = df["trade_date"].unique()
    mask = pd.DataFrame(False, index=trade_dates, columns=all_symbols)

    for date in trade_dates:
        # 找到 <= date 的最新快照日
        valid_dates = snap_dates[snap_dates <= date]
        if len(valid_dates) == 0:
            continue
        snapshot = valid_dates[-1]
        members = df[df["trade_date"] == snapshot]["con_code"].unique()
        members = [m for m in members if m in mask.columns]
        if members:
            mask.loc[date, members] = True

    return mask


def apply_pool_mask(
    factor: pd.DataFrame,
    mask: pd.DataFrame,
) -> pd.DataFrame:
    """把非成分股的因子值设为 NaN"""
    return factor.where(mask.reindex(index=factor.index, columns=factor.columns))

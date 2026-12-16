"""本地数据概览服务

封装 DataQueryUtils，为 /dashboard 提供本地数据资产统计：
- 股票总数（本地 stock_basic 去重）
- 有日线数据的股票数
- 最新日线日期
- 最新一天的日线覆盖数
- 最新 PIT 报告期
- 本地交易日历天数
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from alphalab.config import DATALAKE_DIR
from alphalab.data import DataQueryUtils

# 缓存依赖的 parquet 数据源（mtime 变化即失效）
_DATA_DIRS = ["daily_bars", "etf_bars", "fund_nav", "factors", "pits"]
_DATA_FILES = ["pit_events.parquet"]


class DataSummary:
    """本地数据概览，带缓存。

    缓存持久化到 datalake/dashboard_summary.json；当底层 parquet 文件的
    修改时间晚于缓存写入时间时自动失效重算（数据更新后无需手动刷新）。
    """

    _lock = threading.Lock()

    def __init__(self) -> None:
        self.query = DataQueryUtils()
        # 缓存文件放在 datalake 下，避免每次请求都扫描 parquet
        self._cache_path = DATALAKE_DIR / "dashboard_summary.json"
        self._cache: dict = {}
        self._load_cache()

    # ------------------- 缓存管理 -------------------

    def _load_cache(self) -> None:
        """从本地 JSON 加载缓存"""
        try:
            if self._cache_path.exists():
                self._cache = json.loads(self._cache_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            self._cache = {}

    def _save_cache(self) -> None:
        """保存缓存到本地 JSON"""
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path.write_text(json.dumps(self._cache, ensure_ascii=False), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    def _set_cache(self, key: str, value) -> None:
        self._cache[key] = value
        self._cache["cache_ts"] = time.time()
        self._save_cache()

    def _get_cache(self, key: str):
        """读缓存；底层 parquet 有更新（mtime 晚于缓存写入）则整体失效"""
        if self._data_newer_than_cache():
            self._cache.clear()
        return self._cache.get(key)

    def _data_newer_than_cache(self) -> bool:
        """检查 parquet 数据文件的修改时间是否晚于缓存写入时间"""
        cache_ts = self._cache.get("cache_ts", 0)
        try:
            for name in _DATA_DIRS:
                base = DATALAKE_DIR / "parquet" / name
                if not base.exists():
                    continue
                for path in base.glob("*.parquet"):
                    if path.stat().st_mtime > cache_ts:
                        return True
            for name in _DATA_FILES:
                path = DATALAKE_DIR / "parquet" / name
                if path.exists() and path.stat().st_mtime > cache_ts:
                    return True
        except Exception:  # noqa: BLE001
            return True
        return False

    # ------------------- 统计接口 -------------------

    def total_symbols(self) -> int:
        """本地股票基础信息去重数量（缓存）"""
        cached = self._get_cache("total_symbols")
        if cached is not None:
            return cached
        try:
            df = self.query.read_basic(asset="stock")
            value = int(df["symbol"].nunique()) if not df.empty and "symbol" in df.columns else 0
        except Exception:  # noqa: BLE001
            value = 0
        self._set_cache("total_symbols", value)
        return value

    def latest_daily_date(self) -> Optional[str]:
        """本地最新日线日期（缓存），返回 %Y%m%d 字符串"""
        cached = self._get_cache("latest_daily_date")
        if cached is not None:
            return cached
        value = self._compute_latest_date("daily_bars")
        if value:
            self._set_cache("latest_daily_date", value)
        return value

    @staticmethod
    def _compute_latest_date(category: str) -> Optional[str]:
        """扫描指定分区的最新交易日期"""
        base = DATALAKE_DIR / "parquet" / category
        if not base.exists():
            return None
        paths = list(base.glob("year=*.parquet"))
        if not paths:
            return None
        # 取最新年份文件
        latest_path = sorted(paths, key=lambda p: p.stem.split("=")[-1])[-1]
        try:
            df = pd.read_parquet(latest_path, columns=["trade_date"])
            if df.empty:
                return None
            latest = df["trade_date"].max()
            if isinstance(latest, pd.Timestamp):
                latest = latest.strftime("%Y%m%d")
            return str(latest)
        except Exception:  # noqa: BLE001
            return None

    def earliest_daily_date(self) -> Optional[str]:
        """本地最早日线日期（缓存），返回 %Y%m%d 字符串"""
        cached = self._get_cache("earliest_daily_date")
        if cached is not None:
            return cached
        value = self._compute_earliest_daily_date()
        if value:
            self._set_cache("earliest_daily_date", value)
        return value

    def _compute_earliest_daily_date(self) -> Optional[str]:
        base = DATALAKE_DIR / "parquet" / "daily_bars"
        if not base.exists():
            return None
        paths = list(base.glob("year=*.parquet"))
        if not paths:
            return None
        earliest_path = sorted(paths, key=lambda p: p.stem.split("=")[-1])[0]
        try:
            df = pd.read_parquet(earliest_path, columns=["trade_date"])
            if df.empty:
                return None
            earliest = df["trade_date"].min()
            if isinstance(earliest, pd.Timestamp):
                earliest = earliest.strftime("%Y%m%d")
            return str(earliest)
        except Exception:  # noqa: BLE001
            return None

    def latest_daily_count(self) -> int:
        """最新有数据交易日覆盖的股票数量（缓存）"""
        cached = self._get_cache("latest_daily_count")
        if cached is not None:
            return cached
        latest_date = self.latest_daily_date()
        if latest_date is None:
            return 0
        try:
            year = int(latest_date[:4])
            df = self.query.load_daily(year)
            if df.empty or "trade_date" not in df.columns:
                return 0
            td = df["trade_date"].astype(str).str.replace("-", "")
            count = int((td == latest_date).sum())
        except Exception:  # noqa: BLE001
            count = 0
        self._set_cache("latest_daily_count", count)
        return count

    def symbols_with_data(self) -> int:
        """本地日线有数据的去重股票数（缓存）"""
        cached = self._get_cache("symbols_with_data")
        if cached is not None:
            return cached
        try:
            count = self._count_symbols_with_data()
        except Exception:  # noqa: BLE001
            count = 0
        self._set_cache("symbols_with_data", count)
        return count

    def _count_symbols_with_data(self) -> int:
        """扫描所有 parquet 的 symbol 列去重计数，使用 columns 参数减少 IO"""
        base = DATALAKE_DIR / "parquet" / "daily_bars"
        if not base.exists():
            return 0
        paths = list(base.glob("year=*.parquet"))
        if not paths:
            return 0
        symbols: set = set()
        for path in paths:
            try:
                df = pd.read_parquet(path, columns=["symbol"])
                if not df.empty:
                    symbols.update(df["symbol"].unique().tolist())
            except Exception:  # noqa: BLE001
                continue
        return len(symbols)

    def latest_pit_date(self) -> Optional[str]:
        """本地最新 PIT 报告期（缓存）"""
        cached = self._get_cache("latest_pit_date")
        if cached is not None:
            return cached
        value = self._compute_latest_pit_date()
        if value:
            self._set_cache("latest_pit_date", value)
        return value

    def _compute_latest_pit_date(self) -> Optional[str]:
        pit_path = DATALAKE_DIR / "parquet" / "pit_events.parquet"
        if not pit_path.exists():
            return None
        try:
            df = pd.read_parquet(pit_path, columns=["report_date"])
            if df.empty:
                return None
            latest = df["report_date"].max()
            if isinstance(latest, pd.Timestamp):
                latest = latest.strftime("%Y%m%d")
            return str(latest)
        except Exception:  # noqa: BLE001
            return None

    def trade_cal_days(self) -> int:
        """本地交易日历天数（缓存）"""
        cached = self._get_cache("trade_cal_days")
        if cached is not None:
            return cached
        try:
            df = self.query.read_trade_cal()
            value = int(len(df)) if not df.empty else 0
        except Exception:  # noqa: BLE001
            value = 0
        self._set_cache("trade_cal_days", value)
        return value

    def latest_etf_date(self) -> Optional[str]:
        """本地最新 ETF 日线日期（缓存）"""
        cached = self._get_cache("latest_etf_date")
        if cached is not None:
            return cached
        value = self._compute_latest_date("etf_bars")
        if value:
            self._set_cache("latest_etf_date", value)
        return value

    def total_etf_symbols(self) -> int:
        """本地 ETF 基础信息去重数量（缓存）"""
        cached = self._get_cache("total_etf_symbols")
        if cached is not None:
            return cached
        try:
            df = self.query.read_basic(asset="etf")
            value = int(df["symbol"].nunique()) if not df.empty and "symbol" in df.columns else 0
        except Exception:  # noqa: BLE001
            value = 0
        self._set_cache("total_etf_symbols", value)
        return value

    def total_fund_symbols(self) -> int:
        """本地场外基金基础信息去重数量（缓存）"""
        cached = self._get_cache("total_fund_symbols")
        if cached is not None:
            return cached
        try:
            df = self.query.read_basic(asset="fund")
            value = int(df["symbol"].nunique()) if not df.empty and "symbol" in df.columns else 0
        except Exception:  # noqa: BLE001
            value = 0
        self._set_cache("total_fund_symbols", value)
        return value

    def latest_fund_date(self) -> Optional[str]:
        """本地最新场外基金净值日期（缓存）"""
        cached = self._get_cache("latest_fund_date")
        if cached is not None:
            return cached
        value = self._compute_latest_date("fund_nav")
        if value:
            self._set_cache("latest_fund_date", value)
        return value

    def refresh(self) -> dict:
        """强制刷新缓存并返回 summary"""
        self._cache.clear()
        return self.summary()

    def summary(self) -> dict:
        """返回 dashboard 所需的数据概览字典"""
        return {
            "total_symbols": self.total_symbols(),
            "symbols_with_data": self.symbols_with_data(),
            "latest_daily_date": self.latest_daily_date(),
            "latest_daily_count": self.latest_daily_count(),
            "latest_etf_date": self.latest_etf_date(),
            "total_etf_symbols": self.total_etf_symbols(),
            "total_fund_symbols": self.total_fund_symbols(),
            "latest_fund_date": self.latest_fund_date(),
            "latest_pit_date": self.latest_pit_date(),
            "trade_cal_days": self.trade_cal_days(),
            "cache_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

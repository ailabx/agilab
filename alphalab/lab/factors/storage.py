"""
因子数据存储

提供因子的读写、增量更新和自动检测。
"""

import os
from pathlib import Path
from typing import List, Optional

import pandas as pd

from alphalab.config import DATALAKE_DIR
from alphalab.data.storage import Storage
from alphalab.lab.factors.compute import FactorComputer


PARQUET_DIR = DATALAKE_DIR / "parquet" / "factors"
PARQUET_DIR.mkdir(parents=True, exist_ok=True)


def _active_factor_definitions() -> list[dict]:
    """从 factor_library 读取活跃的预置/用户因子定义"""
    try:
        from alphalab.factor_library.repository import FactorRepository
        repo = FactorRepository()
        factors = repo.list_factors(active_only=True)
        return [{"name": f.name, "expr": f.formula} for f in factors]
    except Exception:
        return []


def _definitions_for_names(names: List[str]) -> list[dict]:
    """按名称从 factor_library 读取因子定义"""
    try:
        from alphalab.factor_library.repository import FactorRepository
        repo = FactorRepository()
        defs = []
        for n in names:
            f = repo.get_factor(n)
            if f is not None and f.is_active:
                defs.append({"name": f.name, "expr": f.formula})
        return defs
    except Exception:
        return []


class FactorStorage:
    """因子存储管理"""

    INDEX_COLS = ["symbol", "trade_date"]

    def __init__(self):
        self.storage = Storage()
        self.computer = FactorComputer()

    def _path(self, year: int) -> Path:
        """年度因子文件路径"""
        return PARQUET_DIR / f"year={year}.parquet"

    def load(self, year: int) -> pd.DataFrame:
        """读取某一年因子数据"""
        path = self._path(year)
        if not path.exists():
            return pd.DataFrame(columns=self.INDEX_COLS)
        df = pd.read_parquet(path)
        return df

    def save(self, df: pd.DataFrame, year: int):
        """保存某一年因子数据"""
        path = self._path(year)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._write_parquet_atomic(df, path)

    @staticmethod
    def _write_parquet_atomic(df: pd.DataFrame, target_path: Path):
        """原子写入 Parquet"""
        tmp_path = target_path.with_suffix(".tmp")
        df.to_parquet(tmp_path, index=False)
        pd.read_parquet(tmp_path)  # 校验可读性
        os.replace(tmp_path, target_path)

    def list_factors(self, year: int) -> List[str]:
        """返回某一年已存在的因子列名"""
        df = self.load(year)
        if df.empty:
            return []
        return [c for c in df.columns if c not in self.INDEX_COLS]

    def update_year(self, year: int, factor_names: Optional[List[str]] = None, force: bool = False):
        """
        更新某一年度因子

        默认智能增量：
        - 如果该年份因子文件不存在 -> 全量计算
        - 如果该年份已有因子 -> 只补充/更新到 daily_bars 的最新交易日
        - force=True -> 覆盖式重算
        """
        from alphalab.lab.factors.registry import get_builtin_factors

        # 计算目标因子集：优先从 factor_library 读取活跃因子；fallback 到内置因子
        if factor_names is not None:
            # 如果指定了 factor_names，尝试从 factor_library 读取定义；否则回退到内置因子
            factor_definitions = _definitions_for_names(factor_names)
            target_names = factor_names
        else:
            factor_definitions = _active_factor_definitions()
            if factor_definitions:
                target_names = [f["name"] for f in factor_definitions]
            else:
                target_names = [f["name"] for f in get_builtin_factors()]
                factor_definitions = None

        # 获取 daily_bars 该年的最新日期
        df_bars = self.storage.load_daily(year)
        if df_bars.empty:
            print(f"{year} 年无行情数据，跳过")
            return
        df_bars["trade_date"] = pd.to_datetime(df_bars["trade_date"])
        bars_max_date = df_bars["trade_date"].max()

        # 获取当前因子文件的最新日期
        df_existing = self.load(year)
        if not force and not df_existing.empty:
            existing_max_date = pd.to_datetime(df_existing["trade_date"]).max()
            # 如果指定了具体 factor_names，检查这些因子是否都已存在且数据已是最新
            if factor_names is not None:
                missing = [n for n in factor_names if n not in df_existing.columns]
                if not missing and existing_max_date >= bars_max_date:
                    n_factors = len([c for c in df_existing.columns if c not in self.INDEX_COLS])
                    print(f"{year} 年因子从缓存加载，共 {n_factors} 个因子，最新日期 {existing_max_date.date()}")
                    return
                print(f"{year} 年增量计算指定因子: {factor_names}")
            elif existing_max_date >= bars_max_date:
                n_factors = len([c for c in df_existing.columns if c not in self.INDEX_COLS])
                print(f"{year} 年因子从缓存加载，共 {n_factors} 个因子，最新日期 {existing_max_date.date()}")
                return
            else:
                print(f"{year} 年因子增量更新: {existing_max_date.date()} -> {bars_max_date.date()}")
        else:
            print(f"{year} 年因子全量计算")

        print(f"{year} 年开始计算因子: {target_names}")
        df_new = self.computer.compute_year(year, target_names, factor_definitions=factor_definitions)
        if df_new.empty:
            print(f"{year} 年因子计算结果为空，跳过保存")
            return

        # 如果不是强制覆盖且已有数据，则合并去重
        if not force and not df_existing.empty:
            df_new = pd.concat([df_existing, df_new], ignore_index=True)
            df_new["trade_date"] = pd.to_datetime(df_new["trade_date"])
            df_new = df_new.drop_duplicates(subset=["symbol", "trade_date"], keep="last")
            df_new = df_new.sort_values(["symbol", "trade_date"]).reset_index(drop=True)

        self.save(df_new, year)
        print(f"{year} 年因子保存完成，共 {len(df_new.columns) - 2} 个因子，最新日期 {df_new['trade_date'].max().date()}")

    def has_latest(self, year: int, factor_names: Optional[List[str]] = None) -> bool:
        """检查某一年因子是否已是最新"""
        df_bars = self.storage.load_daily(year)
        if df_bars.empty:
            return True
        df_bars["trade_date"] = pd.to_datetime(df_bars["trade_date"])
        bars_max_date = df_bars["trade_date"].max()

        df_existing = self.load(year)
        if df_existing.empty:
            return False
        existing_max_date = pd.to_datetime(df_existing["trade_date"]).max()

        if existing_max_date < bars_max_date:
            return False

        if factor_names is not None:
            return all(n in df_existing.columns for n in factor_names)
        return True

    def update_range(self, start_year: int, end_year: int, factor_names: Optional[List[str]] = None):
        """更新指定年份范围"""
        for year in range(start_year, end_year + 1):
            print(f"处理 {year} 年...")
            self.update_year(year, factor_names)


if __name__ == "__main__":
    fs = FactorStorage()
    print("已存在因子:", fs.list_factors(2024))

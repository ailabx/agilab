"""因子工具入口

提供基于最新 data 预计算因子、整合复权价和 PIT 数据入宽表的统一接口。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from alphalab.lab.factors.registry import get_builtin_factors
from alphalab.lab.factors.storage import FactorStorage


class FactorUtils:
    """因子计算统一入口"""

    def __init__(self) -> None:
        self.storage = FactorStorage()

    def build_wide_table(
        self,
        start: str,
        end: str,
        factor_names: Optional[List[str]] = None,
        expressions: Optional[Dict[str, str]] = None,
    ) -> pd.DataFrame:
        """
        基于最新 data 预计算因子，整合复权价和 PIT 数据入宽表。

        实现上复用 FactorStorage/FactorUpdater，先持久化到 parquet，再读取拼接成宽表。

        Args:
            start: 开始日期，格式 %Y%m%d
            end: 结束日期，格式 %Y%m%d
            factor_names: 指定计算的内置因子名列表
            expressions: 自定义因子表达式，格式 {name: expr}

        Returns:
            长表 DataFrame，列包含 symbol, trade_date, 原始行情字段(已后复权), PIT 财务字段, 计算因子
        """
        if expressions is not None:
            factor_definitions = [
                {"name": name, "expr": expr} for name, expr in expressions.items()
            ]
            if factor_names is None:
                factor_names = list(expressions.keys())
            start_year = int(start[:4])
            end_year = int(end[:4])
            for year in range(start_year, end_year + 1):
                df_year = self.storage.computer.compute_year(
                    year,
                    factor_names=factor_names,
                    factor_definitions=factor_definitions,
                )
                if not df_year.empty:
                    self.storage.save(df_year, year)
        else:
            from alphalab.lab.factors.updater import FactorUpdater

            updater = FactorUpdater()
            updater.build(start, end)

        # 从 storage 读取结果并拼接
        start_year = int(start[:4])
        end_year = int(end[:4])
        parts: List[pd.DataFrame] = []
        for year in range(start_year, end_year + 1):
            df_year = self.storage.load(year)
            if not df_year.empty:
                parts.append(df_year)

        if not parts:
            return pd.DataFrame()

        df = pd.concat(parts, ignore_index=True)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        mask = (df["trade_date"] >= pd.to_datetime(start)) & (
            df["trade_date"] <= pd.to_datetime(end)
        )
        df = df[mask].copy()

        return df.sort_values(["symbol", "trade_date"]).reset_index(drop=True)

    @staticmethod
    def list_builtin_factors() -> List[Dict[str, str]]:
        """返回内置因子定义列表"""
        return get_builtin_factors()

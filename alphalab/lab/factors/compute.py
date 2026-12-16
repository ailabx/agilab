"""
因子计算模块（矩阵式实现）

1. 读取 daily_bars 长表
2. 按交易日历 reindex，对齐所有股票日期
3. pivot 成 date × symbol 矩阵
4. 用 ExpressionEngine 计算因子
5. 还原回长表格式
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from alphalab.data.storage import Storage
from alphalab.lab.factors.registry import get_builtin_factors
from alphalab.lab.factors.expression import ExpressionEngine
from alphalab.lab.factors.financial_merge import FinancialMerger


class FactorComputer:
    """因子计算器"""

    def __init__(self):
        self.storage = Storage()
        self.engine = ExpressionEngine()

    def _get_trade_dates(self, df_bars: pd.DataFrame) -> pd.DatetimeIndex:
        """从行情数据或交易日历获取完整的交易日期序列"""
        # 优先从 daily_bars 中的 trade_date 推断
        return pd.DatetimeIndex(sorted(df_bars["trade_date"].unique()))

    def _pivot_field(self, df_bars: pd.DataFrame, field: str, trade_dates: pd.DatetimeIndex) -> pd.DataFrame:
        """
        把长表的一个字段转成 date × symbol 矩阵

        Args:
            df_bars: 长表数据
            field: 字段名
            trade_dates: 完整的交易日期序列
        Returns:
            date × symbol 矩阵
        """
        df = df_bars[["symbol", "trade_date", field]].copy()
        df = df.drop_duplicates(subset=["symbol", "trade_date"], keep="last")
        matrix = df.pivot(index="trade_date", columns="symbol", values=field)
        matrix = matrix.reindex(trade_dates)
        return matrix

    @staticmethod
    def _unpivot(matrix: pd.DataFrame, name: str) -> pd.DataFrame:
        """
        把 date × symbol 矩阵还原为长表

        Returns:
            长表 DataFrame，列：symbol, trade_date, name
        """
        df = matrix.stack(future_stack=True).reset_index()
        df.columns = ["trade_date", "symbol", name]
        return df[["symbol", "trade_date", name]]

    def compute_year(
        self, year: int, factor_names: Optional[List[str]] = None, factor_definitions: Optional[List[dict]] = None
    ) -> pd.DataFrame:
        """
        计算某一年度的因子

        会自动加载上一年末尾数据作为预热，避免跨年因子窗口不足。

        Args:
            year: 年份
            factor_names: 指定计算的因子列表（兼容旧接口），None 表示全部
            factor_definitions: 自定义因子定义列表，格式 [{"name": ..., "expr": ...}]
                若提供则优先使用该列表，忽略 factor_names。

        Returns:
            因子长表 DataFrame
        """
        # 确定要计算的因子
        if factor_definitions is not None:
            all_factors = factor_definitions
        else:
            all_factors = get_builtin_factors()
            if factor_names is not None:
                all_factors = [f for f in all_factors if f["name"] in factor_names]

        # 计算最大 lookback
        max_lookback = 1
        for fdef in all_factors:
            try:
                lookback = self.engine.estimate_lookback(fdef["expr"])
                if lookback > max_lookback:
                    max_lookback = lookback
            except Exception:
                pass

        # 读取当年数据
        df_bars = self.storage.load_daily(year)
        if df_bars.empty:
            print(f"{year} 年无行情数据")
            return pd.DataFrame()

        # 确保 trade_date 是日期类型
        df_bars["trade_date"] = pd.to_datetime(df_bars["trade_date"])

        # 合并 PIT 财务字段（盘后预计算，直接入宽表）
        df_bars = FinancialMerger().merge(df_bars)

        # 如果需要 lookback，加载上一年末尾数据
        if max_lookback > 1:
            df_prev = self.storage.load_daily(year - 1)
            if not df_prev.empty:
                df_prev["trade_date"] = pd.to_datetime(df_prev["trade_date"])
                # 每只取最后 max_lookback 个交易日，作为当年计算的预热窗口
                df_prev = (
                    df_prev.sort_values("trade_date")
                    .groupby("symbol", group_keys=False)
                    .tail(max_lookback)
                )
                if not df_prev.empty:
                    df_bars = pd.concat([df_prev, df_bars], ignore_index=True)
                    df_bars = df_bars.drop_duplicates(subset=["symbol", "trade_date"], keep="last")

        # 获取交易日期
        trade_dates = self._get_trade_dates(df_bars)

        # 构建字段矩阵（因子计算输入 + 后续入宽表）
        fields = self._build_field_matrices(df_bars, trade_dates)
        field_names = list(fields.keys())

        # 计算每个因子，带进度显示
        result_frames = []
        total = len(all_factors)
        for i, fdef in enumerate(all_factors, 1):
            name = fdef["name"]
            expr = fdef["expr"]
            pct = i * 100 // total
            try:
                matrix = self.engine.eval(expr, fields)
                df_factor = self._unpivot(matrix, name)
                result_frames.append(df_factor)
                print(f"[{year}] [{pct:3d}%] {i}/{total} {name} 计算完成")
            except Exception as e:
                print(f"[{year}] [{pct:3d}%] {i}/{total} {name} 计算失败: {e}")

        # 合并所有因子
        if result_frames:
            df_result = result_frames[0]
            for df in result_frames[1:]:
                df_result = df_result.merge(df, on=["symbol", "trade_date"], how="outer")
        else:
            df_result = pd.DataFrame()

        # 把原始字段（行情 + PIT 财务）也并入宽表，作为表达式评估的输入
        for col in field_names:
            df_field = self._unpivot(fields[col], col)
            if df_result.empty:
                df_result = df_field
            else:
                df_result = df_result.merge(df_field, on=["symbol", "trade_date"], how="outer")

        # 只返回当年数据
        start_of_year = pd.Timestamp(f"{year}-01-01")
        df_result = df_result[df_result["trade_date"] >= start_of_year]

        return df_result.sort_values(["symbol", "trade_date"]).reset_index(drop=True)

    def _build_field_matrices(self, df_bars: pd.DataFrame, trade_dates: pd.DatetimeIndex) -> Dict[str, pd.DataFrame]:
        """构建表达式中用到的所有字段矩阵（价格类字段直接用后复权价）"""
        # 基础字段来自 daily_bars 的列
        field_names = [c for c in df_bars.columns if c not in ["symbol", "trade_date"]]
        fields = {field: self._pivot_field(df_bars, field, trade_dates) for field in field_names}

        # 若缺少 vwap，用 amount/volume 推导
        if "vwap" not in fields and "amount" in fields and "volume" in fields:
            amount = fields["amount"]
            volume = fields["volume"]
            fields["vwap"] = amount / volume.replace(0, np.nan)

        # 因子计算默认使用 后复权价格：价格类字段直接替换为复权价
        # volume 是实际成交股数，不复权；amount 和价格挂钩，需要复权
        for price_field in ["open", "high", "low", "close", "amount"]:
            if price_field in fields and "factor" in fields:
                fields[price_field] = fields[price_field] * fields["factor"]

        return fields


if __name__ == "__main__":
    computer = FactorComputer()
    df = computer.compute_year(2024)
    print(df.head())

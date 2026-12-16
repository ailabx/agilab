"""
基于 alphalab ExpressionEngine 的轻量表达式计算封装

把长表（symbol/date/fields）转成矩阵，调用 ExpressionEngine.eval 计算表达式。
"""

from typing import Any, Dict

import pandas as pd


class ExpressionEvaluator:
    """封装 alphalab ExpressionEngine，支持长表输入"""

    def __init__(self):
        self.engine = None

    def _get_engine(self):
        if self.engine is None:
            from alphalab.lab.factors.expression import ExpressionEngine
            self.engine = ExpressionEngine()
        return self.engine

    def calculate(self, df: pd.DataFrame, expression: str) -> pd.Series:
        """
        对长表 df 计算 expression 表达式，返回 MultiIndex 上的 Series。

        df 需要包含 symbol, date 列以及表达式中引用的字段列。
        """
        df = df.copy()
        if not isinstance(df.index, pd.MultiIndex):
            df = df.set_index(["symbol", "date"])

        # 构建字段矩阵
        fields = {}
        for col in df.columns:
            if col in ["symbol", "date"]:
                continue
            matrix = df[col].unstack(level=0)
            fields[col] = matrix

        if not fields:
            raise ValueError("没有可用字段用于计算表达式")

        result_matrix = self._get_engine().eval(expression, fields)
        # 转成 MultiIndex Series
        result = result_matrix.stack(future_stack=True)
        # stack 后索引层级为 (date, symbol)，而 df.index 为 (symbol, date)；
        # 两者层级相反，直接 reindex 会全部失配导致结果退化为全 NaN。
        # 修复：先 swaplevel 对齐层级，再 reindex。
        if isinstance(result.index, pd.MultiIndex) and result.index.nlevels == 2:
            result = result.swaplevel(0, 1).sort_index()
        result = result.reindex(df.index)
        return result

"""
因子校验器 (FactorValidator)

复用 ExpressionEngine 做语法、字段、可计算性校验。
支持表达式因子和代码因子两种类型。
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from alphalab.lab.factors.expression import ExpressionEngine


class ExpressionValidator:
    """表达式因子校验器"""

    def __init__(self, fields: Optional[List[str]] = None):
        self.engine = ExpressionEngine()
        self.fields = fields or []
        self._sample_inputs: Optional[Dict[str, pd.DataFrame]] = None

    def _build_sample_inputs(self, rows: int = 60, cols: int = 5) -> Dict[str, pd.DataFrame]:
        if self._sample_inputs is not None:
            return self._sample_inputs
        dates = pd.date_range("2024-01-01", periods=rows, freq="B")
        symbols = [f"s{i:04d}" for i in range(1, cols + 1)]
        np.random.seed(42)
        close = pd.DataFrame(
            np.random.rand(rows, cols).cumsum(axis=0) + 10,
            index=dates, columns=symbols,
        )
        high = close * (1 + np.abs(np.random.randn(rows, cols) * 0.02))
        low = close * (1 - np.abs(np.random.randn(rows, cols) * 0.02))
        volume = pd.DataFrame(
            np.random.randint(1e6, 1e8, size=(rows, cols)),
            index=dates, columns=symbols,
        )
        inputs = {
            "open": close * (1 + np.random.randn(rows, cols) * 0.01),
            "high": high, "low": low, "close": close,
            "volume": volume,
            "amount": pd.DataFrame(
                np.random.randint(1e7, 1e9, size=(rows, cols)),
                index=dates, columns=symbols,
            ),
            "turnover_rate": volume / 1e8,
            "turnover_rate_f": volume / 1e8 * 1.1,
            "volume_ratio": pd.DataFrame(np.random.rand(rows, cols) + 1, index=dates, columns=symbols),
            "vwap": close * (1 + np.random.randn(rows, cols) * 0.005),
        }
        fin_fields = [
            "pe", "pe_ttm", "pb", "ps", "ps_ttm", "dv_ratio", "dv_ttm",
            "total_share", "float_share", "free_share", "total_mv", "circ_mv",
            "limit_status", "roe", "roe_yoy", "eps", "bps", "netprofit_yoy",
            "revenue_yoy", "profit_dedt_yoy", "op_yoy", "grossprofit", "debt_to_assets",
        ]
        for fin in fin_fields:
            inputs[fin] = pd.DataFrame(np.random.rand(rows, cols) * 100, index=dates, columns=symbols)
        if self.fields:
            self._sample_inputs = {k: v for k, v in inputs.items() if k in self.fields}
        else:
            self._sample_inputs = inputs
        return self._sample_inputs

    def validate(self, expression: str) -> Dict:
        """完整校验：语法 + 字段 + 可计算"""
        expr = expression.strip()
        if not expr:
            return {"ok": False, "error": "空表达式"}

        # 未来函数黑名单
        if "shift(-" in expr or ".shift(-" in expr:
            return {"ok": False, "error": "疑似未来函数: shift(-n)"}

        # 语法
        try:
            self.engine.estimate_lookback(expr)
        except Exception as e:
            return {"ok": False, "error": f"语法错误: {e}"}

        # 字段
        import ast
        try:
            tree = ast.parse(expr, mode="eval")
        except Exception as e:
            return {"ok": False, "error": f"语法解析失败: {e}"}

        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names.add(node.id)
        func_names = set(self.engine.funcs.keys())
        field_names = names - func_names
        unknown = [f for f in field_names if f not in self.fields]
        if unknown:
            return {"ok": False, "error": f"未知字段: {unknown}"}

        # 可计算
        try:
            inputs = self._build_sample_inputs()
            self.engine.eval(expr, inputs)
        except Exception as e:
            return {"ok": False, "error": f"执行错误: {e}"}

        return {"ok": True, "error": None}

    @staticmethod
    def clean_expression(raw: str) -> Optional[str]:
        """清洗 LLM 返回的文本"""
        lines = raw.splitlines()
        cleaned = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith("```"):
                continue
            line = re.sub(r"^\s*(?:\d+\.\s*|-\s*|\*\s*)", "", line)
            cleaned.append(line)
        if not cleaned:
            return None
        return " ".join(cleaned).strip()

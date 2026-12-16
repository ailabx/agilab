"""Minimal factor expression DSL for pandas DataFrames.

Expressions are plain Python strings referencing these fields and functions:

Fields (all available on a per-symbol time series):
    open, high, low, close, volume, amount, turnover_rate,
    pe_ttm, pb, total_mv, circ_mv

Time-series functions (ts_*):
    ts_mean(x, d), ts_std(x, d), ts_corr(x, y, d),
    ts_delta(x, d), ts_zscore(x, d), ts_rank(x, d),
    ts_sum(x, d), ts_max(x, d), ts_min(x, d), ts_delay(x, d)

Cross-sectional functions (cs_*):
    cs_rank(x), cs_zscore(x), cs_winsorize(x, limits=0.05)
"""

import numpy as np
import pandas as pd


class Expr:
    def __init__(self, df, symbol_col="symbol", date_col="date"):
        self.df = df
        self.symbol_col = symbol_col
        self.date_col = date_col
        self._fields = {
            "open", "high", "low", "close", "volume", "amount",
            "turnover_rate", "pe_ttm", "pb", "total_mv", "circ_mv"
        }
        self._func_names = {
            "ts_mean", "ts_std", "ts_corr", "ts_delta", "ts_zscore", "ts_rank",
            "ts_sum", "ts_max", "ts_min", "ts_delay",
            "cs_rank", "cs_zscore", "cs_winsorize",
        }
        self._cache = {}

    def eval(self, expr: str):
        """Evaluate an expression string and return a pandas Series."""
        node = self._parse(expr)
        return self._eval_node(node)

    def _parse(self, expr: str):
        import ast
        tree = ast.parse(expr, mode="eval")
        return tree.body

    def _eval_node(self, node):
        import ast
        if isinstance(node, ast.Name):
            name = node.id
            if name in self._fields:
                return self._series(name)
            raise ValueError(f"Unknown field: {name}")
        if isinstance(node, ast.Num):
            return pd.Series(node.n, index=self.df.index)
        if isinstance(node, ast.Constant):
            return pd.Series(node.value, index=self.df.index)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            res = self._eval_node(node.operand)
            return -res
        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            raise ValueError(f"Unsupported binary op: {node.op}")
        if isinstance(node, ast.Call):
            return self._eval_call(node)
        raise ValueError(f"Unsupported expression node: {ast.dump(node)}")

    def _ensure_series(self, x):
        if isinstance(x, pd.Series):
            return x
        return pd.Series(x, index=self.df.index)

    def _series(self, name: str):
        return self.df[name]

    def _eval_call(self, node):
        import ast
        func_name = node.func.id if isinstance(node.func, ast.Name) else None
        if not func_name:
            raise ValueError("Only simple function calls are supported")
        raw_args = []
        for a in node.args:
            if isinstance(a, ast.Constant):
                raw_args.append(a.value)
            else:
                raw_args.append(self._eval_node(a))
        args = raw_args
        kwargs = {kw.arg: (kw.value.value if isinstance(kw.value, ast.Constant) else self._eval_node(kw.value))
                  for kw in node.keywords}

        if func_name.startswith("ts_"):
            return self._ts(func_name, args, kwargs)
        if func_name.startswith("cs_"):
            return self._cs(func_name, args, kwargs)
        raise ValueError(f"Unsupported function: {func_name}")

    def _ts(self, name, args, kwargs):
        x = args[0]

        x = self._ensure_series(x)
        tmp = f"__tmp_{id(x)}__"
        self.df[tmp] = x
        try:
            if name == "ts_mean":
                d = args[1]
                return self.df.groupby(self.symbol_col, group_keys=False)[tmp].transform(lambda s: s.rolling(int(d), min_periods=int(d)).mean())
            if name == "ts_std":
                d = args[1]
                return self.df.groupby(self.symbol_col, group_keys=False)[tmp].transform(lambda s: s.rolling(int(d), min_periods=int(d)).std())
            if name == "ts_sum":
                d = args[1]
                return self.df.groupby(self.symbol_col, group_keys=False)[tmp].transform(lambda s: s.rolling(int(d), min_periods=int(d)).sum())
            if name == "ts_max":
                d = args[1]
                return self.df.groupby(self.symbol_col, group_keys=False)[tmp].transform(lambda s: s.rolling(int(d), min_periods=int(d)).max())
            if name == "ts_min":
                d = args[1]
                return self.df.groupby(self.symbol_col, group_keys=False)[tmp].transform(lambda s: s.rolling(int(d), min_periods=int(d)).min())
            if name == "ts_corr":
                x2 = args[1]
                d = args[2]
                tmp_y = f"__tmp_y_{id(x2)}__"
                self.df[tmp_y] = x2
                try:
                    def _corr(g):
                        c1 = g[tmp]
                        c2 = g[tmp_y]
                        return c1.rolling(int(d), min_periods=int(d)).corr(c2)
                    return self.df.groupby(self.symbol_col, group_keys=False).apply(_corr, include_groups=False)
                finally:
                    if tmp_y in self.df.columns:
                        del self.df[tmp_y]
            if name == "ts_delta":
                d = args[1]
                return self.df.groupby(self.symbol_col, group_keys=False)[tmp].transform(lambda s: s - s.shift(int(d)))
            if name == "ts_delay":
                d = args[1]
                return self.df.groupby(self.symbol_col, group_keys=False)[tmp].transform(lambda s: s.shift(int(d)))
            if name == "ts_rank":
                d = args[1]
                return self.df.groupby(self.symbol_col, group_keys=False)[tmp].transform(lambda s: s.rolling(int(d), min_periods=int(d)).apply(lambda x: x.rank(pct=True).iloc[-1] if len(x) else np.nan, raw=False))
            if name == "ts_zscore":
                d = args[1]
                return self.df.groupby(self.symbol_col, group_keys=False)[tmp].transform(lambda s: (s - s.rolling(int(d), min_periods=int(d)).mean()) / (s.rolling(int(d), min_periods=int(d)).std() + 1e-9))
        finally:
            if tmp in self.df.columns:
                del self.df[tmp]
        raise ValueError(f"Unknown ts function: {name}")
        if name == "ts_rank":
            d = args[1]
            return self.df.groupby(self.symbol_col, group_keys=False)[x.name].transform(lambda s: s.rolling(int(d), min_periods=int(d)).apply(lambda x: x.rank(pct=True).iloc[-1] if len(x) else np.nan, raw=False))
        if name == "ts_zscore":
            d = args[1]
            return self.df.groupby(self.symbol_col, group_keys=False)[x.name].transform(lambda s: (s - s.rolling(int(d), min_periods=int(d)).mean()) / (s.rolling(int(d), min_periods=int(d)).std() + 1e-9))
        raise ValueError(f"Unknown ts function: {name}")

    def _cs(self, name, args, kwargs):
        x = args[0]
        x = self._ensure_series(x)
        tmp_name = f"__tmp_{id(x)}__"
        self.df[tmp_name] = x
        try:
            if name == "cs_rank":
                return self.df.groupby(self.date_col)[tmp_name].rank(pct=True)
            if name == "cs_zscore":
                return self.df.groupby(self.date_col)[tmp_name].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))
            if name == "cs_winsorize":
                limits = kwargs.get("limits", 0.05)
                lower = self.df.groupby(self.date_col)[tmp_name].transform(lambda s: s.quantile(limits))
                upper = self.df.groupby(self.date_col)[tmp_name].transform(lambda s: s.quantile(1 - limits))
                return x.clip(lower, upper)
        finally:
            del self.df[tmp_name]
        raise ValueError(f"Unknown cs function: {name}")


def eval_factor(df: pd.DataFrame, expr: str) -> pd.Series:
    """Evaluate a factor expression on a DataFrame and return a Series."""
    engine = Expr(df)
    return engine.eval(expr)

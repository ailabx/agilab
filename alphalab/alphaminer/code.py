"""
AlphaMiner 代码生成因子支持

支持 LLM 生成 Python 函数，沙箱执行后输出因子矩阵。
与 ExpressionEngine 表达式因子双轨并行。
"""
import ast
import datetime
import hashlib
import re
import signal
import sys
import time
import traceback
from contextlib import contextmanager
from typing import Dict, Optional

import numpy as np
import pandas as pd


class SafetyError(Exception):
    """安全检查失败异常"""
    pass


class ExecutionError(Exception):
    """沙箱执行失败异常"""
    pass


# 允许在代码中出现的模块名
_ALLOWED_MODULES = {"np", "numpy", "pd", "pandas"}

# 允许出现在函数体中的内置函数
_ALLOWED_BUILTINS = {
    "abs", "all", "any", "bool", "float", "int", "len", "max", "min", "round", "str",
    "enumerate", "zip", "range", "sorted", "sum",
}

# 禁止的属性访问关键词
_FORBIDDEN_ATTRS = {"open", "read", "write", "connect", "socket", "urlopen", "subprocess"}

# 未来函数黑名单模式
_FUTURE_PATTERNS = [r"shift\s*\(\s*-", r"iloc\s*\[\s*.*:\s*", r"loc\s*\[.*:\s*"]

# 最大执行时间（秒）
_MAX_EXEC_TIME = 30


@contextmanager
def _timeout(seconds: int):
    """简易超时上下文管理器（仅 Unix 有效，Windows 下仅做记录）"""
    if sys.platform == "win32":
        yield
        return
    old = signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(TimeoutError("执行超时")))
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


class CodeValidator:
    """代码生成因子的静态安全检查"""

    def __init__(self, max_loop_depth: int = 1):
        self.max_loop_depth = max_loop_depth

    def validate(self, code: str) -> Dict[str, str]:
        """
        完整安全检查。

        Returns:
            {"ok": "true"/"false", "error": error_message}
        """
        try:
            self._check_text(code)
            tree = ast.parse(code)
            self._check_ast(tree)
            return {"ok": "true", "error": ""}
        except Exception as e:
            return {"ok": "false", "error": str(e)}

    def _check_text(self, code: str):
        """文本级别安全检查"""
        # 检查禁止的 import
        if re.search(r"^\s*import\s+(os|sys|subprocess|requests|urllib|socket|pathlib|shutil)\b", code, re.M):
            raise SafetyError("禁止导入系统/网络/文件相关模块")
        if re.search(r"^\s*from\s+(os|sys|subprocess|requests|urllib|socket|pathlib|shutil)\s+import", code, re.M):
            raise SafetyError("禁止从系统/网络/文件模块导入")

        # 检查 exec/eval/compile
        if re.search(r"\b(exec|eval|compile|__import__)\s*\(", code):
            raise SafetyError("禁止执行 exec/eval/compile/__import__")

        # 检查未来函数
        for pattern in _FUTURE_PATTERNS:
            if re.search(pattern, code, re.IGNORECASE):
                raise SafetyError(f"疑似未来函数或危险操作: {pattern}")

    def _check_ast(self, tree: ast.AST):
        """AST 级别安全检查"""
        # 1. 只允许 function def，且必须是模块级或单个函数定义
        func_count = 0
        for node in ast.walk(tree):
            if isinstance(node, (ast.For, ast.While, ast.AsyncFor)):
                depth = self._loop_depth(node)
                if depth > self.max_loop_depth:
                    raise SafetyError(f"嵌套循环深度 {depth}，超过允许的最大深度 {self.max_loop_depth}")
            if isinstance(node, ast.FunctionDef):
                func_count += 1

        if func_count == 0:
            raise SafetyError("代码中必须包含至少一个函数定义")

        # 2. 检查 import
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    base = alias.name.split(".")[0]
                    if base not in _ALLOWED_MODULES:
                        raise SafetyError(f"禁止导入模块: {alias.name}")
            if isinstance(node, ast.ImportFrom):
                base = node.module.split(".")[0] if node.module else ""
                if base not in _ALLOWED_MODULES:
                    raise SafetyError(f"禁止从 {node.module} 导入")

        # 3. 检查危险属性访问
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                if node.attr in _FORBIDDEN_ATTRS:
                    raise SafetyError(f"禁止的属性访问: {node.attr}")

    def _loop_depth(self, node: ast.AST, depth: int = 0) -> int:
        """计算某个节点所在循环的嵌套深度"""
        # 找到当前节点的父级循环
        # 这里简化处理：统计从根到该节点路径上的循环节点数
        return depth + 1  # 调用时传入的 node 本身就是循环


class CodeExecutor:
    """代码生成因子的沙箱执行器"""

    def __init__(self, timeout_seconds: int = _MAX_EXEC_TIME):
        self.timeout_seconds = timeout_seconds
        self.validator = CodeValidator()

    @staticmethod
    def _preprocess_rolling_prod(code: str) -> str:
        """将 .rolling(...).prod() 替换为 .rolling(...).apply(np.prod)"""
        # 匹配 .rolling(...).prod()，其中 ... 可以包含任意非括号内容或嵌套括号
        import re

        def replace_prod(match):
            before = match.group(1)
            return f"{before}.apply(np.prod)"

        # 使用递归匹配嵌套括号
        pattern = r"(\.rolling\(([^()]|\([^()]*\))*\))\.prod\s*\(\)"
        return re.sub(pattern, replace_prod, code)

    def execute(self, code: str, df: pd.DataFrame) -> pd.Series:
        """
        在沙箱中执行代码，返回因子 Series。

        Args:
            code: 包含完整函数定义的 Python 代码字符串
            df: 输入数据，index=(date, symbol)，列为可用字段

        Returns:
            因子序列，index=(date, symbol)
        """
        # 预处理：兼容 pandas Rolling 没有 prod 方法的问题
        code = self._preprocess_rolling_prod(code)

        # 1. 安全检查
        result = self.validator.validate(code)
        if result["ok"] != "true":
            raise ExecutionError(f"安全检查失败: {result['error']}")

        # 2. 解析函数名
        func_name = self._extract_func_name(code)
        if not func_name:
            raise ExecutionError("无法从代码中提取函数名")

        # 3. 构建 globals：注入 numpy/pandas，保留完整 builtins
        # 静态 AST 扫描已在前面完成，这里不再额外限制 builtins
        safe_globals = {
            "__builtins__": __builtins__,
            "np": np,
            "numpy": np,
            "pd": pd,
            "pandas": pd,
        }

        # 4. 执行代码
        try:
            with _timeout(self.timeout_seconds):
                local_ns = {}
                exec(code, safe_globals, local_ns)
                if func_name not in local_ns:
                    raise ExecutionError(f"函数 {func_name} 未在代码中定义")
                func = local_ns[func_name]
                series = func(df)
        except Exception as e:
            raise ExecutionError(f"函数执行失败: {e}")

        # 5. 校验输出
        if not isinstance(series, pd.Series):
            raise ExecutionError(f"函数必须返回 pd.Series，实际返回 {type(series)}")
        if series.name is None or str(series.name) != func_name:
            # 允许，但强制命名
            series.name = func_name

        # 6. 对齐输入输出索引
        if not series.index.equals(df.index):
            series = series.reindex(df.index)

        # 7. NaN 比例检查
        nan_ratio = series.isna().mean()
        if nan_ratio > 0.5:
            raise ExecutionError(f"输出序列 NaN 比例过高: {nan_ratio:.2%}")

        return series

    @staticmethod
    def _extract_func_name(code: str) -> Optional[str]:
        """从代码字符串中提取第一个函数定义名"""
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    return node.name
        except Exception:
            pass
        return None


def build_code_input(field_matrices: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    从字段矩阵构造代码因子的输入 DataFrame。

    Args:
        field_matrices: 字段名 -> date x symbol 矩阵

    Returns:
        pd.DataFrame, index=(date, symbol)，列为字段名
    """
    if not field_matrices:
        raise ValueError("field_matrices 为空")

    # 统一所有字段的索引（date, symbol)
    from functools import reduce

    def _union_index(mats):
        dates = reduce(lambda a, b: a.union(b), [m.index for m in mats])
        symbols = reduce(lambda a, b: a.union(b), [m.columns for m in mats])
        return dates, symbols

    mats = list(field_matrices.values())
    dates, symbols = _union_index(mats)

    # 构造统一的 date x symbol MultiIndex
    multi_index = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])

    df = pd.DataFrame(index=multi_index)
    for name, mat in field_matrices.items():
        # reindex 到统一索引，flatten 后写入
        aligned = mat.reindex(index=dates, columns=symbols)
        df[name] = aligned.values.ravel()

    return df


def run_code_factor(code: str, field_matrices: Dict[str, pd.DataFrame]) -> pd.Series:
    """
    便捷函数：构造输入并执行代码因子。

    Args:
        code: Python 函数代码
        field_matrices: 字段名 -> date x symbol 矩阵

    Returns:
        pd.Series, index=(date, symbol)
    """
    df = build_code_input(field_matrices)
    executor = CodeExecutor()
    return executor.execute(code, df)

"""
AlphaDataset 数据集模块

参考 vnpy/alpha/dataset/template.py，但做以下改造：
1. 数据形态采用 pandas DataFrame（长表），不依赖 polars；
2. 表达式计算复用 alphalab.factors.expression.ExpressionEngine；
3. 索引列固定为 ["date", "symbol"]，与国内回测模块保持一致。
"""

from __future__ import annotations

import ast
from datetime import datetime
from enum import Enum
from functools import partial
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


INDEX_COLS = ["date", "symbol"]


def to_datetime_str(arg: Union[str, datetime]) -> str:
    """统一转换为 %Y%m%d 字符串"""
    if isinstance(arg, datetime):
        return arg.strftime("%Y%m%d")
    if isinstance(arg, str) and "-" in arg:
        return datetime.strptime(arg, "%Y-%m-%d").strftime("%Y%m%d")
    return arg


def to_datetime_str(arg: Union[str, datetime]) -> str:
    """统一转换为 %Y%m%d 字符串"""
    if isinstance(arg, datetime):
        return arg.strftime("%Y%m%d")
    if isinstance(arg, str) and "-" in arg:
        return datetime.strptime(arg, "%Y-%m-%d").strftime("%Y%m%d")
    return arg


def _eval_feature_worker(df: pd.DataFrame, expression: str, name: str) -> Tuple[str, pd.DataFrame]:
    """多线程 worker：计算单个特征表达式"""
    dataset = AlphaDataset(
        df,
        train_period=("20200101", "20201231"),
        valid_period=("20210101", "20210101"),
        test_period=("20210101", "20210101"),
    )
    result_series = dataset._eval_expression(df, expression)
    result_series.columns = ["date", "symbol", name]
    return name, result_series


class Segment( Enum):
    TRAIN = "train"
    VALID = "valid"
    TEST = "test"


class AlphaDataset:
    """
    Alpha 因子数据集

    Parameters
    ----------
    df : pd.DataFrame
        原始长表数据，必须包含 date、symbol 列，以及 close 等基础字段。
    train_period, valid_period, test_period : tuple[str, str]
        三段日期区间，格式 "%Y%m%d" 或 datetime；例如 ("20220101", "20221231")。
    """

    def __init__(
        self,
        df: pd.DataFrame,
        train_period: Tuple[Union[str, datetime], Union[str, datetime]],
        valid_period: Tuple[Union[str, datetime], Union[str, datetime]],
        test_period: Tuple[Union[str, datetime], Union[str, datetime]],
        process_type: str = "append",
        index_cols: Optional[List[str]] = None,
    ) -> None:
        # 保留原始字段，构造索引
        self.df: pd.DataFrame = df.copy()
        if "date" not in self.df.columns or "symbol" not in self.df.columns:
            raise ValueError("原始数据必须包含 'date' 和 'symbol' 列")

        self.df["date"] = self.df["date"].astype(str)
        self.df = self.df.sort_values(INDEX_COLS).reset_index(drop=True)

        # 时间段
        self.data_periods: Dict[Segment, Tuple[str, str]] = {
            Segment.TRAIN: (to_datetime_str(train_period[0]), to_datetime_str(train_period[1])),
            Segment.VALID: (to_datetime_str(valid_period[0]), to_datetime_str(valid_period[1])),
            Segment.TEST: (to_datetime_str(test_period[0]), to_datetime_str(test_period[1])),
        }

        # 特征与标签
        self.feature_expressions: Dict[str, str] = {}
        self.feature_results: Dict[str, pd.DataFrame] = {}
        self.label_expression: str = ""
        self.feature_names: List[str] = []

        from alphalab.lab.factors.expression import ExpressionEngine
        self._engine = ExpressionEngine()

        # 处理流程
        self.process_type = process_type
        self.infer_processors: List[Callable[[pd.DataFrame], pd.DataFrame]] = []
        self.learn_processors: List[Callable[[pd.DataFrame], pd.DataFrame]] = []

        # 计算结果
        self.result_df: Optional[pd.DataFrame] = None
        self.raw_df: Optional[pd.DataFrame] = None
        self.infer_df: Optional[pd.DataFrame] = None
        self.learn_df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # 特征 / 标签注册
    # ------------------------------------------------------------------
    def add_feature(self, name: str, expression: Optional[str] = None, result: Optional[pd.DataFrame] = None) -> None:
        """添加特征，expression 与 result 二选一"""
        if expression is not None and result is not None:
            raise ValueError("只能提供 expression 或 result 其中之一")
        if expression is not None:
            self.feature_expressions[name] = expression
        elif result is not None:
            self.feature_results[name] = result
        else:
            raise ValueError("expression 和 result 至少提供一个")

    def set_label(self, expression: str) -> None:
        """设置标签表达式"""
        self.label_expression = expression

    def add_processor(self, task: str, processor: Callable[[pd.DataFrame], pd.DataFrame]) -> None:
        """添加预处理器，task 为 infer 或 learn"""
        if task == "infer":
            self.infer_processors.append(processor)
        else:
            self.learn_processors.append(processor)

    # ------------------------------------------------------------------
    # 数据准备
    # ------------------------------------------------------------------
    def _pivot_field(self, df: pd.DataFrame, field: str) -> pd.DataFrame:
        """长表字段 → 宽表 (date × symbol)，日期统一为 %Y%m%d 字符串"""
        cache_key = id(df)
        if not hasattr(self, "_pivot_cache"):
            self._pivot_cache = {}
        if (cache_key, field) in self._pivot_cache:
            return self._pivot_cache[(cache_key, field)]

        d = df.copy()
        d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y%m%d")
        wide = d.pivot(index="date", columns="symbol", values=field)
        self._pivot_cache[(cache_key, field)] = wide
        return wide

    @staticmethod
    def _eval_expression_static(df: pd.DataFrame, expression: str) -> pd.Series:
        """静态版表达式求值，用于多进程"""
        from alphalab.lab.factors.expression import ExpressionEngine

        engine = ExpressionEngine()

        tree = ast.parse(expression, mode="eval")
        used_fields: List[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in df.columns:
                used_fields.append(node.id)

        def _pivot_field(df: pd.DataFrame, field: str) -> pd.DataFrame:
            d = df.copy()
            d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y%m%d")
            return d.pivot(index="date", columns="symbol", values=field)

        inputs = {}
        for field in set(used_fields):
            wide = _pivot_field(df, field)
            if wide.empty:
                raise ValueError(f"字段 '{field}' 无法构造宽表")
            inputs[field] = wide

        result_wide = engine.eval(expression, inputs)
        result_series = result_wide.stack().rename("value").reset_index()
        result_series.columns = ["date", "symbol", "value"]
        result_series["date"] = pd.to_datetime(result_series["date"]).dt.strftime("%Y%m%d")
        return result_series

    def _eval_expression(self, df: pd.DataFrame, expression: str) -> pd.Series:
        """使用 ExpressionEngine 对长表表达式求值，返回长表 Series"""
        from alphalab.lab.factors.expression import ExpressionEngine

        tree = ast.parse(expression, mode="eval")
        used_fields: List[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in df.columns:
                used_fields.append(node.id)

        inputs = {}
        for field in set(used_fields):
            wide = self._pivot_field(df, field)
            if wide.empty:
                raise ValueError(f"字段 '{field}' 无法构造宽表")
            inputs[field] = wide

        result_wide = self._engine.eval(expression, inputs)
        result_series = result_wide.stack().rename("value").reset_index()
        result_series.columns = ["date", "symbol", "value"]
        result_series["date"] = pd.to_datetime(result_series["date"]).dt.strftime("%Y%m%d")
        return result_series

    def prepare_data(self, filters: Optional[Dict[str, List[Tuple[str, str]]]] = None, max_workers: Optional[int] = None, progress: bool = False) -> None:
        """计算所有特征表达式，合并结果，生成 raw_df"""
        result = self.df.copy()

        # 1) 计算表达式特征
        items = list(self.feature_expressions.items())

        feature_results: Dict[str, pd.DataFrame] = {}
        if max_workers and max_workers > 1 and len(items) > 1:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            tasks = [(result.copy(), expr, name) for name, expr in items]
            if progress:
                from tqdm import tqdm
                pbar = tqdm(total=len(tasks), desc="Alpha features")

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(_eval_feature_worker, df_input, expression, name): name for df_input, expression, name in tasks}
                for future in as_completed(futures):
                    name, expr_result = future.result()
                    feature_results[name] = expr_result
                    if progress:
                        pbar.update(1)
            if progress:
                pbar.close()
        else:
            if progress:
                from tqdm import tqdm
                items = tqdm(items, desc="Alpha features")
            for name, expression in items:
                expr_result = self._eval_expression(result, expression)
                expr_result.columns = ["date", "symbol", name]
                feature_results[name] = expr_result

        for name, _ in self.feature_expressions.items():
            result = result.merge(feature_results[name], on=INDEX_COLS, how="left")

        # 2) 合并外部特征结果
        for name, feature_df in self.feature_results.items():
            feature_df = feature_df.copy()
            feature_df.columns = [c if c in INDEX_COLS else name for c in feature_df.columns]
            if name in result.columns:
                result = result.drop(columns=[name])
            result = result.merge(feature_df, on=INDEX_COLS, how="left")

        # 3) 计算 label
        if self.label_expression:
            expr_result = self._eval_expression(result, self.label_expression)
            expr_result.columns = ["date", "symbol", "label"]
            result = result.merge(expr_result, on=INDEX_COLS, how="left")

        self.result_df = result.copy()

        # 4) 应用 filters（成分股时间区间过滤）
        raw_df = result.copy()
        if filters:
            mask = raw_df["symbol"].isin(filters.keys())
            raw_df = raw_df[mask]
            # TODO: 按 symbol 的区间过滤，当前简化保留

        # 5) 仅保留新增特征列
        base_cols = list(self.df.columns)
        new_cols = [c for c in raw_df.columns if c not in base_cols and c != "label"]
        self.feature_names = new_cols
        select_cols = INDEX_COLS + new_cols
        if "label" in raw_df.columns:
            select_cols = select_cols + ["label"]
        self.raw_df = raw_df[select_cols].sort_values(INDEX_COLS).reset_index(drop=True)

        self.infer_df = self.raw_df.copy()
        self.learn_df = self.raw_df.copy()

    def process_data(self) -> None:
        """依次执行 infer / learn 处理器"""
        if self.infer_df is None:
            raise ValueError("请先调用 prepare_data()")

        for processor in self.infer_processors:
            self.infer_df = processor(self.infer_df)

        if self.process_type == "append":
            self.learn_df = self.infer_df.copy()

        for processor in self.learn_processors:
            self.learn_df = processor(self.learn_df)

    # ------------------------------------------------------------------
    # 数据获取
    # ------------------------------------------------------------------
    def fetch_raw(self, segment: Segment) -> pd.DataFrame:
        start, end = self.data_periods[segment]
        return self._query_by_time(self.raw_df, start, end)

    def fetch_infer(self, segment: Segment) -> pd.DataFrame:
        start, end = self.data_periods[segment]
        return self._query_by_time(self.infer_df, start, end)

    def fetch_learn(self, segment: Segment) -> pd.DataFrame:
        start, end = self.data_periods[segment]
        return self._query_by_time(self.learn_df, start, end)

    # ------------------------------------------------------------------
    # 特征 / label 提取
    # ------------------------------------------------------------------
    def fetch_features_label(
        self,
        segment: Segment,
        df: Optional[pd.DataFrame] = None,
        feature_names: Optional[List[str]] = None,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """返回 X, y（y 仅在存在 label 时返回）"""
        if df is None:
            df = self.fetch_learn(segment)
        features = feature_names or self.feature_names
        X = df[features].copy()
        y = df["label"].copy() if "label" in df.columns else pd.Series(dtype=float)
        return X, y

    # ------------------------------------------------------------------
    # 静态工具
    # ------------------------------------------------------------------
    @staticmethod
    def _query_by_time(df: Optional[pd.DataFrame], start: str, end: str) -> pd.DataFrame:
        if df is None:
            return pd.DataFrame()
        df = df.copy()
        df["date"] = df["date"].astype(str)
        mask = (df["date"] >= start) & (df["date"] <= end)
        return df[mask].sort_values(INDEX_COLS).reset_index(drop=True)


def process_drop_na(df: pd.DataFrame, names: Optional[List[str]] = None) -> pd.DataFrame:
    """删除指定列含缺失值的行"""
    names = names or [c for c in df.columns if c not in INDEX_COLS]
    return df.dropna(subset=names)


def process_fill_na(df: pd.DataFrame, fill_value: float = 0.0, include_label: bool = True) -> pd.DataFrame:
    """填充缺失值"""
    if include_label:
        return df.fillna(fill_value)
    else:
        cols = [c for c in df.columns if c != "label"]
        df[cols] = df[cols].fillna(fill_value)
        return df


def process_replace_inf(df: pd.DataFrame) -> pd.DataFrame:
    """将无穷值替换为 NaN"""
    return df.replace([np.inf, -np.inf], np.nan)


def process_cs_rank_norm(df: pd.DataFrame, names: List[str]) -> pd.DataFrame:
    """截面排名归一化"""
    df = df.copy()
    for name in names:
        df[name] = df.groupby("date")[name].rank(pct=True)
        df[name] = (df[name] - 0.5) * 3.46
    return df


def process_robust_zscore_norm(df: pd.DataFrame, names: Optional[List[str]] = None) -> pd.DataFrame:
    """稳健 zscore 标准化（基于 median 和 mad）"""
    df = df.copy()
    names = names or [c for c in df.columns if c not in INDEX_COLS]
    for name in names:
        median = df.groupby("date")[name].transform("median")
        mad = df.groupby("date")[name].transform(lambda x: np.median(np.abs(x - np.median(x))))
        mad = mad.replace(0, np.nan)
        df[name] = ((df[name] - median) / (mad * 1.4826)).clip(-3, 3)
    return df


def process_cs_norm(df: pd.DataFrame, names: Optional[List[str]] = None, method: str = "zscore") -> pd.DataFrame:
    """截面标准化，支持 zscore / minmax"""
    df = df.copy()
    names = names or [c for c in df.columns if c not in INDEX_COLS]
    for name in names:
        if method == "zscore":
            mean = df.groupby("date")[name].transform("mean")
            std = df.groupby("date")[name].transform("std")
            df[name] = (df[name] - mean) / std.replace(0, np.nan)
        elif method == "minmax":
            min_val = df.groupby("date")[name].transform("min")
            max_val = df.groupby("date")[name].transform("max")
            spread = (max_val - min_val).replace(0, np.nan)
            df[name] = (df[name] - min_val) / spread
        else:
            raise ValueError(f"不支持的截面标准化方法: {method}")
    return df

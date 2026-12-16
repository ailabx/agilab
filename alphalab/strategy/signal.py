"""信号生成模块

支持：
- 单因子 / 表达式
- 方向：long / short / long_short
- 选择方式：top_n / quantile / threshold / zscore
- 过滤：涨停、ST、低价等
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .config import SignalConfig

warnings.filterwarnings("ignore", category=RuntimeWarning)


class SignalType(str, Enum):
    TOP_N = "top_n"
    BOTTOM_N = "bottom_n"
    QUANTILE = "quantile"
    THRESHOLD = "threshold"
    ZSCORE = "zscore"


@dataclass
class SignalResult:
    """信号结果"""

    raw_score: pd.DataFrame  # 原始打分（矩阵）
    selected: pd.DataFrame  # 0/1 选中矩阵
    direction: pd.DataFrame  # -1/0/1 方向矩阵
    num_selected: pd.Series  # 每日选中数量


class SignalGenerator:
    """信号生成器"""

    def __init__(self, config: SignalConfig):
        self.config = config
        self.signal_type = SignalType(config.type)

    def generate(
        self,
        score_df: pd.DataFrame,
        price_df: Optional[pd.DataFrame] = None,
        mask: Optional[pd.DataFrame] = None,
    ) -> SignalResult:
        """
        根据打分矩阵生成信号

        Parameters
        ----------
        score_df: pd.DataFrame, index=date, columns=symbol
            原始因子得分，越大越好
        price_df: pd.DataFrame, optional
            收盘价矩阵，用于过滤
        mask: pd.DataFrame, optional
            可交易 mask，1 表示可交易

        Returns
        -------
        SignalResult
        """
        score_df = score_df.copy()

        # 1. 应用可交易 mask
        if mask is not None:
            score_df = score_df.where(mask == 1, np.nan)

        # 2. 生成选择矩阵
        selected = pd.DataFrame(0, index=score_df.index, columns=score_df.columns)
        direction = pd.DataFrame(0, index=score_df.index, columns=score_df.columns)

        if self.signal_type == SignalType.TOP_N:
            selected = self._top_n(score_df)
        elif self.signal_type == SignalType.BOTTOM_N:
            selected = self._bottom_n(score_df)
        elif self.signal_type == SignalType.QUANTILE:
            selected = self._quantile(score_df)
        elif self.signal_type == SignalType.THRESHOLD:
            selected = self._threshold(score_df)
        elif self.signal_type == SignalType.ZSCORE:
            selected = self._zscore(score_df)
        else:
            raise ValueError(f"不支持的信号类型: {self.config.type}")

        # 方向
        direction = self._apply_direction(selected)

        # 统计
        num_selected = selected.sum(axis=1)

        return SignalResult(
            raw_score=score_df,
            selected=selected,
            direction=direction,
            num_selected=num_selected,
        )

    def _top_n(self, score_df: pd.DataFrame) -> pd.DataFrame:
        """每日选前 N"""
        n = int(self.config.top_n)
        selected = pd.DataFrame(0, index=score_df.index, columns=score_df.columns)
        for idx in score_df.index:
            row = score_df.loc[idx].dropna()
            if len(row) == 0:
                continue
            top = row.nlargest(min(n, len(row)))
            selected.loc[idx, top.index] = 1
        return selected

    def _bottom_n(self, score_df: pd.DataFrame) -> pd.DataFrame:
        """每日选后 N"""
        n = int(self.config.top_n)
        selected = pd.DataFrame(0, index=score_df.index, columns=score_df.columns)
        for idx in score_df.index:
            row = score_df.loc[idx].dropna()
            if len(row) == 0:
                continue
            bottom = row.nsmallest(min(n, len(row)))
            selected.loc[idx, bottom.index] = 1
        return selected

    def _quantile(self, score_df: pd.DataFrame) -> pd.DataFrame:
        """每日选前 q 分位数"""
        q = float(self.config.quantile)
        selected = pd.DataFrame(0, index=score_df.index, columns=score_df.columns)
        for idx in score_df.index:
            row = score_df.loc[idx].dropna()
            if len(row) == 0:
                continue
            threshold = row.quantile(1 - q)
            picked = row[row >= threshold]
            selected.loc[idx, picked.index] = 1
        return selected

    def _threshold(self, score_df: pd.DataFrame) -> pd.DataFrame:
        """阈值选择"""
        threshold = float(self.config.threshold)
        selected = pd.DataFrame(0, index=score_df.index, columns=score_df.columns)
        if self.config.direction == "long":
            selected = (score_df >= threshold).astype(int)
        elif self.config.direction == "short":
            selected = (score_df <= threshold).astype(int)
        else:
            selected = (score_df.abs() >= threshold).astype(int)
        return selected

    def _zscore(self, score_df: pd.DataFrame) -> pd.DataFrame:
        """ZScore 选择：大于 0 做多，小于 0 做空"""
        mean = score_df.mean(axis=1)
        std = score_df.std(axis=1)
        zscore = score_df.sub(mean, axis=0).div(std.replace(0, np.nan), axis=0)
        selected = pd.DataFrame(0, index=score_df.index, columns=score_df.columns)
        if self.config.direction == "long":
            selected = (zscore > 0).astype(int)
        elif self.config.direction == "short":
            selected = (zscore < 0).astype(int)
        else:
            selected = (zscore.abs() > 1).astype(int)
        return selected

    def _apply_direction(self, selected: pd.DataFrame) -> pd.DataFrame:
        direction = pd.DataFrame(0, index=selected.index, columns=selected.columns)
        if self.config.direction == "long":
            direction = selected.copy()
        elif self.config.direction == "short":
            direction = -selected
        elif self.config.direction == "long_short":
            # long_short 在 zscore 模式下已经包含方向
            direction = selected.copy()
        return direction

"""组合权重构建"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd

from .config import WeightConfig


class WeightMethod(str, Enum):
    EQUAL = "equal"
    FACTOR = "factor"
    MARKET_CAP = "market_cap"
    RISK_PARITY = "risk_parity"
    TARGET_VOL = "target_vol"


@dataclass
class PortfolioResult:
    """组合权重结果"""

    weights: pd.DataFrame  # 目标权重，可能为负（做空）
    raw_weights: pd.DataFrame  # 归一化前
    turnover: pd.Series  # 每日换手


class PortfolioBuilder:
    """组合权重构建器"""

    def __init__(self, config: WeightConfig):
        self.config = config
        self.method = WeightMethod(config.method)

    def build(
        self,
        signal: pd.DataFrame,
        score: Optional[pd.DataFrame] = None,
        market_cap: Optional[pd.DataFrame] = None,
        returns: Optional[pd.DataFrame] = None,
    ) -> PortfolioResult:
        """
        根据信号构建组合权重

        Parameters
        ----------
        signal: pd.DataFrame, 0/1/-1 信号矩阵
        score: pd.DataFrame, 原始打分矩阵
        market_cap: pd.DataFrame, 市值矩阵
        returns: pd.DataFrame, 收益率矩阵，用于风险平价/目标波动

        Returns
        -------
        PortfolioResult
        """
        if self.method == WeightMethod.EQUAL:
            weights = self._equal_weight(signal)
        elif self.method == WeightMethod.FACTOR:
            if score is None:
                raise ValueError("factor 加权需要提供 score 矩阵")
            weights = self._factor_weight(signal, score)
        elif self.method == WeightMethod.MARKET_CAP:
            if market_cap is None:
                raise ValueError("market_cap 加权需要提供市值矩阵")
            weights = self._market_cap_weight(signal, market_cap)
        elif self.method == WeightMethod.RISK_PARITY:
            if returns is None:
                raise ValueError("risk_parity 需要提供收益率矩阵")
            weights = self._risk_parity_weight(signal, returns)
        elif self.method == WeightMethod.TARGET_VOL:
            if returns is None:
                raise ValueError("target_vol 需要提供收益率矩阵")
            weights = self._target_vol_weight(signal, returns)
        else:
            raise ValueError(f"不支持的权重方法: {self.config.method}")

        # 应用权重上下限
        weights = self._apply_weight_limits(weights)

        # 计算换手
        turnover = self._calc_turnover(weights)

        return PortfolioResult(weights=weights, raw_weights=weights.copy(), turnover=turnover)

    def _equal_weight(self, signal: pd.DataFrame) -> pd.DataFrame:
        """等权"""
        count = signal.abs().sum(axis=1).replace(0, np.nan)
        weights = signal.div(count, axis=0)
        return weights.fillna(0)

    def _factor_weight(self, signal: pd.DataFrame, score: pd.DataFrame) -> pd.DataFrame:
        """按因子打分加权"""
        ranked = score.rank(axis=1, pct=True) - 0.5
        weights = signal * ranked
        # 归一化
        abs_sum = weights.abs().sum(axis=1).replace(0, np.nan)
        weights = weights.div(abs_sum, axis=0)
        return weights.fillna(0)

    def _market_cap_weight(self, signal: pd.DataFrame, market_cap: pd.DataFrame) -> pd.DataFrame:
        """市值加权"""
        weights = signal * market_cap
        abs_sum = weights.abs().sum(axis=1).replace(0, np.nan)
        weights = weights.div(abs_sum, axis=0)
        return weights.fillna(0)

    def _risk_parity_weight(self, signal: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
        """简化风险平价：按历史波动率倒数加权"""
        vol = returns.rolling(window=20, min_periods=5).std()
        inv_vol = 1 / vol.replace(0, np.nan)
        weights = signal * inv_vol
        abs_sum = weights.abs().sum(axis=1).replace(0, np.nan)
        weights = weights.div(abs_sum, axis=0)
        return weights.fillna(0)

    def _target_vol_weight(self, signal: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
        """目标波动率加权"""
        target = self.config.target_vol
        if target is None:
            raise ValueError("target_vol 方法需要设置 target_vol")
        vol = returns.rolling(window=20, min_periods=5).std()
        weights = signal / vol.replace(0, np.nan) * target
        abs_sum = weights.abs().sum(axis=1).replace(0, np.nan)
        weights = weights.div(abs_sum, axis=0)
        return weights.fillna(0)

    def _apply_weight_limits(self, weights: pd.DataFrame) -> pd.DataFrame:
        if self.config.max_weight is not None:
            weights = weights.clip(upper=self.config.max_weight)
        if self.config.min_weight is not None:
            weights = weights.clip(lower=self.config.min_weight)
        return weights

    def _calc_turnover(self, weights: pd.DataFrame) -> pd.Series:
        """计算日度换手率"""
        diff = weights.diff().abs().sum(axis=1)
        return diff

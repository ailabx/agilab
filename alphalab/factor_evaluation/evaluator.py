"""
因子评估模块

核心指标：
- IC / RankIC 均值、标准差、IR
- IC 序列、累计 IC
- 分组收益（按因子分位数分组后的下一期平均收益）
- 换手率 / 自相关性
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


class FactorEvaluator:
    """单因子评估器"""

    def __init__(self, factor_matrix: pd.DataFrame, forward_return: pd.DataFrame, periods: int = 1):
        """
        Parameters
        ----------
        factor_matrix: pd.DataFrame, index=date, columns=symbol
            因子值矩阵（已对齐到 t 日）
        forward_return: pd.DataFrame, index=date, columns=symbol
            t+1 到 t+periods 的累计收益率，必须与 factor_matrix 对齐
        periods: int
            预测周期，默认 1 日
        """
        self.factor = factor_matrix
        self.forward = forward_return
        self.periods = periods

    def evaluate(self, quantiles: int = 10) -> "EvaluationResult":
        """执行评估"""
        # 对齐
        common_idx = self.factor.index.intersection(self.forward.index)
        common_cols = self.factor.columns.intersection(self.forward.columns)
        f = self.factor.loc[common_idx, common_cols]
        r = self.forward.loc[common_idx, common_cols]

        # 每日 IC
        ic = _daily_ic(f, r)
        rank_ic = _daily_rank_ic(f, r)

        # 分组收益
        group_returns = _quantile_returns(f, r, quantiles=quantiles)

        # 换手率：因子值截面排名的日变化
        turnover = _factor_turnover(f)

        # 自相关
        autocorr = _factor_autocorr(f)

        return EvaluationResult(
            ic_mean=ic.mean(),
            ic_std=ic.std(),
            ir=ic.mean() / ic.std() if ic.std() != 0 else 0.0,
            rank_ic_mean=rank_ic.mean(),
            rank_ic_std=rank_ic.std(),
            rank_ir=rank_ic.mean() / rank_ic.std() if rank_ic.std() != 0 else 0.0,
            ic_series=ic.tolist(),
            rank_ic_series=rank_ic.tolist(),
            dates=[d.strftime("%Y-%m-%d") for d in ic.index],
            quantile_returns=group_returns,
            turnover_mean=turnover.mean(),
            autocorr_mean=autocorr.mean(),
        )


@dataclass
class EvaluationResult:
    """评估结果"""

    ic_mean: float
    ic_std: float
    ir: float
    rank_ic_mean: float
    rank_ic_std: float
    rank_ir: float
    ic_series: List[float] = field(default_factory=list)
    rank_ic_series: List[float] = field(default_factory=list)
    dates: List[str] = field(default_factory=list)
    quantile_returns: Dict[str, List[float]] = field(default_factory=dict)
    turnover_mean: float = 0.0
    autocorr_mean: float = 0.0

    def summary(self) -> Dict[str, float]:
        return {
            "ic_mean": self.ic_mean,
            "ic_std": self.ic_std,
            "ir": self.ir,
            "rank_ic_mean": self.rank_ic_mean,
            "rank_ic_std": self.rank_ic_std,
            "rank_ir": self.rank_ir,
            "turnover_mean": self.turnover_mean,
            "autocorr_mean": self.autocorr_mean,
        }


def _daily_ic(factor: pd.DataFrame, forward_return: pd.DataFrame) -> pd.Series:
    """每日 Pearson IC"""
    aligned = factor.align(forward_return, join="inner", axis=0)
    f = aligned[0]
    r = aligned[1]
    mask = f.notna() & r.notna()
    ics = []
    for date in f.index:
        fv = f.loc[date][mask.loc[date]].values
        rv = r.loc[date][mask.loc[date]].values
        if len(fv) < 5:
            ics.append(np.nan)
            continue
        corr = np.corrcoef(fv, rv)[0, 1]
        ics.append(corr)
    return pd.Series(ics, index=f.index)


def _daily_rank_ic(factor: pd.DataFrame, forward_return: pd.DataFrame) -> pd.Series:
    """每日 Spearman Rank IC"""
    aligned = factor.align(forward_return, join="inner", axis=0)
    f = aligned[0]
    r = aligned[1]
    mask = f.notna() & r.notna()
    ics = []
    for date in f.index:
        fv = f.loc[date][mask.loc[date]]
        rv = r.loc[date][mask.loc[date]]
        if len(fv) < 5:
            ics.append(np.nan)
            continue
        ics.append(fv.corr(rv, method="spearman"))
    return pd.Series(ics, index=f.index)


def _quantile_returns(factor: pd.DataFrame, forward_return: pd.DataFrame, quantiles: int = 10) -> Dict[str, List[float]]:
    """按因子分位数分组后的平均 forward_return"""
    result = {}
    result["dates"] = [d.strftime("%Y-%m-%d") for d in factor.index]
    for q in range(1, quantiles + 1):
        result[str(q)] = []
    for date in factor.index:
        if date not in forward_return.index:
            continue
        f_row = factor.loc[date]
        r_row = forward_return.loc[date]
        mask = f_row.notna() & r_row.notna()
        f_valid = f_row[mask]
        r_valid = r_row[mask]
        if len(f_valid) < quantiles:
            for q in range(1, quantiles + 1):
                result[str(q)].append(np.nan)
            continue
        try:
            labels = pd.qcut(f_valid, q=quantiles, labels=False, duplicates="drop")
        except Exception:
            for q in range(1, quantiles + 1):
                result[str(q)].append(np.nan)
            continue
        for q in range(quantiles):
            group_rets = r_valid[labels == q]
            result[str(q + 1)].append(group_rets.mean() if len(group_rets) > 0 else np.nan)
    return result


def _factor_turnover(factor: pd.DataFrame) -> pd.Series:
    """因子截面排名的日变化率（近似换手）"""
    rank = factor.rank(axis=1, pct=True, na_option="keep")
    turnover = rank.diff().abs().mean(axis=1) * 2
    return turnover


def _factor_autocorr(factor: pd.DataFrame, lag: int = 1) -> pd.Series:
    """因子值滞后一期自相关系数"""
    autocorrs = []
    for date in factor.index[lag:]:
        prev = factor.shift(lag).loc[date]
        curr = factor.loc[date]
        mask = prev.notna() & curr.notna()
        if mask.sum() < 5:
            autocorrs.append(np.nan)
            continue
        autocorrs.append(curr[mask].corr(prev[mask]))
    return pd.Series(autocorrs, index=factor.index[lag:])

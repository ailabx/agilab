"""
进化方向 (EvolutionDirection) + 方向选择器 (DirectionSelector)

每个方向有自己的变异策略、prompt 模板、验收标准。
DirectionSelector 用 UCB (Upper Confidence Bound) 学习哪个方向产出好因子的概率高。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np


class EvolutionDirection(Enum):
    """进化方向"""
    IC_ENHANCEMENT = "ic_enhancement"
    ICIR_STABILITY = "icir_stability"
    DECORRELATION = "decorrelation"
    TURNOVER_REDUCTION = "turnover_reduction"
    NOVELTY = "novelty"
    COMPLEXITY_CONTROL = "complexity_control"
    REGIME_ADAPTIVE = "regime_adaptive"

    @property
    def guidance_text(self) -> str:
        texts = {
            EvolutionDirection.IC_ENHANCEMENT:
                "目标：提高因子 Rank IC 的绝对值。"
                "策略：加强信号强度，考虑增加截面区分度，"
                "例如用 cs_rank 包装裸因子，或增大信号斜率。",
            EvolutionDirection.ICIR_STABILITY:
                "目标：提高 IC 的稳定性（ICIR）。"
                "策略：平滑信号，降低噪音，"
                "例如用 ts_ema 或 ts_decay_linear 替代 ts_mean，"
                "或加入波动率归一化。",
            EvolutionDirection.DECORRELATION:
                "目标：降低与已有因子的相关性。"
                "策略：引入新的信息维度或非线性变换，"
                "例如用 ts_corr 引入跨字段交互，或用 ts_residual 去趋势。",
            EvolutionDirection.TURNOVER_REDUCTION:
                "目标：降低持仓换手率。"
                "策略：增加信号平滑度，延长有效窗口，"
                "例如将 5 日窗口扩展为 10-20 日，"
                "或用 ts_ema 替代原始信号。",
            EvolutionDirection.NOVELTY:
                "目标：探索新的算子组合和字段交互。"
                "策略：尝试不常用的算子（ts_skew/ts_kurt/ts_argmax/ts_slope），"
                "或组合从未搭配过的字段。",
            EvolutionDirection.COMPLEXITY_CONTROL:
                "目标：简化过于复杂的因子。"
                "策略：减少嵌套层级，去掉冗余的截面变换，"
                "保留核心信号。",
            EvolutionDirection.REGIME_ADAPTIVE:
                "目标：适配特定市场状态。"
                "策略：引入条件逻辑（if/where），"
                "在不同波动率/趋势状态下激活不同信号。",
        }
        return texts.get(self, "")

    @property
    def parent_selection_bias(self) -> str:
        """父代选择偏好"""
        biases = {
            EvolutionDirection.IC_ENHANCEMENT: "high_ic",
            EvolutionDirection.ICIR_STABILITY: "high_icir",
            EvolutionDirection.DECORRELATION: "mid_corr",
            EvolutionDirection.TURNOVER_REDUCTION: "high_turnover",
            EvolutionDirection.NOVELTY: "diverse",
            EvolutionDirection.COMPLEXITY_CONTROL: "high_complexity",
            EvolutionDirection.REGIME_ADAPTIVE: "diverse",
        }
        return biases.get(self, "diverse")

    @property
    def success_delta(self) -> float:
        """成功阈值：子代比父代提升多少算成功"""
        deltas = {
            EvolutionDirection.IC_ENHANCEMENT: 0.005,
            EvolutionDirection.ICIR_STABILITY: 0.05,
            EvolutionDirection.DECORRELATION: -0.05,
            EvolutionDirection.TURNOVER_REDUCTION: -0.05,
            EvolutionDirection.NOVELTY: 0.0,  # 只要能入池就算成功
            EvolutionDirection.COMPLEXITY_CONTROL: 0.0,
            EvolutionDirection.REGIME_ADAPTIVE: 0.0,
        }
        return deltas.get(self, 0.0)


# ---------------------------------------------------------------------------
# 方向统计
# ---------------------------------------------------------------------------

@dataclass
class DirectionStats:
    """单个方向的进化统计"""
    attempts: int = 0
    hits: int = 0                # 子代入池或 fitness 提升的次数
    total_fitness_gain: float = 0.0
    best_fitness: float = -999.0
    recent_results: List[bool] = field(default_factory=list)  # 最近 20 次结果

    @property
    def hit_rate(self) -> float:
        return self.hits / max(self.attempts, 1)

    @property
    def mean_fitness_gain(self) -> float:
        return self.total_fitness_gain / max(self.hits, 1)

    @property
    def recent_hit_rate(self) -> float:
        if not self.recent_results:
            return 0.0
        return sum(self.recent_results) / len(self.recent_results)

    def record(self, success: bool, fitness_gain: float):
        self.attempts += 1
        if success:
            self.hits += 1
            self.total_fitness_gain += max(0, fitness_gain)
        self.recent_results.append(success)
        if len(self.recent_results) > 20:
            self.recent_results = self.recent_results[-20:]


# ---------------------------------------------------------------------------
# 方向选择器 (UCB)
# ---------------------------------------------------------------------------

class DirectionSelector:
    """
    Multi-Armed Bandit 方向选择器。

    用 UCB1 公式平衡探索和利用：
        score = exploitation + c * sqrt(2 * ln(N_total) / n_i)

    exploitation = recent_hit_rate * (1 + mean_fitness_gain)
    """

    def __init__(
        self,
        directions: Optional[List[EvolutionDirection]] = None,
        exploration_constant: float = 1.0,
        initial_weights: Optional[Dict[EvolutionDirection, float]] = None,
    ):
        self.directions = directions or list(EvolutionDirection)
        self.c = exploration_constant
        self.stats: Dict[EvolutionDirection, DirectionStats] = {
            d: DirectionStats() for d in self.directions
        }
        self._total_attempts = 0

        # 初始权重（用于前几轮 bias）
        self._initial_weights = initial_weights or {}

    def select(self) -> EvolutionDirection:
        """选择一个进化方向"""
        # 前 N 轮用初始权重轮转
        if self._total_attempts < len(self.directions):
            # 前几轮每个方向至少出现一次
            for d in self.directions:
                if self.stats[d].attempts == 0:
                    return d

        # UCB 选择
        scores = {}
        for d in self.directions:
            s = self.stats[d]
            if s.attempts == 0:
                # 从未尝试的方向给最高探索分
                scores[d] = 999.0
                continue

            # 利用项：近期命中率 * (1 + 平均 fitness gain)
            exploitation = s.recent_hit_rate * (1 + max(0, s.mean_fitness_gain))

            # 探索项：UCB
            exploration = self.c * math.sqrt(
                2 * math.log(max(self._total_attempts, 1)) / s.attempts
            )

            # 初始权重 bonus（前 20 轮衰减）
            initial_bonus = 0.0
            if self._total_attempts < 20 and d in self._initial_weights:
                initial_bonus = self._initial_weights[d] * (1 - self._total_attempts / 20)

            scores[d] = exploitation + exploration + initial_bonus

        # 按分数排序，取最高的
        best = max(scores, key=scores.get)
        return best

    def update(self, direction: EvolutionDirection, success: bool, fitness_gain: float):
        """记录方向效果"""
        self.stats[direction].record(success, fitness_gain)
        self._total_attempts += 1

    def summary(self) -> Dict[str, dict]:
        """返回各方向统计摘要"""
        return {
            d.value: {
                "attempts": s.attempts,
                "hits": s.hits,
                "hit_rate": s.hit_rate,
                "recent_hit_rate": s.recent_hit_rate,
                "mean_gain": s.mean_fitness_gain,
                "best_fitness": s.best_fitness,
            }
            for d, s in self.stats.items()
        }


# ---------------------------------------------------------------------------
# 按 horizon 配置初始方向权重
# ---------------------------------------------------------------------------

def default_direction_weights(horizon: int) -> Dict[EvolutionDirection, float]:
    """按 horizon 给方向初始权重"""
    if horizon <= 5:
        # 短周期：ICIR 和换手率是核心
        return {
            EvolutionDirection.ICIR_STABILITY: 0.40,
            EvolutionDirection.TURNOVER_REDUCTION: 0.25,
            EvolutionDirection.NOVELTY: 0.20,
            EvolutionDirection.DECORRELATION: 0.15,
        }
    elif horizon <= 20:
        # 中周期：平衡
        return {
            EvolutionDirection.IC_ENHANCEMENT: 0.25,
            EvolutionDirection.ICIR_STABILITY: 0.25,
            EvolutionDirection.NOVELTY: 0.20,
            EvolutionDirection.DECORRELATION: 0.15,
            EvolutionDirection.REGIME_ADAPTIVE: 0.15,
        }
    else:
        # 长周期：IC 绝对值和去相关优先
        return {
            EvolutionDirection.IC_ENHANCEMENT: 0.30,
            EvolutionDirection.DECORRELATION: 0.25,
            EvolutionDirection.NOVELTY: 0.20,
            EvolutionDirection.ICIR_STABILITY: 0.15,
            EvolutionDirection.REGIME_ADAPTIVE: 0.10,
        }

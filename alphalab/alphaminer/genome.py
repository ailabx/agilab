"""
因子基因 (FactorGenome)

每个因子不只是一行表达式，而是一个完整的进化个体：
- 基因型：表达式 + AST 结构画像
- 谱系：祖先链、来源、代数
- 表型：多目标适应度 + 计算后的因子矩阵
"""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd


@dataclass
class FactorFitness:
    """多目标适应度（v2：正交化 IC 核心）"""
    # --- 原始指标（粗筛用） ---
    mean_rank_ic: float = 0.0
    rank_icir: float = 0.0
    rank_ic_positive_rate: float = 0.0
    mean_ic: float = 0.0
    ic_positive_rate: float = 0.0
    monotonicity: float = 0.0
    step_ratio: float = 0.0
    top_minus_bottom_annual: float = 0.0
    turnover: float = 0.0
    max_corr_with_pool: float = 0.0
    ic_consistency: float = 0.0
    nan_ratio: float = 0.0
    observations: int = 0
    evaluated: bool = False

    # --- 正交化后指标（核心评分用） ---
    ortho_ic: float = 0.0          # 对精英池正交化后的独立 IC
    ortho_icir: float = 0.0        # 正交化后的独立 ICIR
    ortho_evaluated: bool = False  # 是否已做正交化评估

    # --- Holdout 指标（样本外验证门用） ---
    holdout_ortho_ic: float = 0.0   # holdout 区间的独立 IC
    holdout_evaluated: bool = False # 是否已做 holdout 评估

    # --- 派生指标 ---
    @property
    def tradability(self) -> float:
        """可交易性：多空年化 - 换手 × 单位成本（回测 alpha 的代理）"""
        # tradability_cost 由 score() 调用方传入，这里存原始值
        # 计算在 FitnessEvaluator 里完成并写回
        return getattr(self, "_tradability", 0.0)

    @property
    def novelty(self) -> float:
        """新颖度：1 - 与精英池最大相关性"""
        return 1.0 - self.max_corr_with_pool

    def score(self, weights) -> float:
        """加权综合 fitness（v2：各分量归一化后加权，避免量纲失衡）

        以 ortho_ic 为核心：衡量因子对组合的增量信息，
        而非同源信号的重复叠加。

        符号对齐：独立分量与因子整体方向一致才有正贡献。
        ortho_ic 与 raw IC 同号 → 正贡献（真正的增量）；
        反号 → 负贡献（独立部分反预测，因子只是精英回声）。
        """
        if not self.evaluated:
            return -999.0

        # 方向对齐：raw IC 为负的因子概念上整体翻转（方向合法），
        # 其独立分量也随翻转，因此贡献取 ortho_ic * sign(raw_ic)
        direction = 1.0 if self.mean_rank_ic >= 0 else -1.0
        aligned_ortho_ic = self.ortho_ic * direction
        aligned_ortho_icir = self.ortho_icir * direction

        if not self.ortho_evaluated:
            # 未做正交化时退化为原始 IC 评分（权重减半）
            return (
                min(abs(self.mean_rank_ic) / 0.05, 1.0) * (weights.ortho_ic * 0.5)
                + min(max(self.tradability / 0.5, -1.0), 1.0) * (weights.tradability * 0.5)
                + min(abs(self.rank_icir) / 0.5, 1.0) * (weights.ortho_icir * 0.5)
                + self.novelty * weights.novelty
                + abs(self.monotonicity) * weights.monotonicity
            )
        from alphalab.alphaminer.config import NORM_ORTHO_IC, NORM_ORTHO_ICIR, NORM_TRADABILITY
        return (
            min(max(aligned_ortho_ic / NORM_ORTHO_IC, -1.0), 1.0) * weights.ortho_ic
            + min(max(self.tradability / NORM_TRADABILITY, -1.0), 1.0) * weights.tradability
            + min(max(aligned_ortho_icir / NORM_ORTHO_ICIR, -1.0), 1.0) * weights.ortho_icir
            + self.novelty * weights.novelty
            + abs(self.monotonicity) * weights.monotonicity
        )

    def passes_threshold(self, config) -> bool:
        """是否通过最低门槛（v2：两级筛选）"""
        if not self.evaluated:
            return False
        # 第一级：原始指标粗筛
        if abs(self.mean_rank_ic) < config.min_ic_threshold:
            return False
        if abs(self.rank_icir) < config.min_icir_threshold:
            return False
        if self.turnover > config.max_turnover:
            return False
        if self.nan_ratio > config.max_nan_ratio:
            return False
        # 第二级：正交化核心门槛
        if self.ortho_evaluated:
            # 方向对齐后的独立 IC（独立分量反预测 → 门槛不过）
            direction = 1.0 if self.mean_rank_ic >= 0 else -1.0
            aligned_ortho_ic = self.ortho_ic * direction
            if abs(aligned_ortho_ic) < config.min_ortho_ic_threshold:
                return False
            if self.max_corr_with_pool > config.ortho_corr_threshold:
                return False
            if self.tradability < config.min_tradability:
                return False
        # 第三级：holdout 样本外验证门（配置了 holdout 才生效）
        if getattr(config, "holdout_start_date", "") and self.holdout_evaluated:
            # holdout 独立 IC 必须与 in-sample 方向一致且达标
            direction = 1.0 if self.mean_rank_ic >= 0 else -1.0
            aligned_holdout = self.holdout_ortho_ic * direction
            if aligned_holdout < config.min_holdout_ortho_ic:
                return False
        return True

    def to_dict(self) -> dict:
        d = {
            "mean_rank_ic": self.mean_rank_ic,
            "rank_icir": self.rank_icir,
            "rank_ic_positive_rate": self.rank_ic_positive_rate,
            "mean_ic": self.mean_ic,
            "ic_positive_rate": self.ic_positive_rate,
            "monotonicity": self.monotonicity,
            "step_ratio": self.step_ratio,
            "top_minus_bottom_annual": self.top_minus_bottom_annual,
            "turnover": self.turnover,
            "max_corr_with_pool": self.max_corr_with_pool,
            "ic_consistency": self.ic_consistency,
            "nan_ratio": self.nan_ratio,
            "observations": self.observations,
            "evaluated": self.evaluated,
            "ortho_ic": self.ortho_ic,
            "ortho_icir": self.ortho_icir,
            "ortho_evaluated": self.ortho_evaluated,
            "holdout_ortho_ic": self.holdout_ortho_ic,
            "holdout_evaluated": self.holdout_evaluated,
        }
        # _tradability 是动态属性，序列化时补上
        if hasattr(self, "_tradability"):
            d["tradability"] = self._tradability
        return d

    @staticmethod
    def from_dict(d: dict) -> "FactorFitness":
        d = dict(d)
        tradability = d.pop("tradability", None)
        f = FactorFitness(**d)
        if tradability is not None:
            f._tradability = tradability
        return f


@dataclass
class FactorGenome:
    """因子基因 - 进化的基本单位"""

    # --- 基因型 ---
    expression: str
    type: str = "expression"  # "expression" / "code"
    func_name: Optional[str] = None  # code 类型

    # --- 谱系 ---
    lineage: List[str] = field(default_factory=list)  # 祖先 hash 链
    origin: str = "seed"  # seed / mutation / crossover / llm_generate / immigrant
    generation: int = 0
    direction: Optional[str] = None  # 生成时的进化方向

    # --- 表型 ---
    fitness: FactorFitness = field(default_factory=FactorFitness)

    # --- 结构画像 (lazy) ---
    _operators_used: Optional[List[str]] = None
    _fields_used: Optional[List[str]] = None
    _complexity: Optional[int] = None
    _lookback: Optional[int] = None

    # --- 缓存 ---
    factor_matrix: Optional[pd.DataFrame] = None  # 计算后的因子矩阵

    # --- 时间戳 ---
    created_at: str = ""
    updated_at: str = ""

    # ------------------------------------------------------------------
    # Hash & ID
    # ------------------------------------------------------------------
    @property
    def hash(self) -> str:
        return hashlib.md5(self.expression.strip().encode()).hexdigest()[:12]

    @property
    def id(self) -> str:
        return f"{self.hash}_{self.generation}"

    # ------------------------------------------------------------------
    # 结构画像
    # ------------------------------------------------------------------
    def _parse_ast(self) -> Optional[ast.AST]:
        if self.type != "expression":
            return None
        try:
            return ast.parse(self.expression, mode="eval")
        except SyntaxError:
            return None

    @property
    def operators_used(self) -> List[str]:
        if self._operators_used is not None:
            return self._operators_used
        tree = self._parse_ast()
        if tree is None:
            self._operators_used = []
            return self._operators_used
        ops = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                ops.append(node.func.id)
        self._operators_used = list(set(ops))
        return self._operators_used

    @property
    def fields_used(self) -> List[str]:
        if self._fields_used is not None:
            return self._fields_used
        tree = self._parse_ast()
        if tree is None:
            self._fields_used = []
            return self._fields_used
        from alphalab.lab.factors.expression import ExpressionEngine
        engine = ExpressionEngine()
        func_names = set(engine.funcs.keys())
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if node.id not in func_names:
                    names.add(node.id)
        self._fields_used = list(names)
        return self._fields_used

    @property
    def complexity(self) -> int:
        if self._complexity is not None:
            return self._complexity
        tree = self._parse_ast()
        if tree is None:
            self._complexity = 0
            return self._complexity
        depth = 0
        def _max_depth(node, current=0):
            nonlocal depth
            depth = max(depth, current)
            for child in ast.iter_child_nodes(node):
                _max_depth(child, current + 1)
        _max_depth(tree.body)
        self._complexity = depth
        return self._complexity

    @property
    def lookback(self) -> int:
        if self._lookback is not None:
            return self._lookback
        if self.type != "expression":
            self._lookback = 1
            return self._lookback
        try:
            from alphalab.lab.factors.expression import ExpressionEngine
            engine = ExpressionEngine()
            self._lookback = engine.estimate_lookback(self.expression)
        except Exception:
            self._lookback = 1
        return self._lookback

    # ------------------------------------------------------------------
    # 序列化
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "expression": self.expression,
            "type": self.type,
            "func_name": self.func_name,
            "lineage": self.lineage,
            "origin": self.origin,
            "generation": self.generation,
            "direction": self.direction,
            "fitness": self.fitness.to_dict(),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @staticmethod
    def from_dict(d: dict) -> "FactorGenome":
        return FactorGenome(
            expression=d["expression"],
            type=d.get("type", "expression"),
            func_name=d.get("func_name"),
            lineage=d.get("lineage", []),
            origin=d.get("origin", "seed"),
            generation=d.get("generation", 0),
            direction=d.get("direction"),
            fitness=FactorFitness.from_dict(d.get("fitness", {})),
            created_at=d.get("created_at", ""),
            updated_at=d.get("updated_at", ""),
        )

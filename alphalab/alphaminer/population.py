"""
种群管理器 (PopulationManager)

分层管理因子种群：
  Elite Pool    — 精英池，fitness 最高的因子，不淘汰
  Breeding Pool — 繁殖池，按 fitness 加权选择做父代
  Novelty Pool  — 新颖池，结构独特但不一定 IC 高
  Candidate Pool— 候选池，新生因子等待评估

每代更新后重新分层。支持 checkpoint / resume。
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from alphalab.alphaminer.config import EvolutionConfig, POPULATION_DIR
from alphalab.alphaminer.genome import FactorGenome, FactorFitness

logger = logging.getLogger(__name__)


@dataclass
class PopulationSnapshot:
    """种群快照"""
    generation: int
    elite: List[dict] = field(default_factory=list)
    breeding: List[dict] = field(default_factory=list)
    novelty: List[dict] = field(default_factory=list)
    candidates: List[dict] = field(default_factory=list)
    total_evaluated: int = 0
    total_admitted: int = 0
    best_fitness: float = -999.0
    mean_fitness: float = 0.0

    def to_dict(self) -> dict:
        return {
            "generation": self.generation,
            "elite": self.elite,
            "breeding": self.breeding,
            "novelty": self.novelty,
            "candidates": self.candidates,
            "total_evaluated": self.total_evaluated,
            "total_admitted": self.total_admitted,
            "best_fitness": self.best_fitness,
            "mean_fitness": self.mean_fitness,
        }


class PopulationManager:
    """种群管理器"""

    def __init__(self, config: EvolutionConfig):
        self.config = config
        self.elite: List[FactorGenome] = []
        self.breeding: List[FactorGenome] = []
        self.novelty: List[FactorGenome] = []
        self.candidates: List[FactorGenome] = []

        # 所有已知因子 hash，快速去重
        # 注意：只有"正式入池"（elite/breeding/novelty）才写 _seen_hashes；
        # 候选队列去重用独立的 _queued_hashes，避免把"入过队"误判为"入过池"
        self._seen_hashes: set = set()
        self._queued_hashes: set = set()

        # 统计
        self.total_evaluated = 0
        self.total_admitted = 0

    # ------------------------------------------------------------------
    # 添加因子
    # ------------------------------------------------------------------
    def add_candidate(self, genome: FactorGenome) -> bool:
        """添加候选因子（未评估，仅队列去重）"""
        if genome.hash in self._queued_hashes or genome.hash in self._seen_hashes:
            return False
        self._queued_hashes.add(genome.hash)
        self.candidates.append(genome)
        return True

    def add_candidates(self, genomes: List[FactorGenome]) -> int:
        """批量添加候选"""
        count = 0
        for g in genomes:
            if self.add_candidate(g):
                count += 1
        return count

    def inject_immigrants(self, genomes: List[FactorGenome]):
        """注入 LLM 新因子（直接进入候选池）"""
        added = 0
        for g in genomes:
            g.origin = "immigrant"
            if self.add_candidate(g):
                added += 1
        logger.info(f"[Population] 注入 {added}/{len(genomes)} 个 immigrant")
        return added

    # ------------------------------------------------------------------
    # 父代选择
    # ------------------------------------------------------------------
    def select_parents(
        self,
        n: int = 2,
        strategy: str = "fitness_weighted",
    ) -> List[FactorGenome]:
        """
        从繁殖池选择父代。

        strategy:
          - fitness_weighted: 按 fitness score 加权采样
          - diverse: 结构多样性采样
          - high_ic: 偏好高 IC
          - high_icir: 偏好高 ICIR
          - mid_corr: 偏好相关性中等的（用于去相关）
          - high_turnover: 偏好高换手率的（用于降换手）
          - high_complexity: 偏好复杂因子（用于简化）
        """
        pool = self.breeding if self.breeding else self.elite
        if len(pool) < n:
            # 繁殖池不够，从精英池补充
            pool = self.elite + self.breeding
        if len(pool) < n:
            return []

        if strategy == "diverse":
            # 结构多样性：按 operators_used 聚类，从不同簇选
            return self._select_diverse(pool, n)

        elif strategy in ("high_ic", "high_icir", "mid_corr", "high_turnover", "high_complexity"):
            return self._select_by_criteria(pool, n, strategy)

        else:
            # 默认：fitness 加权采样
            return self._select_fitness_weighted(pool, n)

    def _select_fitness_weighted(self, pool: List[FactorGenome], n: int) -> List[FactorGenome]:
        scores = np.array([max(0.01, g.fitness.score(self.config.fitness_weights)) for g in pool])
        probs = scores / scores.sum()
        chosen_idx = np.random.choice(len(pool), size=min(n, len(pool)), replace=False, p=probs)
        return [pool[i] for i in chosen_idx]

    def _select_by_criteria(self, pool: List[FactorGenome], n: int, criteria: str) -> List[FactorGenome]:
        """按特定指标排序选择"""
        if criteria == "high_ic":
            ranked = sorted(pool, key=lambda g: abs(g.fitness.mean_rank_ic), reverse=True)
        elif criteria == "high_icir":
            ranked = sorted(pool, key=lambda g: abs(g.fitness.rank_icir), reverse=True)
        elif criteria == "mid_corr":
            # 选相关性中等的（0.3-0.6 之间），这些有改进空间
            ranked = sorted(pool, key=lambda g: abs(g.fitness.max_corr_with_pool - 0.45))
        elif criteria == "high_turnover":
            ranked = sorted(pool, key=lambda g: g.fitness.turnover, reverse=True)
        elif criteria == "high_complexity":
            ranked = sorted(pool, key=lambda g: g.complexity, reverse=True)
        else:
            ranked = pool

        # 从前 50% 中随机选 n 个
        top_half = ranked[:max(n, len(ranked) // 2)]
        return random.sample(top_half, min(n, len(top_half)))

    def _select_diverse(self, pool: List[FactorGenome], n: int) -> List[FactorGenome]:
        """结构多样性采样：尽量选算子组合不同的因子"""
        if len(pool) <= n:
            return list(pool)
        # 按算子集合分组
        groups: Dict[frozenset, List[FactorGenome]] = {}
        for g in pool:
            key = frozenset(g.operators_used)
            groups.setdefault(key, []).append(g)
        # 从不同组中各选一个
        selected = []
        group_list = list(groups.values())
        random.shuffle(group_list)
        for grp in group_list:
            if len(selected) >= n:
                break
            selected.append(random.choice(grp))
        # 不足则从剩余池中补充
        while len(selected) < n and len(pool) > len(selected):
            g = random.choice(pool)
            if g not in selected:
                selected.append(g)
        return selected

    # ------------------------------------------------------------------
    # 种群更新（每代执行一次）
    # ------------------------------------------------------------------
    def update(self, evaluated_genomes: List[FactorGenome]):
        """
        评估完一批候选后，更新分层结构。

        1. 把通过门槛的候选加入种群
        2. 按 fitness 重新分层 elite / breeding / novelty
        3. 依赖聚类定向淘汰：breeding 层内高相关簇只保留簇内最优
        """
        w = self.config.fitness_weights

        # 1. 筛选通过门槛的
        # 判新依据 _seen_hashes（正式入池记录）；
        # 候选队列的 _queued_hashes 只管队列去重，不算入池
        admitted_new = []
        for g in evaluated_genomes:
            if g.fitness.passes_threshold(self.config):
                if g.hash not in self._seen_hashes:
                    self._seen_hashes.add(g.hash)
                    self._queued_hashes.discard(g.hash)
                    admitted_new.append(g)

        self.total_evaluated += len(evaluated_genomes)
        self.total_admitted += len(admitted_new)

        # 2. 合并所有已有因子（老成员 + 新入池的）
        all_genomes = self.elite + self.breeding + self.novelty + admitted_new
        # 去重
        seen = set()
        unique = []
        for g in all_genomes:
            if g.hash not in seen:
                seen.add(g.hash)
                unique.append(g)
        all_genomes = unique

        # 3. 按 fitness 排序
        all_genomes.sort(
            key=lambda g: g.fitness.score(w) if g.fitness.evaluated else -999,
            reverse=True,
        )

        # 4. 分层（精英池带相关性门控：同族变体不允许挤满精英链，
        #    否则正交化的"信息所有权"被单一族垄断，后来者的独立信号被过度剥离）
        elite_candidates = all_genomes[: self.config.elite_size * 3]  # 3 倍备选
        self.elite = self._select_elite_with_corr_gate(elite_candidates)

        elite_hashes = {g.hash for g in self.elite}
        remaining = [g for g in all_genomes if g.hash not in elite_hashes]

        # 5. 依赖聚类定向淘汰（breeding 层）：
        #    按 fitness 降序贪心，与已保留因子矩阵相关 > corr_gate 的因子被淘汰
        #    ——它们是冗余依赖，保留簇内最优即可
        self.breeding = self._select_breeding_with_clustering(
            remaining, self.config.breeding_size
        )

        breeding_hashes = {g.hash for g in self.breeding}
        novelty_pool = [g for g in remaining if g.hash not in breeding_hashes]
        # novelty：按结构独特性选，而非 fitness
        novelty_pool.sort(
            key=lambda g: (len(g.operators_used), -g.complexity),
            reverse=True,
        )
        self.novelty = novelty_pool[:self.config.novelty_size]

        # 6. 清空候选池（队列去重同步清空——已评估过的不会重新入队）
        self.candidates = []
        self._queued_hashes = set()
        # 所有入池成员注册到 _seen_hashes（防淘汰后重复判新）
        for g in self.elite + self.breeding + self.novelty:
            self._seen_hashes.add(g.hash)

        logger.info(
            f"[Population] update: elite={len(self.elite)}, "
            f"breeding={len(self.breeding)}, novelty={len(self.novelty)}, "
            f"admitted_new={len(admitted_new)}, 淘汰冗余={len(remaining) - len(self.breeding) - len(novelty_pool)}"
        )

    def _select_breeding_with_clustering(
        self, candidates: List[FactorGenome], size: int
    ) -> List[FactorGenome]:
        """
        依赖聚类定向淘汰（breeding 层）。

        按 fitness 降序贪心遍历：
        - 与已保留集合（精英矩阵 + 已选 breeding）相关性 <= gate → 保留
        - > gate → 归入该簇淘汰（簇内已有更强代表）
        - 因子矩阵缺失的按 fitness 直接保留（信息不足时不惩罚）

        与精英门控的区别：精英是入池资格（防垄断），此处是冗余淘汰（省预算）。
        """
        gate = getattr(self.config, "breeding_corr_gate", 0.85)
        retained: List[FactorGenome] = []
        # 种子矩阵：精英 + 已保留 breeding（同一门槛基准）
        ref_matrices = [g.factor_matrix for g in self.elite if g.factor_matrix is not None]

        for g in candidates:
            if len(retained) >= size:
                break
            if g.fitness.evaluated is not True:
                continue
            if g.factor_matrix is None:
                retained.append(g)
                continue
            ok = True
            for mat in ref_matrices:
                if self._matrix_corr(g.factor_matrix, mat) > gate:
                    ok = False
                    break
            if ok:
                retained.append(g)
                ref_matrices.append(g.factor_matrix)

        return retained

    def _select_elite_with_corr_gate(self, candidates: List[FactorGenome]) -> List[FactorGenome]:
        """
        精英池相关性门控选择。

        贪心遍历（按 fitness 降序）：
        - 与已选精英的因子矩阵相关性 < elite_corr_gate 的才能入选
        - 缺因子矩阵的用 ortho/novelty fitness 中的 max_corr 代理
        - 全部高相关的（同族变体挤满）时放行，保证精英池不空
        """
        gate = getattr(self.config, "elite_corr_gate", 0.8)
        selected: List[FactorGenome] = []
        selected_matrices = []

        for g in candidates:
            if len(selected) >= self.config.elite_size:
                break
            # 已在池内（本次未淘汰的老精英）直接保留
            if g.factor_matrix is None:
                selected.append(g)
                continue

            # 与已选精英逐一算截面相关
            ok = True
            for mat in selected_matrices:
                if self._matrix_corr(g.factor_matrix, mat) > gate:
                    ok = False
                    break
            if ok:
                selected.append(g)
                selected_matrices.append(g.factor_matrix)

        # 兜底：门控后不足则补齐（避免精英池空）
        if len(selected) < min(self.config.elite_size, len(candidates)):
            selected_hashes = {g.hash for g in selected}
            for g in candidates:
                if len(selected) >= min(self.config.elite_size, len(candidates)):
                    break
                if g.hash not in selected_hashes:
                    selected.append(g)
                    selected_hashes.add(g.hash)
        return selected

    @staticmethod
    def _matrix_corr(a: pd.DataFrame, b: pd.DataFrame, sample: int = 200) -> float:
        """两个因子矩阵的平均截面 Spearman 相关（采样加速）"""
        import numpy as np

        common_dates = a.index.intersection(b.index)
        common_cols = a.columns.intersection(b.columns)
        if len(common_dates) < 10 or len(common_cols) < 10:
            return 0.0
        if len(common_dates) > sample:
            idx = np.linspace(0, len(common_dates) - 1, sample).astype(int)
            common_dates = common_dates[idx]

        fa = a.loc[common_dates, common_cols].rank(axis=1, pct=True)
        fb = b.loc[common_dates, common_cols].rank(axis=1, pct=True)
        fa_c = fa.sub(fa.mean(axis=1), axis=0)
        fb_c = fb.sub(fb.mean(axis=1), axis=0)
        cov = (fa_c * fb_c).sum(axis=1)
        fa_s = (fa_c ** 2).sum(axis=1).pow(0.5)
        fb_s = (fb_c ** 2).sum(axis=1).pow(0.5)
        corr = cov / (fa_s * fb_s).replace(0, np.nan)
        mean_corr = corr.mean()
        return abs(float(mean_corr)) if not pd.isna(mean_corr) else 0.0

    # ------------------------------------------------------------------
    # 获取未评估的候选
    # ------------------------------------------------------------------
    def get_unevaluated(self) -> List[FactorGenome]:
        return [g for g in self.candidates if not g.fitness.evaluated]

    # ------------------------------------------------------------------
    # 快照
    # ------------------------------------------------------------------
    def snapshot(self, generation: int) -> PopulationSnapshot:
        w = self.config.fitness_weights
        all_fitness = [g.fitness.score(w) for g in self.elite + self.breeding if g.fitness.evaluated]
        return PopulationSnapshot(
            generation=generation,
            elite=[g.to_dict() for g in self.elite],
            breeding=[g.to_dict() for g in self.breeding],
            novelty=[g.to_dict() for g in self.novelty],
            candidates=[g.to_dict() for g in self.candidates],
            total_evaluated=self.total_evaluated,
            total_admitted=self.total_admitted,
            best_fitness=max(all_fitness) if all_fitness else -999.0,
            mean_fitness=float(np.mean(all_fitness)) if all_fitness else 0.0,
        )

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------
    def save_checkpoint(self, generation: int, path: Optional[Path] = None):
        """存 checkpoint"""
        path = path or (self.config.checkpoint_dir(generation))
        path.parent.mkdir(parents=True, exist_ok=True)
        snapshot = self.snapshot(generation)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(snapshot.to_dict(), f, ensure_ascii=False, indent=2)
        logger.info(f"[Population] checkpoint saved: {path}")

    def load_checkpoint(self, path: Path) -> int:
        """从 checkpoint 恢复，返回 generation"""
        if not path.exists():
            return 0
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.elite = [FactorGenome.from_dict(d) for d in data.get("elite", [])]
        self.breeding = [FactorGenome.from_dict(d) for d in data.get("breeding", [])]
        self.novelty = [FactorGenome.from_dict(d) for d in data.get("novelty", [])]
        self.candidates = [FactorGenome.from_dict(d) for d in data.get("candidates", [])]
        self._seen_hashes = {g.hash for g in self.elite + self.breeding + self.novelty}
        self._queued_hashes = {g.hash for g in self.candidates}
        self.total_evaluated = data.get("total_evaluated", 0)
        self.total_admitted = data.get("total_admitted", 0)
        gen = data.get("generation", 0)
        logger.info(f"[Population] checkpoint loaded: gen={gen}, elite={len(self.elite)}")
        return gen


# 补充 EvolutionConfig 的 checkpoint_dir 方法
def _checkpoint_dir(self, generation: int) -> Path:
    from alphalab.alphaminer.config import CHECKPOINT_DIR
    return CHECKPOINT_DIR / f"{self.experiment_name}_gen{generation}.json"

# monkey-patch
EvolutionConfig.checkpoint_dir = _checkpoint_dir

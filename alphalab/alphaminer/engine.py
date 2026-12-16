"""
自进化因子挖掘引擎 (EvolutionEngine)

主循环：
  1. 方向选择 (DirectionSelector)
  2. 父代选择 (PopulationManager, 方向感知)
  3. 子代生成 (OffspringGenerator: 结构变异 + LLM 变异/交叉)
  4. 校验 (ExpressionValidator)
  5. 适应度评估 (FitnessEvaluator)
  6. 去相关过滤 (DecorrelationEngine)
  7. 种群更新 (PopulationManager)
  8. 方向权重更新 (DirectionSelector)
  9. 周期性 immigration
  10. Checkpoint + 日志
"""

from __future__ import annotations

import json
import logging
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from alphalab.alphaminer.config import (
    CHECKPOINT_DIR,
    DEFAULT_FIELDS,
    EVOLUTION_LOG_PATH,
    EvolutionConfig,
)
from alphalab.alphaminer.decorrelation import DecorrelationEngine
from alphalab.alphaminer.direction import (
    DirectionSelector,
    EvolutionDirection,
    default_direction_weights,
)
from alphalab.alphaminer.fitness import FitnessEvaluator
from alphalab.alphaminer.generator import OffspringGenerator
from alphalab.alphaminer.genome import FactorGenome
from alphalab.alphaminer.population import PopulationManager
from alphalab.alphaminer.storage import FactorStorage
from alphalab.alphaminer.validator import ExpressionValidator

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


class EvolutionEngine:
    """自进化因子挖掘引擎"""

    def __init__(
        self,
        config: Optional[EvolutionConfig] = None,
        seed_factors: Optional[List[FactorGenome]] = None,
    ):
        self.config = config or EvolutionConfig.for_horizon_pool()
        self.gen = 0

        # 组件
        self.validator = ExpressionValidator(fields=DEFAULT_FIELDS)
        self.fitness_evaluator = FitnessEvaluator(self.config)
        self.generator = OffspringGenerator(self.config, validator=self.validator)
        self.population = PopulationManager(self.config)
        self.decorrelation = DecorrelationEngine(
            corr_threshold=self.config.corr_threshold,
            sample_dates=self.config.corr_eval_sample,
        )
        self.direction_selector = DirectionSelector(
            exploration_constant=1.0,
            initial_weights=default_direction_weights(self.config.horizon),
        )
        self.storage = FactorStorage()

        # immigration 主题轮换计数
        self._immigration_count = 0

        # 初始化种群
        if seed_factors:
            self._init_population(seed_factors)
        else:
            self._init_from_storage()

        self._start_time = time.time()

    # ------------------------------------------------------------------
    # 种群初始化
    # ------------------------------------------------------------------
    def _init_population(self, seed_factors: List[FactorGenome]):
        """用种子因子初始化种群

        初始化时精英链为空 → ortho 未评估 → 严格门槛会杀掉全部弱种子。
        策略：先用正常 update；若无人生存（说明初始材料整体偏弱），
        回退为粗筛模式（IC 同号且有观测即可入繁殖池），保证进化有起点。
        """
        for g in seed_factors:
            g.origin = "seed"
            g.generation = 0
            self.population.add_candidate(g)

        # 评估种子
        seeds = self.population.get_unevaluated()
        if seeds:
            self._evaluate_batch(seeds)
            self.population.update(seeds)

        # 回退：全灭时用粗筛门槛重建初始种群
        if not self.population.elite and not self.population.breeding:
            logger.warning("[Engine] 种子全灭于严格门槛，回退粗筛模式重建初始种群")
            w = self.config.fitness_weights
            survivors = [
                g for g in seeds
                if g.fitness.evaluated
                and g.fitness.observations > 30
                and abs(g.fitness.mean_rank_ic) > 0.003
            ]
            # 弱种子方向对齐：IC 为负的翻转表达式（cs_rank 内取反）
            for g in survivors:
                if g.fitness.mean_rank_ic < 0 and g.type == "expression":
                    if g.expression.startswith("cs_rank(") and not g.expression.startswith("cs_rank(-"):
                        flipped = g.expression.replace("cs_rank(", "cs_rank(-", 1)
                        # 去掉尾部多余的 ")"：cs_rank(-X) → 多了一层括号平衡
                        flipped = flipped[:-1] + ")" if flipped.count("(") == flipped.count(")") + 1 else flipped
                        try:
                            self.validator.validate(flipped)
                            g.expression = flipped
                            g.fitness.mean_rank_ic = -g.fitness.mean_rank_ic
                            g.fitness.rank_icir = -g.fitness.rank_icir
                            g._fields_used = None
                        except Exception:
                            pass
            if survivors:
                self.population.breeding = survivors
                for g in survivors:
                    self.population._seen_hashes.add(g.hash)
                # 从繁殖池择优建精英（走相关性门控）
                self.population.update(survivors)
                # update 可能又全灭（粗筛 survivors 仍过不了门槛），直接放回
                if not self.population.breeding and not self.population.elite:
                    self.population.breeding = survivors

        self._update_decorrelation_and_fitness()

        # 精英链建立后补测正交化指标（初始种子的 ortho_evaluated=False）
        if self.population.elite and self.fitness_evaluator._elite_ortho_chain:
            for g in self.population.elite + self.population.breeding:
                if g.fitness.evaluated and not g.fitness.ortho_evaluated:
                    try:
                        self.fitness_evaluator.evaluate(g)
                    except Exception:
                        pass
            # ortho 就位后重排一次精英（门控用新分数）
            self.population.update(self.population.elite + self.population.breeding)
            self._update_decorrelation_and_fitness()

        logger.info(
            f"[Engine] 种群初始化完成: elite={len(self.population.elite)}, "
            f"breeding={len(self.population.breeding)}"
        )

    def _init_from_storage(self):
        """从已有因子库加载种子"""
        seeds = self.storage.get_seeds(n=30)
        if not seeds:
            # 没有种子，用内置因子
            from alphalab.lab.factors.registry import get_builtin_factors
            builtin = get_builtin_factors()
            seeds = [
                FactorGenome(
                    expression=f["expr"],
                    origin="seed",
                    generation=0,
                )
                for f in builtin
            ]
        self._init_population(seeds)

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    def run(self, generations: Optional[int] = None) -> Dict:
        """
        运行进化循环。

        Returns:
            最终统计摘要
        """
        total_gens = generations or self.config.generations

        for gen in range(self.gen, self.gen + total_gens):
            self.gen = gen
            t0 = time.time()

            logger.info(f"\n{'='*60}")
            logger.info(f"Generation {gen} / {total_gens}")
            logger.info(f"{'='*60}")

            # 1. 方向选择
            direction = self.direction_selector.select()
            logger.info(f"[Gen {gen}] 方向: {direction.value}")

            # 2. 父代选择
            parents = self.population.select_parents(
                n=2,
                strategy=direction.parent_selection_bias,
            )
            if not parents:
                # 父代枯竭：从精英/繁殖/新颖池全部已知因子兜底
                all_known = self.population.elite + self.population.breeding + self.population.novelty
                evaluated_known = [g for g in all_known if g.fitness.evaluated]
                if len(evaluated_known) >= 2:
                    parents = evaluated_known[:2]
                else:
                    # 强制 immigration 补充父代
                    logger.warning(f"[Gen {gen}] 父代枯竭，触发紧急 immigration")
                    self._do_immigration()
                    parents = self.population.get_unevaluated()[:2] or []
                if not parents:
                    logger.warning(f"[Gen {gen}] 无可用父代，跳过")
                    continue

            # 3. 子代生成（数量取 candidate_size 与 2*LLM 调用成本折中：
            #    结构变异快，LLM 变异/交叉各占 1 次调用）
            n_offspring = max(4, self.config.candidate_size)
            offspring = self.generator.generate(
                parents=parents,
                direction=direction,
                n_offspring=n_offspring,
            )
            logger.info(f"[Gen {gen}] 生成 {len(offspring)} 个子代")

            # 4. 添加到候选池
            added = self.population.add_candidates(offspring)

            # 5. 评估
            unevaluated = self.population.get_unevaluated()
            if unevaluated:
                pending = self._evaluate_batch(unevaluated)
                evaluated = [g for g in unevaluated if g.fitness.evaluated]
                if evaluated:
                    # 6. 去相关过滤
                    admitted = self._decorrelation_filter(evaluated)
                    # 7. 种群更新（只喂已评估的；未评估的留在 candidates）
                    self.population.update(evaluated)
                    # 8. 更新精英池（给 fitness evaluator 和 decorrelation engine）
                    self._update_decorrelation_and_fitness()

                    # 8.5 关键：精英池首次建立 / 变动后，对全种群重评估正交化指标
                    # （老成员评估时精英链为空 → ortho 未评估；链就位后必须补测，
                    #  否则 ortho_ic 全程为 0，评分退化为半权重）
                    need_reeval = [
                        g for g in self.population.elite + self.population.breeding
                        if g.fitness.evaluated and not g.fitness.ortho_evaluated
                    ]
                    for g in need_reeval[: self.config.eval_batch_size]:
                        try:
                            self.fitness_evaluator.evaluate(g)
                        except Exception as e:
                            logger.debug(f"[re-ortho] {g.expression[:40]} 失败: {e}")

                    # 9. 方向权重更新（无论子代是否入池都记录尝试，保证 UCB 探索轮转）
                    parent_best_fitness = max(
                        p.fitness.score(self.config.fitness_weights) for p in parents
                    )
                    for child in admitted:
                        child_fitness = child.fitness.score(self.config.fitness_weights)
                        gain = child_fitness - parent_best_fitness
                        success = gain > direction.success_delta
                        self.direction_selector.update(direction, success, gain)
                    if not admitted:
                        # 全部失败也记一次（hit=False, gain=0），推动方向轮转
                        self.direction_selector.update(direction, False, 0.0)
                # 有 pending 未评估的，恢复到候选池等待下代
                if pending:
                    self.population.candidates.extend(pending)
            else:
                logger.info(f"[Gen {gen}] 无待评估候选")

            # 10. Immigration
            if gen > 0 and gen % self.config.immigration_interval == 0:
                self._do_immigration()

            # 11. Checkpoint + 日志
            elapsed = time.time() - t0
            self._log_generation(gen, direction, elapsed)

            if gen % self.config.checkpoint_interval == 0:
                self._save_checkpoint(gen)

        # 最终统计
        return self._final_summary()

    # ------------------------------------------------------------------
    # 批量评估
    # ------------------------------------------------------------------
    def _evaluate_batch(self, genomes: List[FactorGenome]):
        """批量评估因子（保留未评估的到下一批，不丢弃）"""
        batch = genomes[: self.config.eval_batch_size]
        rest = genomes[self.config.eval_batch_size :]
        for g in batch:
            if g.fitness.evaluated:
                continue
            try:
                self.fitness_evaluator.evaluate(g)
            except Exception as e:
                logger.warning(f"[evaluate] {g.expression[:50]}... 失败: {e}")
        # 超出批量的留到下一轮（仍在 candidates 里，因为 update 只在评估后清池）
        for g in rest:
            if not g.fitness.evaluated:
                g.fitness.evaluated = False  # 显式标记待评估
        return rest

    # ------------------------------------------------------------------
    # 去相关过滤
    # ------------------------------------------------------------------
    def _decorrelation_filter(self, genomes: List[FactorGenome]) -> List[FactorGenome]:
        """去相关过滤：返回通过去相关检查的因子"""
        admitted = []
        for g in genomes:
            if not g.fitness.passes_threshold(self.config):
                continue
            if g.factor_matrix is None:
                continue
            ok, max_corr, _ = self.decorrelation.check_admission(g.factor_matrix)
            g.fitness.max_corr_with_pool = max_corr
            if ok:
                admitted.append(g)
        return admitted

    # ------------------------------------------------------------------
    # 更新去相关引擎和 fitness evaluator 的精英池
    # ------------------------------------------------------------------
    def _update_decorrelation_and_fitness(self):
        """把精英池因子矩阵同步给 decorrelation engine 和 fitness evaluator"""
        elite_matrices = {}
        for g in self.population.elite:
            if g.factor_matrix is not None:
                elite_matrices[g.hash] = g.factor_matrix
        self.decorrelation.set_elite_pool(elite_matrices)
        self.fitness_evaluator.set_elite_pool(self.population.elite)

    # ------------------------------------------------------------------
    # Immigration（跨领域主题轮换）
    # ------------------------------------------------------------------
    # 池子当前饱和的族（换手率/价格位置）不放主题，强迫 LLM 探索新的信息维度
    IMMIGRATION_THEMES = [
        "量价交互：成交量变化率与价格动量的交叉结构（volume/amount 与 close 交互，非换手率）",
        "流动性冲击：量比异动、成交额突增、买卖不平衡（volume_ratio、amount 的时序突变）",
        "估值动量：PE/PB 的时序变化率与截面位置交互（pe_ttm、pb 的 ts_delta/ts_zscore）",
        "波动率结构：日内振幅、跳空缺口、波动率偏态（high-low、open-close 结构）",
        "成交额分布：amount 的偏度峰度、大额交易占比变化（ts_skew、ts_kurt on amount）",
        "价格路径：收盘价在窗口内的分形结构、路径粗糙度（ts_resi、ts_slope、ts_argmax）",
        "财务动量：ROE/利润同比的时序加速度（roe_yoy、netprofit_yoy 的 ts_delta）",
        "超买超卖：RSI/WR 的极值状态与回归速度（ts_rsi、wr 的非线性变换）",
    ]

    def _do_immigration(self):
        """注入 LLM 新因子（跨领域主题轮换）"""
        existing = [g.expression for g in self.population.elite[:20]]
        # 轮换主题：按 immigration 次数取模
        theme = self.IMMIGRATION_THEMES[self._immigration_count % len(self.IMMIGRATION_THEMES)]
        self._immigration_count += 1
        immigrants = self.generator.generate_immigrants(
            n=self.config.immigration_count,
            theme=theme,
            existing_factors=existing,
        )
        added = self.population.inject_immigrants(immigrants)
        logger.info(f"[Gen {self.gen}] immigration[{self._immigration_count}]: 主题='{theme[:24]}...' 注入 {added} 个")

    # ------------------------------------------------------------------
    # 日志
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # 族多样性统计
    # ------------------------------------------------------------------
    @staticmethod
    def _classify_family(expression: str) -> str:
        """按字段/结构关键词粗分族"""
        e = expression
        if "turnover_rate" in e:
            return "turnover"
        if "volume_ratio" in e or "amount" in e and "ts_min(low" not in e:
            return "volume_amount"
        if "ts_atr" in e or ("high" in e and "low" in e and "ts_min(low" not in e):
            return "volatility_range"
        if "ts_min(low" in e or "ts_max(high" in e:
            return "price_position"
        if "pe" in e or "pb" in e or "roe" in e or "netprofit" in e or "eps" in e or "bps" in e:
            return "fundamental"
        if "ts_corr" in e:
            return "corr_structure"
        if "ts_skew" in e or "ts_kurt" in e:
            return "moment_structure"
        if "rsi" in e or "wr(" in e:
            return "momentum_oscillator"
        return "other"

    def _family_stats(self) -> Dict[str, int]:
        """统计精英+繁殖池的族分布（多样性监控）"""
        stats: Dict[str, int] = {}
        for g in self.population.elite + self.population.breeding:
            fam = self._classify_family(g.expression)
            stats[fam] = stats.get(fam, 0) + 1
        return stats

    def _log_generation(self, gen: int, direction: EvolutionDirection, elapsed: float):
        """记录每代日志（含族多样性统计）"""
        w = self.config.fitness_weights
        elite_scores = [g.fitness.score(w) for g in self.population.elite if g.fitness.evaluated]
        best = max(elite_scores) if elite_scores else 0.0
        mean = float(np.mean(elite_scores)) if elite_scores else 0.0

        # 族多样性：精英+繁殖池按字段用法聚族
        family_stats = self._family_stats()

        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "generation": gen,
            "direction": direction.value,
            "elapsed_seconds": elapsed,
            "elite_count": len(self.population.elite),
            "breeding_count": len(self.population.breeding),
            "family_diversity": family_stats,
            "total_evaluated": self.population.total_evaluated,
            "total_admitted": self.population.total_admitted,
            "best_fitness": best,
            "mean_fitness": mean,
            "direction_stats": self.direction_selector.summary(),
        }

        with open(EVOLUTION_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

        logger.info(
            f"[Gen {gen}] {direction.value} | "
            f"elite={len(self.population.elite)} breeding={len(self.population.breeding)} | "
            f"best_fitness={best:.4f} mean={mean:.4f} | "
            f"evaluated={self.population.total_evaluated} admitted={self.population.total_admitted} | "
            f"{elapsed:.1f}s"
        )

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------
    def _save_checkpoint(self, gen: int):
        """存 checkpoint"""
        self.population.save_checkpoint(gen)
        # 同时持久化到 factor library
        all_genomes = (
            self.population.elite
            + self.population.breeding
            + self.population.novelty
        )
        self.storage.add_batch(all_genomes)

    # ------------------------------------------------------------------
    # 最终摘要
    # ------------------------------------------------------------------
    def _final_summary(self) -> Dict:
        w = self.config.fitness_weights
        elite = self.population.elite
        best = max(elite, key=lambda g: g.fitness.score(w)) if elite else None

        summary = {
            "total_generations": self.gen,
            "total_evaluated": self.population.total_evaluated,
            "total_admitted": self.population.total_admitted,
            "elite_count": len(elite),
            "best_expression": best.expression if best else None,
            "best_fitness": best.fitness.score(w) if best else 0.0,
            "best_fitness_detail": best.fitness.to_dict() if best else {},
            "family_diversity": self._family_stats(),
            "direction_stats": self.direction_selector.summary(),
            "elapsed_total": time.time() - self._start_time,
        }

        logger.info(f"\n{'='*60}")
        logger.info("Evolution Complete")
        logger.info(f"{'='*60}")
        logger.info(f"Total evaluated: {summary['total_evaluated']}")
        logger.info(f"Total admitted: {summary['total_admitted']}")
        logger.info(f"Elite count: {summary['elite_count']}")
        if best:
            logger.info(f"Best factor: {best.expression}")
            logger.info(
                f"  Rank IC={best.fitness.mean_rank_ic:.4f}, "
                f"ICIR={best.fitness.rank_icir:.3f}, "
                f"Turnover={best.fitness.turnover:.2f}, "
                f"Monotonicity={best.fitness.monotonicity:.3f}"
            )
        logger.info(f"Total time: {summary['elapsed_total']:.1f}s")

        return summary

    # ------------------------------------------------------------------
    # 从 checkpoint 恢复
    # ------------------------------------------------------------------
    def resume(self, checkpoint_path: Path) -> int:
        """从 checkpoint 恢复，返回恢复的 generation"""
        gen = self.population.load_checkpoint(checkpoint_path)
        self.gen = gen
        self._update_decorrelation_and_fitness()
        logger.info(f"[Engine] resumed from gen {gen}")
        return gen

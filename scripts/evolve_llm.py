"""
第二轮进化：LLM 引导变异

把第一轮结构变异的 top 因子作为父代，注入 fitness 反馈，
调用 LLM 朝 ICIR_STABILITY 和 NOVELTY 两个方向变异。
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from alphalab.alphaminer.config import EvolutionConfig, DEFAULT_FIELDS
from alphalab.alphaminer.direction import EvolutionDirection
from alphalab.alphaminer.fitness import FitnessEvaluator
from alphalab.alphaminer.genome import FactorGenome, FactorFitness
from alphalab.alphaminer.generator import OffspringGenerator
from alphalab.alphaminer.decorrelation import DecorrelationEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)


def run_llm_evolution():
    config = EvolutionConfig.for_horizon_pool(
        horizon=5, pool="000300.SH",
        start_date="20220101", end_date="20240101",
    )

    # 从第一轮结果加载 top 因子
    results_path = Path.home() / ".agilab" / "alphaminer" / "structural_evolution_results.json"
    if not results_path.exists():
        logger.error("请先运行 evolve_structural.py")
        return

    with open(results_path, "r", encoding="utf-8") as f:
        prev = json.load(f)

    # 取前 8 个作为父代
    parents = []
    for item in prev["top_factors"][:8]:
        g = FactorGenome(
            expression=item["expression"],
            origin="seed",
            fitness=FactorFitness(
                mean_rank_ic=item["mean_rank_ic"],
                rank_icir=item["rank_icir"],
                monotonicity=item["monotonicity"],
                turnover=item["turnover"],
                evaluated=True,
            ),
        )
        parents.append(g)
        logger.info(f"  Parent: {g.expression[:55]:>55s} | IC={g.fitness.mean_rank_ic:+.4f} ICIR={g.fitness.rank_icir:+.3f}")

    # 初始化评估器（需要先初始化才能算 elite pool）
    logger.info("\n初始化 FitnessEvaluator...")
    evaluator = FitnessEvaluator(config)

    # 先计算父代的 factor_matrix（用于去相关）
    logger.info("计算父代因子矩阵...")
    for g in parents:
        evaluator.evaluate(g)
        if g.factor_matrix is not None:
            logger.info(f"  {g.expression[:50]:>50s} matrix OK, shape={g.factor_matrix.shape}")

    # 设置精英池
    elite_matrices = {g.hash: g.factor_matrix for g in parents if g.factor_matrix is not None}
    evaluator.set_elite_pool(parents)

    # 初始化去相关引擎
    decorrelation = DecorrelationEngine(corr_threshold=0.7, sample_dates=300)
    decorrelation.set_elite_pool(elite_matrices)

    # 生成器
    generator = OffspringGenerator(config)

    # LLM 变异：两个方向
    directions = [EvolutionDirection.ICIR_STABILITY, EvolutionDirection.NOVELTY]
    all_offspring = []

    logger.info(f"\n=== LLM 变异 ({len(directions)} 方向 × {len(parents)} 父代) ===")
    for direction in directions:
        for parent in parents:
            logger.info(f"\n  方向={direction.value}, 父代={parent.expression[:40]}...")
            try:
                child_expr = generator.llm_mutate(parent, direction)
                if child_expr and child_expr != parent.expression:
                    child = FactorGenome(
                        expression=child_expr,
                        origin="llm_mutation",
                        generation=2,
                        direction=direction.value,
                        lineage=[parent.hash],
                    )
                    all_offspring.append(child)
                    logger.info(f"    -> {child_expr[:60]}")
                else:
                    logger.info(f"    -> (生成失败或重复)")
            except Exception as e:
                logger.warning(f"    -> LLM 调用失败: {e}")

    # LLM 交叉：选不同族因子交叉
    logger.info(f"\n=== LLM 交叉 ===")
    cross_pairs = [
        (parents[0], parents[2]),  # 换手率 × 低波动
        (parents[0], parents[4]),  # 换手率 × 价格位置
        (parents[2], parents[4]),  # 低波动 × 价格位置
        (parents[7], parents[0]),  # ATR × 换手率
    ]
    for a, b in cross_pairs:
        direction = EvolutionDirection.NOVELTY
        logger.info(f"\n  交叉: {a.expression[:30]} × {b.expression[:30]}")
        try:
            child_expr = generator.llm_crossover(a, b, direction)
            if child_expr and child_expr != a.expression and child_expr != b.expression:
                child = FactorGenome(
                    expression=child_expr,
                    origin="llm_crossover",
                    generation=2,
                    direction=direction.value,
                    lineage=[a.hash, b.hash],
                )
                all_offspring.append(child)
                logger.info(f"    -> {child_expr[:60]}")
            else:
                logger.info(f"    -> (生成失败或重复)")
        except Exception as e:
            logger.warning(f"    -> LLM 调用失败: {e}")

    # 去重
    seen = set()
    unique = []
    for g in all_offspring:
        if g.expression not in seen:
            seen.add(g.expression)
            unique.append(g)
    logger.info(f"\n去重后 {len(unique)} 个 LLM 变异体")

    # 评估
    logger.info("\n=== 批量评估 ===")
    results = []
    for i, g in enumerate(unique):
        fitness = evaluator.evaluate(g)
        if fitness.evaluated and fitness.observations > 0:
            # 去相关检查
            if g.factor_matrix is not None:
                ok, max_corr, most_similar = decorrelation.check_admission(g.factor_matrix)
                fitness.max_corr_with_pool = max_corr
            score = fitness.score(config.fitness_weights)
            results.append((g, fitness, score))
            logger.info(
                f"  [{i+1}/{len(unique)}] IC={fitness.mean_rank_ic:+.4f} "
                f"ICIR={fitness.rank_icir:+.3f} "
                f"corr={fitness.max_corr_with_pool:.3f} "
                f"score={score:.4f} | {g.expression[:40]}"
            )

    # 排序
    results.sort(key=lambda x: x[2], reverse=True)

    # 输出 Top
    logger.info(f"\n{'='*80}")
    logger.info(f"LLM 进化 Top 因子 (共 {len(results)} 个)")
    logger.info(f"{'='*80}")
    print(f"\n{'#':>3s} | {'表达式':>65s} | {'RankIC':>8s} | {'ICIR':>6s} | {'单调':>6s} | {'换手':>6s} | {'相关':>6s} | {'Score':>8s} | {'来源':>12s}")
    print("-" * 145)

    top_factors = []
    for rank, (g, f, score) in enumerate(results[:20], 1):
        print(f"{rank:>3d} | {g.expression[:65]:>65s} | {f.mean_rank_ic:>8.4f} | {f.rank_icir:>6.3f} | {f.monotonicity:>6.3f} | {f.turnover:>6.2f} | {f.max_corr_with_pool:>6.3f} | {score:>8.4f} | {g.origin:>12s}")
        top_factors.append({
            "rank": rank,
            "expression": g.expression,
            "mean_rank_ic": f.mean_rank_ic,
            "rank_icir": f.rank_icir,
            "monotonicity": f.monotonicity,
            "turnover": f.turnover,
            "max_corr": f.max_corr_with_pool,
            "score": score,
            "origin": g.origin,
            "direction": g.direction,
            "lineage": g.lineage,
        })

    # 对比种子
    parent_best = max(p.fitness.score(config.fitness_weights) for p in parents)
    evolved_best = results[0][2] if results else 0
    improvement = evolved_best - parent_best
    logger.info(f"\n父代最高 Score: {parent_best:.4f}")
    logger.info(f"LLM 进化最高 Score: {evolved_best:.4f}")
    logger.info(f"提升: {improvement:+.4f}")

    # 找低相关的新因子
    logger.info(f"\n=== 低相关因子 (corr < 0.5) ===")
    low_corr = [(g, f, s) for g, f, s in results if f.max_corr_with_pool < 0.5 and f.rank_icir > 0.15]
    low_corr.sort(key=lambda x: x[2], reverse=True)
    for g, f, s in low_corr[:10]:
        logger.info(f"  corr={f.max_corr_with_pool:.3f} IC={f.mean_rank_ic:+.4f} ICIR={f.rank_icir:+.3f} | {g.expression[:60]}")

    # 保存
    output_path = Path.home() / ".agilab" / "alphaminer" / "llm_evolution_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "parents": [p.to_dict() for p in parents],
            "offspring_generated": len(unique),
            "offspring_evaluated": len(results),
            "parent_best_score": parent_best,
            "evolved_best_score": evolved_best,
            "improvement": improvement,
            "top_factors": top_factors,
            "low_corr_factors": [{
                "expression": g.expression,
                "mean_rank_ic": f.mean_rank_ic,
                "rank_icir": f.rank_icir,
                "max_corr": f.max_corr_with_pool,
                "score": s,
                "origin": g.origin,
            } for g, f, s in low_corr[:10]],
        }, f, ensure_ascii=False, indent=2)
    logger.info(f"\n结果已保存: {output_path}")

    return top_factors, low_corr


if __name__ == "__main__":
    run_llm_evolution()

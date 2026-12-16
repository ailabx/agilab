"""
第一轮进化：纯结构变异搜索

从 5 个种子因子出发，对每个做 10 次结构变异（窗口/算子/字段/截面包裹），
批量评估，找出比种子更好的因子。不调 LLM，纯本地计算。
"""

import logging
import time
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from alphalab.alphaminer.config import EvolutionConfig, DEFAULT_FIELDS
from alphalab.alphaminer.direction import EvolutionDirection
from alphalab.alphaminer.fitness import FitnessEvaluator
from alphalab.alphaminer.genome import FactorGenome
from alphalab.alphaminer.generator import OffspringGenerator
from alphalab.alphaminer.validator import ExpressionValidator

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)


def run_structural_evolution():
    config = EvolutionConfig.for_horizon_pool(
        horizon=5, pool="000300.SH",
        start_date="20220101", end_date="20240101",
    )

    # 种子因子（方向已修正为正向 IC）
    seeds = [
        FactorGenome(expression="cs_rank(-ts_mean(turnover_rate, 5))", origin="seed"),
        FactorGenome(expression="cs_rank(ts_atr(high, low, close, 14) / close)", origin="seed"),
        FactorGenome(expression="cs_rank(-ts_std(ts_return(close, 1), 20))", origin="seed"),
        FactorGenome(expression="cs_rank(-ts_return(close, 10))", origin="seed"),
        FactorGenome(expression="cs_rank(-(close - ts_min(low, 20)) / (ts_max(high, 20) - ts_min(low, 20) + 0.001))", origin="seed"),
    ]

    # 初始化评估器和生成器
    logger.info("初始化 FitnessEvaluator...")
    evaluator = FitnessEvaluator(config)

    # 1. 先评估种子
    logger.info("\n=== 评估种子因子 ===")
    for g in seeds:
        fitness = evaluator.evaluate(g)
        score = fitness.score(config.fitness_weights)
        logger.info(f"  {g.expression[:50]:>50s} | IC={fitness.mean_rank_ic:+.4f} ICIR={fitness.rank_icir:+.3f} Score={score:.4f}")

    # 2. 结构变异
    logger.info("\n=== 结构变异 ===")
    generator = OffspringGenerator(config)
    all_offspring = []

    for seed in seeds:
        for _ in range(15):  # 每个种子 15 次变异
            child_expr = generator.structural_mutate(seed)
            if child_expr and child_expr != seed.expression:
                child = FactorGenome(
                    expression=child_expr,
                    origin="mutation",
                    generation=1,
                    lineage=[seed.hash],
                )
                all_offspring.append(child)

    logger.info(f"生成 {len(all_offspring)} 个结构变异体")

    # 去重
    seen = set()
    unique = []
    for g in all_offspring:
        if g.expression not in seen:
            seen.add(g.expression)
            unique.append(g)
    logger.info(f"去重后 {len(unique)} 个")

    # 3. 批量评估
    logger.info("\n=== 批量评估 ===")
    results = []
    for i, g in enumerate(unique):
        fitness = evaluator.evaluate(g)
        if fitness.evaluated and fitness.observations > 0:
            score = fitness.score(config.fitness_weights)
            results.append((g, fitness, score))
            if (i + 1) % 10 == 0:
                logger.info(f"  进度: {i+1}/{len(unique)}")

    # 4. 排序
    results.sort(key=lambda x: x[2], reverse=True)

    # 5. 输出 Top 20
    logger.info(f"\n{'='*80}")
    logger.info(f"Top 20 因子 (共评估 {len(results)} 个)")
    logger.info(f"{'='*80}")
    print(f"\n{'#':>3s} | {'表达式':>60s} | {'RankIC':>8s} | {'ICIR':>6s} | {'单调':>6s} | {'换手':>6s} | {'Score':>8s} | {'种子':>20s}")
    print("-" * 140)

    # 记录种子表达式用于对比
    seed_exprs = {s.expression: s.hash for s in seeds}

    top_factors = []
    for rank, (g, f, score) in enumerate(results[:20], 1):
        # 找到父代种子
        parent_seed = ""
        for s_expr, s_hash in seed_exprs.items():
            if s_hash in g.lineage:
                parent_seed = s_expr[:20]
                break

        print(f"{rank:>3d} | {g.expression[:60]:>60s} | {f.mean_rank_ic:>8.4f} | {f.rank_icir:>6.3f} | {f.monotonicity:>6.3f} | {f.turnover:>6.2f} | {score:>8.4f} | {parent_seed:>20s}")
        top_factors.append({
            "rank": rank,
            "expression": g.expression,
            "mean_rank_ic": f.mean_rank_ic,
            "rank_icir": f.rank_icir,
            "monotonicity": f.monotonicity,
            "turnover": f.turnover,
            "score": score,
            "lineage": g.lineage,
        })

    # 6. 与种子对比
    seed_scores = []
    for g in seeds:
        if g.fitness.evaluated:
            seed_scores.append(g.fitness.score(config.fitness_weights))

    best_seed_score = max(seed_scores) if seed_scores else 0
    best_evolved_score = results[0][2] if results else 0
    improvement = best_evolved_score - best_seed_score

    logger.info(f"\n种子最高 Score: {best_seed_score:.4f}")
    logger.info(f"进化最高 Score: {best_evolved_score:.4f}")
    logger.info(f"提升: {improvement:+.4f}")

    # 7. 保存结果
    output_path = Path.home() / ".agilab" / "alphaminer" / "structural_evolution_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "config": {"horizon": 5, "pool": "000300.SH", "start": "20220101", "end": "20240101"},
            "seeds_evaluated": len(seeds),
            "offspring_generated": len(unique),
            "offspring_evaluated": len(results),
            "best_seed_score": best_seed_score,
            "best_evolved_score": best_evolved_score,
            "improvement": improvement,
            "top_factors": top_factors,
        }, f, ensure_ascii=False, indent=2)
    logger.info(f"\n结果已保存: {output_path}")

    # 返回 top factors 供下一步使用
    return top_factors, results


if __name__ == "__main__":
    top_factors, all_results = run_structural_evolution()

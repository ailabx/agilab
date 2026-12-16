"""
验证新 fitness（v2：正交化 IC 核心）的排序变化

用之前的全部因子（5 种子 + 32 结构变异 + 20 LLM 变异）重评估：
  1. 先用原始指标评估全部因子
  2. 按旧 score 选出 top 精英池
  3. 重建精英正交链
  4. 对全部因子计算正交化后的 ortho_ic / ortho_icir
  5. 对比新旧排名变化

预期：
  - price_position（独立 IC 0.002）应跌出前列
  - turnover_zscore_smooth（独立 IC 0.037）应显著上升
  - 高相关的同族变体（corr > 0.85）应被压下去
"""

import json
import logging
import time
from pathlib import Path

import pandas as pd

from alphalab.alphaminer.config import EvolutionConfig
from alphalab.alphaminer.fitness import FitnessEvaluator
from alphalab.alphaminer.genome import FactorGenome

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    config = EvolutionConfig.for_horizon_pool(
        horizon=5, pool="000300.SH",
        start_date="20220101", end_date="20240101",
    )

    # 收集全部因子：种子 + 结构变异 + LLM 变异
    all_factors = {}

    # 1. 种子因子
    seeds = [
        "cs_rank(-ts_mean(turnover_rate, 5))",
        "cs_rank(ts_atr(high, low, close, 14) / close)",
        "cs_rank(-ts_std(ts_return(close, 1), 20))",
        "cs_rank(-ts_return(close, 10))",
        "cs_rank(-(close - ts_min(low, 20)) / (ts_max(high, 20) - ts_min(low, 20) + 0.001))",
    ]
    for expr in seeds:
        all_factors[expr] = FactorGenome(expression=expr, origin="seed")

    # 2. 结构变异结果
    struct_path = Path.home() / ".agilab" / "alphaminer" / "structural_evolution_results.json"
    if struct_path.exists():
        with open(struct_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data.get("top_factors", []):
            expr = item["expression"]
            if expr not in all_factors:
                all_factors[expr] = FactorGenome(expression=expr, origin="structural_mutation")

    # 3. LLM 变异结果
    llm_path = Path.home() / ".agilab" / "alphaminer" / "llm_evolution_results.json"
    if llm_path.exists():
        with open(llm_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data.get("top_factors", []):
            expr = item["expression"]
            if expr not in all_factors:
                all_factors[expr] = FactorGenome(expression=expr, origin=item.get("origin", "llm"))

    genomes = list(all_factors.values())
    logger.info(f"共 {len(genomes)} 个因子待重评估")

    # 初始化评估器
    evaluator = FitnessEvaluator(config)

    # Phase 1: 原始指标评估（无精英池，全部 ortho 未评估，退化为原始 IC 评分）
    logger.info(f"\n{'='*70}")
    logger.info("Phase 1: 原始指标评估")
    logger.info(f"{'='*70}")
    t0 = time.time()
    phase1_results = []
    for i, g in enumerate(genomes):
        fitness = evaluator.evaluate(g)
        if fitness.evaluated and fitness.observations > 0:
            phase1_results.append(g)
        if (i + 1) % 20 == 0:
            logger.info(f"  进度: {i+1}/{len(genomes)}")
    logger.info(f"Phase 1 完成: {len(phase1_results)}/{len(genomes)} 有效, 耗时 {time.time()-t0:.0f}s")

    # Phase 2: 按 v1 逻辑（原始 score）选出 top 10 作为精英池
    # v1 score 近似：ICIR 加权
    def v1_score(f):
        if not f.evaluated:
            return -999
        return abs(f.rank_icir) * 0.35 + abs(f.mean_rank_ic) * 0.20 + f.monotonicity * 0.15

    phase1_results.sort(key=lambda g: v1_score(g.fitness), reverse=True)
    elite = phase1_results[:10]
    logger.info(f"\n精英池（v1 排序 top10）:")
    for g in elite:
        f = g.fitness
        logger.info(f"  IC={f.mean_rank_ic:+.4f} ICIR={f.rank_icir:+.3f} | {g.expression[:55]}")

    # Phase 3: 建立精英正交链
    logger.info(f"\n{'='*70}")
    logger.info("Phase 3: 建立精英正交链")
    logger.info(f"{'='*70}")
    evaluator.set_elite_pool(elite)

    # Phase 4: 对全部因子重评估（这次带正交化）
    logger.info(f"\n{'='*70}")
    logger.info("Phase 4: 正交化重评估全部因子")
    logger.info(f"{'='*70}")
    t1 = time.time()
    phase2_results = []
    for i, g in enumerate(phase1_results):
        fitness = evaluator.evaluate(g)  # 重新评估，这次 ortho_evaluated=True
        phase2_results.append(g)
        if (i + 1) % 20 == 0:
            logger.info(f"  进度: {i+1}/{len(phase1_results)}")
    logger.info(f"Phase 4 完成, 耗时 {time.time()-t1:.0f}s")

    # Phase 5: 对比新旧排名
    logger.info(f"\n{'='*70}")
    logger.info("Phase 5: 新旧排名对比")
    logger.info(f"{'='*70}")

    # v2 score 排序
    phase2_results.sort(key=lambda g: g.fitness.score(config.fitness_weights), reverse=True)

    print(f"\n新 fitness (v2) 排序 - Top 25:")
    print(f"{'#':>3s} | {'ortho_ic':>8s} | {'ortho_icir':>10s} | {'原始IC':>7s} | {'相关':>6s} | {'换手':>6s} | {'v2分':>7s} | {'表达式':>60s}")
    print("-" * 130)
    for rank, g in enumerate(phase2_results[:25], 1):
        f = g.fitness
        print(f"{rank:>3d} | {f.ortho_ic:>+8.4f} | {f.ortho_icir:>+10.3f} | {f.mean_rank_ic:>+7.4f} | {f.max_corr_with_pool:>6.3f} | {f.turnover:>6.2f} | {f.score(config.fitness_weights):>7.4f} | {g.expression[:60]:>60s}")

    # v1 score 排序（对比）
    v1_ranked = sorted(phase2_results, key=lambda g: v1_score(g.fitness), reverse=True)
    v1_rank = {g.expression: i + 1 for i, g in enumerate(v1_ranked)}
    v2_rank = {g.expression: i + 1 for i, g in enumerate(phase2_results)}

    # 排名变化最大的因子
    print(f"\n排名跃升最大（v2 相对 v1）:")
    changes = []
    for g in phase2_results:
        old_r = v1_rank[g.expression]
        new_r = v2_rank[g.expression]
        changes.append((old_r - new_r, old_r, new_r, g))
    changes.sort(key=lambda x: -x[0])
    for delta, old_r, new_r, g in changes[:8]:
        f = g.fitness
        print(f"  ↑{delta:>3d} 名 ({old_r} → {new_r}): ortho_ic={f.ortho_ic:+.4f} corr={f.max_corr_with_pool:.3f} | {g.expression[:50]}")

    print(f"\n排名下跌最大（v2 相对 v1）:")
    changes.sort(key=lambda x: x[0])
    for delta, old_r, new_r, g in changes[:8]:
        f = g.fitness
        print(f"  ↓{abs(delta):>3d} 名 ({old_r} → {new_r}): ortho_ic={f.ortho_ic:+.4f} corr={f.max_corr_with_pool:.3f} | {g.expression[:50]}")

    # 验证预期
    print(f"\n{'='*70}")
    print("预期验证")
    print(f"{'='*70}")
    target_up = "cs_scale(ts_zscore(-ts_ema(turnover_rate, 5), 10))"
    target_down = "cs_rank(-(close - ts_min(low, 20)) / (ts_max(high, 20) - ts_min(low, 20) + 0.001))"

    for g in phase2_results:
        if target_up in g.expression:
            print(f"turnover_zscore_smooth: v1 rank={v1_rank[g.expression]}, v2 rank={v2_rank[g.expression]}, ortho_ic={g.fitness.ortho_ic:+.4f} {'✓ 符合预期' if v2_rank[g.expression] < v1_rank[g.expression] else '✗ 不符预期'}")
        if target_down in g.expression and g.origin == "seed":
            print(f"price_position:        v1 rank={v1_rank[g.expression]}, v2 rank={v2_rank[g.expression]}, ortho_ic={g.fitness.ortho_ic:+.4f} {'✓ 符合预期' if v2_rank[g.expression] > v1_rank[g.expression] else '✗ 不符预期'}")

    # 保存结果
    output_path = Path.home() / ".agilab" / "alphaminer" / "fitness_v2_validation.json"
    out = []
    for g in phase2_results:
        f = g.fitness
        out.append({
            "expression": g.expression,
            "origin": g.origin,
            "v1_rank": v1_rank[g.expression],
            "v2_rank": v2_rank[g.expression],
            "mean_rank_ic": f.mean_rank_ic,
            "rank_icir": f.rank_icir,
            "ortho_ic": f.ortho_ic,
            "ortho_icir": f.ortho_icir,
            "max_corr": f.max_corr_with_pool,
            "turnover": f.turnover,
            "tradability": f.tradability,
            "v2_score": f.score(config.fitness_weights),
        })
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    logger.info(f"\n结果已保存: {output_path}")


if __name__ == "__main__":
    main()

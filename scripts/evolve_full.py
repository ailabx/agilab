"""
完整进化引擎运行：定向变异（跨领域 immigration）+ 定向淘汰（依赖聚类）

初始种群：v2 验证通过的 9 个因子 + 5 个经典种子（20 个）
跑若干代，观察：
  1. 族多样性是否扩大（family_diversity）
  2. 独立 IC 是否提升（elite ortho_ic 分布）
  3. 冗余因子是否被聚类淘汰
"""

import json
import logging
import time
from pathlib import Path

from alphalab.alphaminer.config import EvolutionConfig
from alphalab.alphaminer.engine import EvolutionEngine
from alphalab.alphaminer.genome import FactorGenome

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

# 初始种群：v2 通过门槛的因子（fitness_v2_final.json 里的 passes=True）+ 经典种子
PASS_V2 = [
    "cs_scale(-ts_ema(turnover_rate, 5))",
    "cs_rank(-(close - ts_min(low, 40)) / (ts_max(high, 15) - ts_min(low, 40) + 0.001))",
    "cs_scale(-ts_mad(ts_delta(close, 1), 20))",
    "cs_rank(-ts_std(ts_return(close, 1), 20))",
    "cs_rank(ts_skew(cs_scale(-ts_ema(turnover_rate, 5)) * ((close - ts_min(low, 20)) / (ts_max(high, 20) - ts_min(low, 20) + 0.001)), 20))",
    "cs_scale(ts_zscore(-ts_ema(turnover_rate, 5), 10))",
    # ATR 族（独立分量反预测，但作为进化材料保留一个）
    "cs_rank(ts_atr(high, low, close, 14) / close)",
]

SEEDS_EXTRA = [
    # 量价交互（跨领域种子）
    "cs_rank(-ts_corr(close, volume, 20))",
    # 量比异动（流动性冲击种子，IC 为负翻转）
    "cs_rank(ts_zscore(volume_ratio, 10))",
    # 估值动量种子
    "cs_rank(-ts_delta(pe_ttm, 20))",
    # 波动率结构种子（短长期比，IC 为负翻转）
    "cs_rank(ts_std(ts_return(close, 1), 20) / ts_std(ts_return(close, 1), 5))",
    # 成交额偏度种子
    "cs_rank(ts_skew(amount, 20))",
    # 财务动量种子
    "cs_rank(-ts_delta(netprofit_yoy, 60))",
]


def main():
    config = EvolutionConfig.for_horizon_pool(
        horizon=5, pool="000300.SH",
        start_date="20220101", end_date="20240101",
        experiment_name="evolve_v2",
    )
    # 每代产出批量（评估 ~3s/因子，8-10 个/代 → 单代 ~40s）
    config.candidate_size = 10      # 每代 10 个子代（LLM 4 + 结构 6）
    config.eval_batch_size = 20
    config.elite_size = 10
    config.breeding_size = 20
    config.novelty_size = 10
    config.immigration_interval = 3   # 每 3 代一次跨领域注入
    config.immigration_count = 6      # 每次注入 6 个
    config.checkpoint_interval = 100  # 本次不落盘 checkpoint，只看行为

    seeds = [FactorGenome(expression=e, origin="seed") for e in PASS_V2 + SEEDS_EXTRA]
    logger.info(f"初始种群: {len(seeds)} 个因子（{len(PASS_V2)} 通过 v2 + {len(SEEDS_EXTRA)} 跨领域种子）")

    engine = EvolutionEngine(config, seed_factors=seeds)

    t0 = time.time()
    summary = engine.run(generations=9)  # 跑 9 代（gen 0-8）
    elapsed = time.time() - t0

    print(f"\n{'='*70}")
    print(f"进化完成: {elapsed/60:.1f} 分钟")
    print(f"{'='*70}")
    print(f"总评估: {summary['total_evaluated']}")
    print(f"总入池: {summary['total_admitted']}")
    print(f"精英池: {summary['elite_count']}")
    print(f"\n族多样性: {summary['family_diversity']}")

    # 最终精英池明细
    print(f"\n最终精英池:")
    w = config.fitness_weights
    fam = EvolutionEngine._classify_family
    for i, g in enumerate(engine.population.elite, 1):
        f = g.fitness
        direction = 1.0 if f.mean_rank_ic >= 0 else -1.0
        print(f"  {i:>2d}. [{fam(g.expression):>14s}] oIC={f.ortho_ic*direction:+.4f} "
              f"corr={f.max_corr_with_pool:.3f} score={f.score(w):.3f} gen={g.generation} | {g.expression[:52]}")

    # 繁殖池族分布
    print(f"\n繁殖池 ({len(engine.population.breeding)}) 族分布:")
    fams = {}
    for g in engine.population.breeding:
        k = fam(g.expression)
        fams[k] = fams.get(k, 0) + 1
    print(f"  {fams}")

    # 方向统计
    print(f"\n方向统计:")
    for d, s in summary["direction_stats"].items():
        if s["attempts"] > 0:
            print(f"  {d:>20s}: {s['attempts']} 次, 命中率 {s['hit_rate']:.0%}, 平均增益 {s['mean_gain']:+.4f}")

    # 保存结果
    out = {
        "elapsed_minutes": elapsed / 60,
        "summary": {k: v for k, v in summary.items() if k != "best_fitness_detail"},
        "elite": [g.to_dict() for g in engine.population.elite],
        "breeding_family": fams,
    }
    path = Path.home() / ".agilab" / "alphaminer" / "evolution_run_v2.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n结果已保存: {path}")


if __name__ == "__main__":
    main()

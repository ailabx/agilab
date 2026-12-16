"""进化引擎重跑（引擎修复后第一轮完整挖掘）。

背景：昨天 9 代进化跑在轴向 bug 引擎上——LLM 变异注入的 fitness 反馈
（IC/ICIR/相关性）全是错误数值，进化方向整个是瞎的。本轮全部重来：

  - 初始种群：修复后重估通过的 5 因子 + 修复后翻身/变强的族种子
  - 引擎：修复后的 ExpressionEngine（60 算子 + 50 单测护栏）
  - 评估区间：2022-2024（in-sample），与昨日口径一致便于对照
  - 15 代 + 每 3 代跨领域 immigration

预期与昨日的关键差异：
  - ATR 族（修复后 IC -0.064 最强族）作为一等种子参与变异
  - 量价背离符号已修正（-ts_corr 为正确方向）
  - fitness 反馈数值可信 → LLM 变异方向有效

用法：
    PYTHONPATH=/e/agilab python scripts/evolve_postfix.py
    PYTHONPATH=/e/agilab python scripts/evolve_postfix.py --generations 15 --pool 000300.SH
"""

import argparse
import json
import logging
import time
from pathlib import Path

from alphalab.alphaminer.config import EvolutionConfig
from alphalab.alphaminer.engine import EvolutionEngine
from alphalab.alphaminer.genome import FactorGenome

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 初始种群（全部来自修复后引擎的重估结果）
# ---------------------------------------------------------------------------

# 修复后通过 v2 门槛的 5 因子（fitness_v2_post_fix.json 的 passes=True）
PASS_V2_POSTFIX = [
    # 独立 IC 0.086，turnover 族最强
    "cs_rank(-ts_mean(turnover_rate, 10))",
    # 独立 IC 0.031，低波动族
    "cs_rank(-ts_std(ts_return(close, 1), 20))",
    # 独立 IC 0.019，corr 0.16 低相关
    "cs_rank(signedpower(-(close - ts_min(low, 40)) / (ts_max(high, 15) - ts_min(low, 40) + 0.001), 2.0))",
    # 独立 IC 0.014，高低点时序结构
    "cs_rank(-ts_argmax(high, 40) / 28.0 + ts_argmin(low, 40) / 28.0)",
    # 独立 IC 0.010，corr 0.19
    "cs_scale(-ts_skew(ts_return(close, 5), 20))",
]

# 修复后重估发现翻身/变强的族（进化材料）
STRONG_FAMILIES_POSTFIX = [
    # ATR 族：修复后 IC -0.064（取反即最强族），族内无冗余维度（昨日已验证）
    "cs_rank(-ts_atr(high, low, close, 14) / close)",
    # turnover 短窗备援（IC 0.061）
    "cs_rank(-ts_mean(turnover_rate, 3))",
    # 量价背离：修复后符号修正（IC -0.022 → 取负方向）
    "cs_rank(-ts_corr(close, volume, 20))",
]

# 跨领域种子（immigration 主题外的初始多样性）
SEEDS_CROSS_DOMAIN = [
    # 量比异动
    "cs_rank(ts_zscore(volume_ratio, 10))",
    # 波动率结构（短长期比）
    "cs_rank(-ts_std(ts_return(close, 1), 20) / ts_std(ts_return(close, 1), 5))",
    # 成交额偏度
    "cs_rank(ts_skew(amount, 20))",
    # 估值动量
    "cs_rank(-ts_delta(pe_ttm, 20))",
    # 财务动量
    "cs_rank(-ts_delta(netprofit_yoy, 60))",
    # 基本面水平（昨日验证不受 bug 影响）
    "cs_rank(-pe_ttm)",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=15)
    parser.add_argument("--pool", type=str, default="000300.SH")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--candidate-size", type=int, default=10)
    args = parser.parse_args()

    config = EvolutionConfig.for_horizon_pool(
        horizon=args.horizon, pool=args.pool,
        start_date="20220101", end_date="20240101",
        experiment_name=f"evolve_postfix_h{args.horizon}_{args.pool[:6]}",
    )
    # Holdout 样本外验证门（防 in-sample 过拟合入池）：
    # 挖子在 2022-2024，收子在 2025-2026
    config.holdout_start_date = "20250101"
    config.holdout_end_date = "20261113"
    config.min_holdout_ortho_ic = 0.005
    config.candidate_size = args.candidate_size
    config.eval_batch_size = 20
    config.elite_size = 10
    config.breeding_size = 20
    config.novelty_size = 10
    config.immigration_interval = 3
    config.immigration_count = 6
    config.checkpoint_interval = 100

    seeds = [FactorGenome(expression=e, origin="seed") for e in
             PASS_V2_POSTFIX + STRONG_FAMILIES_POSTFIX + SEEDS_CROSS_DOMAIN]
    logger.info(
        f"初始种群: {len(seeds)} 个因子"
        f"（{len(PASS_V2_POSTFIX)} 修复后通过 v2 + {len(STRONG_FAMILIES_POSTFIX)} 强族种子"
        f" + {len(SEEDS_CROSS_DOMAIN)} 跨领域）"
    )

    engine = EvolutionEngine(config, seed_factors=seeds)

    t0 = time.time()
    summary = engine.run(generations=args.generations)
    elapsed = time.time() - t0

    print(f"\n{'='*70}")
    print(f"进化完成（修复后引擎）: {elapsed/60:.1f} 分钟")
    print(f"{'='*70}")
    print(f"总评估: {summary['total_evaluated']}")
    print(f"总入池: {summary['total_admitted']}")
    print(f"精英池: {summary['elite_count']}")
    print(f"\n族多样性: {summary['family_diversity']}")

    print(f"\n最终精英池:")
    w = config.fitness_weights
    fam = EvolutionEngine._classify_family
    for i, g in enumerate(engine.population.elite, 1):
        f = g.fitness
        direction = 1.0 if f.mean_rank_ic >= 0 else -1.0
        print(f"  {i:>2d}. [{fam(g.expression):>14s}] oIC={f.ortho_ic*direction:+.4f} "
              f"corr={f.max_corr_with_pool:.3f} score={f.score(w):.3f} gen={g.generation} | {g.expression[:52]}")

    fams = {}
    for g in engine.population.breeding:
        k = fam(g.expression)
        fams[k] = fams.get(k, 0) + 1
    print(f"\n繁殖池 ({len(engine.population.breeding)}) 族分布:")
    print(f"  {fams}")

    print(f"\n方向统计:")
    for d, s in summary["direction_stats"].items():
        if s["attempts"] > 0:
            print(f"  {d:>20s}: {s['attempts']} 次, 命中率 {s['hit_rate']:.0%}, 平均增益 {s['mean_gain']:+.4f}")

    out = {
        "elapsed_minutes": elapsed / 60,
        "engine_fixed": True,
        "summary": {k: v for k, v in summary.items() if k != "best_fitness_detail"},
        "elite": [g.to_dict() for g in engine.population.elite],
        "breeding_family": fams,
    }
    path = Path.home() / ".agilab" / "alphaminer" / "evolution_run_postfix.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n结果已保存: {path}")


if __name__ == "__main__":
    main()

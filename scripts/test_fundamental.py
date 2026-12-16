"""
基本面因子在 h=5 CSI300 上有没有用？

用当前进化引擎的精英池（evolution_run_v2.json 的 10 个精英）做正交化基准，
评估 15 个基本面因子变体：估值水平 / 质量水平 / 成长水平 / 估值动量 / 基本面动量 / 交互。

报告：原始 IC / ICIR / 正交化独立 IC / 与池相关性
"""

import json
import logging
from pathlib import Path

from alphalab.alphaminer.config import EvolutionConfig
from alphalab.alphaminer.fitness import FitnessEvaluator
from alphalab.alphaminer.genome import FactorGenome

logging.basicConfig(level=logging.WARNING)

config = EvolutionConfig.for_horizon_pool(
    horizon=5, pool="000300.SH", start_date="20220101", end_date="20240101",
)

# 1. 重建精英池（复算矩阵）
run = json.loads(
    (Path.home() / ".agilab" / "alphaminer" / "evolution_run_v2.json").read_text(encoding="utf-8")
)
elite_genomes = [FactorGenome.from_dict(d) for d in run["elite"]]

evaluator = FitnessEvaluator(config)
for g in elite_genomes:
    evaluator.evaluate(g)
evaluator.set_elite_pool(elite_genomes)
# 二次评估让精英 ortho 生效（镜像 engine 的回填逻辑），链序更真实
for g in elite_genomes:
    evaluator.evaluate(g)
evaluator.set_elite_pool(elite_genomes)

# 2. 基本面测试集
TESTS = [
    # --- 估值水平 ---
    ("PE水平(低PE)",     "cs_rank(-pe_ttm)"),
    ("PB水平(低PB)",     "cs_rank(-pb)"),
    ("EP(盈利收益率)",   "cs_rank(eps / close)"),
    ("BP(账面市值比)",   "cs_rank(bps / close)"),
    # --- 质量水平 ---
    ("ROE水平",          "cs_rank(roe)"),
    ("低杠杆",           "cs_rank(-debt_to_assets)"),
    # --- 成长水平 ---
    ("净利润同比",       "cs_rank(netprofit_yoy)"),
    ("营收同比",         "cs_rank(revenue_yoy)"),
    # --- 估值动量 ---
    ("PE动量20d",        "cs_rank(-ts_delta(pe_ttm, 20))"),
    ("PE动量60d",        "cs_rank(-ts_delta(pe_ttm, 60))"),
    ("PB动量60d",        "cs_rank(-ts_delta(pb, 60))"),
    # --- 基本面动量（财报日跳变，纯盈利驱动）---
    ("ROE变化60d",       "cs_rank(ts_delta(roe, 60))"),
    ("净利增速变化60d",  "cs_rank(ts_delta(netprofit_yoy, 60))"),
    ("营收增速变化60d",  "cs_rank(ts_delta(revenue_yoy, 60))"),
    # --- 交互：估值×流动性 ---
    ("EP×低换手",        "cs_rank(eps / close * -ts_mean(turnover_rate, 20))"),
]

w = config.fitness_weights
print(f"\n精英池基准: {len(elite_genomes)} 个因子（换手率/价格位置/量价交叉族）")
print(f"\n{'类别':>10s} | {'因子':>16s} | {'原始IC':>8s} | {'ICIR':>6s} | {'独立IC':>8s} | {'与池相关':>8s} | {'换手':>5s} | 判定")
print("-" * 100)

GROUPS = {
    "PE水平(低PE)": "估值水平", "PB水平(低PB)": "估值水平", "EP(盈利收益率)": "估值水平", "BP(账面市值比)": "估值水平",
    "ROE水平": "质量水平", "低杠杆": "质量水平",
    "净利润同比": "成长水平", "营收同比": "成长水平",
    "PE动量20d": "估值动量", "PE动量60d": "估值动量", "PB动量60d": "估值动量",
    "ROE变化60d": "基本面动量", "净利增速变化60d": "基本面动量", "营收增速变化60d": "基本面动量",
    "EP×低换手": "交互",
}

results = []
for name, expr in TESTS:
    g = FactorGenome(expression=expr, origin="test")
    f = evaluator.evaluate(g)
    direction = 1.0 if f.mean_rank_ic >= 0 else -1.0
    aligned = f.ortho_ic * direction if f.ortho_evaluated else f.mean_rank_ic
    # 判定：独立 IC 达标 + 相关性低 → 有组合增量价值
    if abs(f.mean_rank_ic) < 0.003:
        verdict = "✗ 无信号"
    elif abs(aligned) >= 0.01 and f.max_corr_with_pool < 0.5:
        verdict = "✓ 有增量价值"
    elif abs(aligned) >= 0.01:
        verdict = "△ 有信号但相关"
    else:
        verdict = "△ 信号太弱"
    results.append((name, f, aligned, verdict))
    print(f"{GROUPS[name]:>10s} | {name:>16s} | {f.mean_rank_ic:>+8.4f} | {f.rank_icir:>+6.3f} | {aligned:>+8.4f} | {f.max_corr_with_pool:>8.3f} | {f.turnover:>5.2f} | {verdict}")

# 3. 分组汇总
print(f"\n--- 分组平均 ---")
from collections import defaultdict
by_group = defaultdict(list)
for name, f, aligned, v in results:
    by_group[GROUPS[name]].append((f, aligned))
for grp, items in by_group.items():
    mean_ic = sum(abs(f.mean_rank_ic) for f, _ in items) / len(items)
    mean_ortho = sum(abs(a) for _, a in items) / len(items)
    mean_corr = sum(f.max_corr_with_pool for f, _ in items) / len(items)
    print(f"  {grp:>10s}: 平均|原始IC|={mean_ic:.4f}, 平均|独立IC|={mean_ortho:.4f}, 平均相关={mean_corr:.3f}")

# 4. 关键对比：对组合的增量价值 = 独立IC，不是原始IC
print(f"\n--- 结论数据 ---")
useful = [(n, f, a) for n, f, a, v in results if v == "✓ 有增量价值"]
useful.sort(key=lambda x: -abs(x[2]))
print(f"有增量价值（独立IC>=0.01 且 相关<0.5）的因子: {len(useful)}/{len(results)}")
for n, f, a in useful:
    print(f"  {n}: 独立IC={a:+.4f}, 与池相关={f.max_corr_with_pool:.3f}")

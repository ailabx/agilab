"""
自进化因子挖掘 - 使用示例

用法:
    python -m scripts.evolve_demo                    # 默认 h=5, pool=000905.SH
    python -m scripts.evolve_demo --horizon 20 --pool 000852.SH
    python -m scripts.evolve_demo --generations 100
"""

import argparse
import logging
import sys

from alphalab.alphaminer import EvolutionConfig, EvolutionEngine


def main():
    parser = argparse.ArgumentParser(description="AlphaMiner 自进化因子挖掘")
    parser.add_argument("--horizon", type=int, default=5, help="预测周期 (默认 5)")
    parser.add_argument("--pool", type=str, default="000905.SH", help="因子池 (默认 中证500)")
    parser.add_argument("--start", type=str, default="20200101", help="评估起始日期")
    parser.add_argument("--end", type=str, default="20240101", help="评估截止日期")
    parser.add_argument("--generations", type=int, default=50, help="进化代数")
    parser.add_argument("--population", type=int, default=200, help="种群大小")
    parser.add_argument("--experiment", type=str, default="default", help="实验名")
    parser.add_argument("--resume", type=str, default=None, help="从 checkpoint 恢复")
    parser.add_argument("--verbose", action="store_true", help="详细日志")
    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )

    config = EvolutionConfig.for_horizon_pool(
        horizon=args.horizon,
        pool=args.pool,
        start_date=args.start,
        end_date=args.end,
        experiment_name=args.experiment,
    )
    config.generations = args.generations
    config.population_size = args.population

    engine = EvolutionEngine(config)

    if args.resume:
        from pathlib import Path
        engine.resume(Path(args.resume))

    summary = engine.run()

    print("\n" + "=" * 60)
    print("Evolution Summary")
    print("=" * 60)
    for k, v in summary.items():
        if k == "direction_stats":
            print(f"\nDirection Statistics:")
            for dir_name, stats in v.items():
                print(f"  {dir_name}: attempts={stats['attempts']}, "
                      f"hit_rate={stats['hit_rate']:.2%}, "
                      f"mean_gain={stats['mean_gain']:.4f}")
        elif k == "best_fitness_detail":
            print(f"\nBest Factor Fitness:")
            for fk, fv in v.items():
                print(f"  {fk}: {fv}")
        else:
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

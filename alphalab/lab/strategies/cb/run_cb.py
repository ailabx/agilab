"""
可转债 TOML 策略运行器：TOML → CBDataProvider → Engine → 报告

用法（在 E:/agilab 项目根目录下）：
    python alphalab/lab/strategies/cb/run_cb.py alphalab/lab/strategies/cb/cb_double_low_v1.toml
    python alphalab/lab/strategies/cb/run_cb.py <toml> --output-dir reports/

设计（复用 lab 的因子引擎与回测引擎，与 run_strategy.py 同构）：
1. CBDataProvider 消费 cb_bars + cb_share(PIT) + daily_bars(正股)，
   预计算 double_low / premium_rate / stk_mom20 等因子列注入行情长表；
2. Engine 的 ExpressionEvaluator 对引用这些列名的表达式直接命中列、
   跳过重算（列名即因子名）；
3. 复用 alphalab.backtest 的 Engine / PerformanceOne / print_report；
4. TOML 域约定（与 etf 轮动策略 TOML 一致，多 [universe] 动态池支持）：
   [universe] symbols 留空 = 全市场动态池（provider 按日期给出当日上市券）
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path
from typing import Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alphalab.backtest.engine import Engine  # noqa: E402
from alphalab.backtest.performance import PerformanceOne  # noqa: E402
from alphalab.backtest.strategy import StrategyConfig  # noqa: E402
from alphalab.lab.strategies.cb.provider import CBDataProvider  # noqa: E402
from alphalab.lab.strategies.run_strategy import print_report  # noqa: E402

# provider 预计算的因子列名（表达式里可直接引用）
_FACTOR_COLUMNS = {
    "conv_value", "premium_rate", "double_low", "double_low_rank",
    "stk_mom20", "stk_rank20", "cb_turnover", "cb_vol_rank", "bond_age",
}


# ---------------------------------------------------------------------------
# TOML → StrategyConfig
# ---------------------------------------------------------------------------

def load_cb_toml(path: str | Path) -> tuple[StrategyConfig, dict, dict]:
    """读取可转债策略 TOML，返回 (config, 原始 dict, provider 参数)"""
    with open(path, "rb") as f:
        data = tomllib.load(f)

    ident = data.get("id", {})
    universe = data.get("universe", {})
    signal = data.get("signal", {})
    weight = data.get("weight", {})
    rebalance = data.get("rebalance", {})
    bt = data.get("backtest", {})

    config = StrategyConfig()
    config.id = ident.get("name", Path(path).stem)
    config.name = ident.get("name", Path(path).stem)
    config.description = ident.get("description", "")
    config.symbols = universe.get("symbols", [])  # 留空 = 全市场动态池
    config.start_date = bt.get("start_date", "20200101")
    config.end_date = bt.get("end_date", "")
    config.benchmark = bt.get("benchmark", "511380.SH")
    config.buy_rules = signal.get("buy_rules", [])
    config.sell_rules = signal.get("sell_rules", [])
    config.buy_at_least_count = signal.get("buy_at_least_count", 1)
    config.sell_at_least_count = signal.get("sell_at_least_count", 1)
    config.order_by = signal.get("order_by", "")
    config.order_by_topk = signal.get("order_by_topk", 10)
    config.order_by_topk_buffer = signal.get("order_by_topk_buffer", 2)
    config.order_by_topk_strict = signal.get("order_by_topk_strict", True)
    config.period = rebalance.get("period", "RunMonthly")
    if config.period == "RunEveryNdays":
        config.add_parameter("n_days", rebalance.get("n_days", 5))
    config.weight = weight.get("method", "WeightEqually")
    config.weight_params = {k: v for k, v in weight.items() if k != "method"}
    config.capital = bt.get("capital", 1000000.0)
    config.commission = bt.get("commission", 0.0005)
    config.add_parameter("rebalance_threshold", rebalance.get("threshold", 0.05))

    # 表达式预处理: 引用预计算因子列时去掉函数壳
    # （历史 TOML 习惯写 double_low() / stk_mom20()，列已注入直接用列名）
    def _simplify(expr: str) -> str:
        if not expr:
            return expr
        for col in _FACTOR_COLUMNS:
            expr = re.sub(rf"{col}\(\s*\)", col, expr)
        return expr

    config.buy_rules = [_simplify(r) for r in config.buy_rules]
    config.sell_rules = [_simplify(r) for r in config.sell_rules]
    if config.order_by:
        config.order_by = _simplify(config.order_by)

    # provider 参数（[universe] 下的过滤口径）
    provider_params = {
        "min_price": universe.get("min_price", 60.0),
        "min_amount_wan": universe.get("min_amount_wan", 500.0),
        "warmup_days": universe.get("warmup_days", 40),
    }
    return config, data, provider_params


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def run_cb_strategy(toml_path: str | Path, output_dir: Optional[str] = None) -> dict:
    config, toml_data, provider_params = load_cb_toml(toml_path)

    provider = CBDataProvider(**provider_params)

    # 预加载一次行情以确定全市场动态池（engine.run 会再 load，走 provider 缓存）
    print("预计算可转债截面因子（首次较慢）...")
    df = provider.load_bars(config.symbols or [], config.start_date, config.end_date)
    pool_union = sorted(df["symbol"].unique().tolist())
    config.symbols = pool_union
    print(f"券池（动态全市场）: {len(pool_union)} 只，"
          f"{df['date'].min()} ~ {df['date'].max()}")

    engine = Engine(data_provider=provider)
    engine.run(config)

    perf = PerformanceOne(engine)

    outdir = Path(output_dir) if output_dir else None
    print_report(config, perf, engine, outdir)

    return {"config": config, "engine": engine, "perf": perf}


def main():
    cb_dir = Path(__file__).resolve().parent
    builtins = sorted(cb_dir.glob("*.toml"))

    parser = argparse.ArgumentParser(description="运行 TOML 定义的可转债策略回测")
    parser.add_argument("toml", nargs="?", default=None,
                        help=f"策略 TOML 路径（可选，内置: {[p.name for p in builtins]}）")
    parser.add_argument("--output-dir", default=None, help="报告输出目录（可选）")
    args = parser.parse_args()

    if args.toml is None:
        if not builtins:
            print(f"未在 {cb_dir} 找到内置 TOML")
            sys.exit(1)
        toml_path = builtins[0]
        print(f"未指定 TOML，默认运行: {toml_path}\n")
    else:
        toml_path = args.toml

    run_cb_strategy(toml_path, args.output_dir)


if __name__ == "__main__":
    main()

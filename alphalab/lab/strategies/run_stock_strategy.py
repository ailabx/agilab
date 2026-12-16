"""
个股复合因子策略运行器：TOML → 预计算 composite → alphalab 回测引擎 → 报告

用法（在 E:/agilab 项目根目录下）：
    python alphalab/lab/strategies/run_stock_strategy.py alphalab/lab/strategies/examples/csi300_composite_v1.toml
    python alphalab/lab/strategies/run_stock_strategy.py <toml> --output-dir reports/

与 run_strategy.py（ETF 规则策略）的差异：
1. 数据源：因子宽表（~/.agilab/datalake/parquet/factors/）而非 etf_bars，
   因为选股因子需要 turnover_rate 等字段；
2. 股票池：按指数成分股动态圈定（build_index_membership_matrix），
   TOML 里写 pool 代码即可，无需手写 symbol 列表；
3. 因子合成：[factors] 里 N 个表达式 → 滚动 lookback 日 IC 均值加权
   （动态方向 + 幅度，shift horizon 防前视）→ composite 列注入行情；
4. gate：池动量中位数/均值 ≤0 触发清仓（可选，[gate] enabled 开关）。

诚实口径：T 日信号 → T+1 收盘成交（引擎默认），滚动权重无前视。
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alphalab.backtest.data_provider import DataProvider  # noqa: E402
from alphalab.backtest.engine import Engine  # noqa: E402
from alphalab.backtest.performance import PerformanceOne  # noqa: E402
from alphalab.backtest.strategy import StrategyConfig  # noqa: E402
from alphalab.lab.strategies.run_strategy import print_report  # noqa: E402


# ---------------------------------------------------------------------------
# 数据提供器：因子宽表 + 指数成分池 + composite 预计算
# ---------------------------------------------------------------------------


class StockCompositeDataProvider(DataProvider):
    """基于因子宽表的个股策略数据提供器。

    load_bars 时完成：
      1. 因子表达式计算（修复后的 ExpressionEngine）
      2. 指数成分池 mask（动态圈定，非成分股 NaN）
      3. 滚动 IC 权重（shift horizon 防前视）→ composite 合成分
      4. 池动量 gate 信号（pool_mom20 列）：
         gate_threshold < 0（默认 -0.03）为放宽模式——只在池 20 日动量
         均值低于阈值（真熊市）时清仓，避免震荡市频繁误触发（阈值 0 时
         2022-2023 有 60% 天数触发，策略大部分时间空仓）
      5. 返回池内全部标的的行情长表（含 composite / pool_mom20 注入列）
    """

    def __init__(self, factor_exprs: dict, pool_code: str = "000300.SH",
                 horizon: int = 5, lookback: int = 250, gate_enabled: bool = True,
                 gate_threshold: float = -0.03):
        self.factor_exprs = factor_exprs
        self.pool_code = pool_code
        self.horizon = horizon
        self.lookback = lookback
        self.gate_enabled = gate_enabled
        self.gate_threshold = gate_threshold
        self.last_composite = None  # 供报告展示当日权重
        self._name_map = None       # 股票名称缓存（tushare stock_basic）

    def load_bars(self, symbols: List[str], start_date: str,
                  end_date: Optional[str] = None) -> pd.DataFrame:
        from alphalab.data.index_weight import apply_pool_mask, build_index_membership_matrix
        from alphalab.lab.factors.analysis import FactorAnalyzer, load_all_field_matrices
        from alphalab.lab.factors.expression import ExpressionEngine

        if not end_date:
            end_date = datetime.now().strftime("%Y%m%d")

        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        # 预热 2 年：成分股快照 + rolling lookback(250) 需要 IC 面板在 start 前已满窗
        # （rolling min_periods=60 → 至少 60 个交易日，推荐 2 年）
        years = list(range(start_dt.year - 2, end_dt.year + 1))

        fields = load_all_field_matrices(years)
        close_full = fields["close"]
        close = close_full.loc[start_dt:end_dt]

        # 预热起点：rolling lookback 需要满窗历史（start 前推 ~lookback+60 交易日）
        warmup_start = start_dt - pd.offsets.BDay(self.lookback + 80)
        # mask 覆盖 warmup 全区间（否则预热区 mask 全 NaN，IC 面板仍从 start 开始）
        mask_index = close_full.loc[warmup_start:end_dt].index
        mask = build_index_membership_matrix(
            self.pool_code, years, mask_index, sorted(close_full.columns))
        pool_cols = [c for c in mask.columns if mask[c].any()]

        # IC 面板用的 forward return（预热区间）
        fwd_mat = apply_pool_mask(
            fields["close"].loc[warmup_start:end_dt], mask)[pool_cols]
        fwd = fwd_mat.shift(-self.horizon) / fwd_mat - 1.0

        engine = ExpressionEngine()
        analyzer = FactorAnalyzer(quantiles=5, min_obs=30)

        # 1) 因子矩阵 + IC 面板（从预热起点计算，IC 面板满窗历史）
        mats = {}
        ic_panel = {}
        for name, expr in self.factor_exprs.items():
            mat = apply_pool_mask(
                engine.eval(expr, fields).loc[warmup_start:end_dt], mask)[pool_cols]
            mats[name] = mat
            ic = analyzer.compute_ic(mat, fwd).set_index("date")["rank_ic"]
            ic_panel[name] = ic
        ic_panel = pd.DataFrame(ic_panel)

        # 2) 滚动 IC 权重（动态方向+幅度；shift horizon 防前视：
        #    T 日的 IC 需 T+horizon 才可知，信号从 T+horizon 起用）
        roll_mean = ic_panel.rolling(self.lookback, min_periods=60).mean().shift(self.horizon)
        signed_w = (np.sign(roll_mean) * roll_mean.abs()).fillna(0)

        # 3) composite = Σ w_f × 截面rank(f_f)（只输出回测区间）
        composite = None
        for name, mat in mats.items():
            w = signed_w[name].reindex(mat.index).fillna(0.0)
            contrib = mat.rank(axis=1, pct=True).mul(w, axis=0)
            composite = contrib if composite is None else composite + contrib
        if composite is None:
            raise ValueError("[factors] 为空，无法合成 composite")
        composite = composite.loc[start_dt:end_dt]
        self.last_composite = {
            "weights_latest": {n: float(signed_w[n].dropna().iloc[-1]) if signed_w[n].notna().any() else 0.0
                               for n in signed_w.columns},
        }

        # 4) 池动量 gate 列（20 日收益均值减阈值，广播到每只；≤0 即触发清仓）。
        #    gate_threshold < 0（默认 -3%）：池动量深跌才清仓——阈值 0 在震荡市
        #    有 ~60% 天数过零触发（实测 2022-2023），策略长期空仓
        if self.gate_enabled:
            close_pool = fwd_mat.loc[start_dt:end_dt]  # 已 mask 的收盘
            pool_mom = close_pool.pct_change(20).mean(axis=1) - self.gate_threshold
        else:
            close_pool = fwd_mat.loc[start_dt:end_dt]
            pool_mom = pd.Series(1.0, index=close_pool.index)  # 恒正 → gate 永不触发
        pool_mom_mat = pd.DataFrame(
            np.repeat(pool_mom.values[:, None], close_pool.shape[1], axis=1),
            index=close_pool.index, columns=close_pool.columns)

        # 5) 行情长表（池 union 标的）
        def _long(mat: pd.DataFrame, col: str) -> pd.DataFrame:
            out = mat.stack(future_stack=True).reset_index()
            out.columns = ["date", "symbol", col]
            return out

        need_cols = [c for c in ["open", "high", "low", "close", "volume", "amount"] if c in fields]
        long_parts = []
        for col in need_cols:
            m = fields[col].loc[start_dt:end_dt, pool_cols]
            long_parts.append(_long(m, col))
        df = long_parts[0]
        for p in long_parts[1:]:
            df = df.merge(p, on=["date", "symbol"], how="outer")

        # 注入 composite / pool_mom20
        df = df.merge(_long(composite, "composite"), on=["date", "symbol"], how="left")
        df = df.merge(_long(pool_mom_mat, "pool_mom20"), on=["date", "symbol"], how="left")

        df["date"] = df["date"].dt.strftime("%Y%m%d")

        # 剔除 close NaN 的行（stack 会为宽表 NaN 单元格保留行；
        # 这些行的 bar.close=NaN 会把账户持仓估值打成 NaN 全链污染——
        # 实测 2024-08-23 全池 percent_from=nan 就是这个路径）
        n_before = len(df)
        df = df[df["close"].notna()].reset_index(drop=True)

        # vwap（缺 amount/volume 时退化为 close）
        if "amount" in df.columns and "volume" in df.columns:
            with np.errstate(divide="ignore", invalid="ignore"):
                df["vwap"] = (df["amount"] * 10 / df["volume"]).replace([np.inf, -np.inf], np.nan)
            df["vwap"] = df["vwap"].fillna(df["close"])
        else:
            df["vwap"] = df["close"]

        return df.sort_values(["symbol", "date"]).reset_index(drop=True)

    def load_benchmark(self, benchmark: str, start_date: str,
                       end_date: Optional[str] = None) -> pd.Series:
        # 基准用 ETF（指数本身不在 daily_bars；510300.SH≈CSI300）
        from alphalab.data.storage import Storage
        if not end_date:
            end_date = datetime.now().strftime("%Y%m%d")
        storage = Storage()
        parts = []
        for year in range(int(start_date[:4]), int(end_date[:4]) + 1):
            d = storage.load_daily(year, "etf_bars")
            if not d.empty:
                parts.append(d)
        if not parts:
            return pd.Series(dtype=float)
        df = pd.concat(parts, ignore_index=True)
        df = df[df["symbol"] == benchmark]
        if df.empty:
            return pd.Series(dtype=float)
        df["date"] = pd.to_datetime(df["trade_date"], format="%Y%m%d")
        df = df.sort_values("date").set_index("date")
        return (df["close"] * df["factor"]).pct_change().fillna(0)

    def query_symbol_name(self, symbol: str) -> str:
        """查股票名称：本地 metadata.db（一次全表缓存，线程安全只读），查不到返回 symbol"""
        if self._name_map is None:
            self._name_map = {}
            try:
                import sqlite3
                from alphalab.config import DATALAKE_DIR
                db = DATALAKE_DIR / "sqlite" / "metadata.db"
                if db.exists():
                    # 每次独立短连接、只读、立即关闭（FastAPI 线程池里安全）
                    conn = sqlite3.connect(str(db), timeout=3)
                    rows = conn.execute("SELECT symbol, name FROM stock_basic").fetchall()
                    conn.close()
                    if rows:
                        self._name_map = dict(rows)
            except Exception:
                pass
        return self._name_map.get(symbol, symbol)


# ---------------------------------------------------------------------------
# TOML → StrategyConfig
# ---------------------------------------------------------------------------


def load_stock_toml(path: str | Path, provider_kwargs: dict) -> tuple[StrategyConfig, dict]:
    with open(path, "rb") as f:
        data = tomllib.load(f)

    ident = data.get("id", {})
    universe = data.get("universe", {})
    signal = data.get("signal", {})
    weight = data.get("weight", {})
    rebalance = data.get("rebalance", {})
    gate_cfg = data.get("gate", {})
    bt = data.get("backtest", {})

    provider_kwargs.update({
        "factor_exprs": data.get("factors", {}),
        "pool_code": universe.get("pool", "000300.SH"),
        "gate_enabled": gate_cfg.get("enabled", True),
        "gate_threshold": gate_cfg.get("threshold", -0.03),
    })

    config = StrategyConfig()
    config.id = ident.get("name", Path(path).stem)
    config.name = ident.get("name", Path(path).stem)
    config.description = ident.get("description", "")
    # symbols 由 provider 按 pool 动态决定（占位，load 后回填）
    config.symbols = universe.get("symbols", [])
    config.start_date = bt.get("start_date", "20220101")
    config.end_date = bt.get("end_date", "")
    config.benchmark = bt.get("benchmark", "510300.SH")
    config.buy_rules = signal.get("buy_rules", [])
    config.sell_rules = signal.get("sell_rules", [])
    config.buy_at_least_count = signal.get("buy_at_least_count", 1)
    config.sell_at_least_count = signal.get("sell_at_least_count", 1)
    config.order_by = signal.get("order_by", "composite")
    config.order_by_topk = signal.get("order_by_topk", 20)
    config.order_by_topk_buffer = signal.get("order_by_topk_buffer", 3)
    config.order_by_topk_strict = signal.get("order_by_topk_strict", True)
    config.period = rebalance.get("period", "RunEveryNdays")
    if config.period == "RunEveryNdays":
        config.add_parameter("n_days", rebalance.get("n_days", 10))
    vol_cfg = data.get("vol_target", {})
    if vol_cfg.get("enabled", False):
        # 波动率目标版等权（[vol_target] 开关，参数映射到 WeightEquallyVolTarget）
        config.weight = "WeightEquallyVolTarget"
        config.weight_params = {
            "target": vol_cfg.get("target", 0.15),
            "min_scale": vol_cfg.get("min_scale", 0.3),
            "lookback": vol_cfg.get("lookback_days", 20),
        }
    else:
        config.weight = weight.get("method", "WeightEqually")
        config.weight_params = {k: v for k, v in weight.items() if k != "method"}
    config.capital = bt.get("capital", 1000000.0)
    config.commission = bt.get("commission", 0.0005)
    config.add_parameter("rebalance_threshold", rebalance.get("threshold", 0.05))

    # 表达式预处理（pool_mom20() → pool_mom20 列）
    import re

    def _simplify(expr: str) -> str:
        if not expr:
            return expr
        return re.sub(r"pool_mom20\(\s*\)", "pool_mom20", expr)

    config.buy_rules = [_simplify(r) for r in config.buy_rules]
    config.sell_rules = [_simplify(r) for r in config.sell_rules]
    return config, data


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def run_stock_strategy(toml_path: str | Path, output_dir: Optional[str] = None) -> dict:
    from alphalab.lab.factors.analysis import load_all_field_matrices  # noqa: F401

    provider_kwargs = {
        "horizon": 5,
        "lookback": 250,
    }
    config, toml_data = load_stock_toml(toml_path, provider_kwargs)

    provider = StockCompositeDataProvider(**provider_kwargs)

    # 预加载一次行情以确定池 union（engine.run 会再次 load，走同一缓存成本可接受）
    print("预计算因子与池（首次较慢，约 2-4 分钟）...")
    df = provider.load_bars(config.symbols or [], config.start_date, config.end_date)
    pool_union = sorted(df["symbol"].unique().tolist())
    config.symbols = pool_union
    print(f"股票池（{provider.pool_code} 动态成分 union）: {len(pool_union)} 只，"
          f"{df['date'].min()} ~ {df['date'].max()}")

    engine = Engine(data_provider=provider)
    engine.run(config)

    perf = PerformanceOne(engine)

    outdir = Path(output_dir) if output_dir else None
    print_report(config, perf, engine, outdir)

    # 附：当前因子权重
    if provider.last_composite:
        w = provider.last_composite["weights_latest"]
        print("-" * 60)
        print("最新滚动权重（滚动 250 日 IC 均值，动态方向）:")
        for name, val in sorted(w.items(), key=lambda kv: -abs(kv[1])):
            print(f"  {name:>14s}: {val:+.4f}")

    return {"config": config, "engine": engine, "perf": perf}


def main():
    examples_dir = Path(__file__).resolve().parent / "examples"
    builtins = sorted(examples_dir.glob("csi300*.toml")) + sorted(examples_dir.glob("stock*.toml"))

    parser = argparse.ArgumentParser(description="运行 TOML 定义的个股复合因子策略回测")
    parser.add_argument("toml", nargs="?", default=None,
                        help=f"策略 TOML 路径（可选，内置示例: {[p.name for p in builtins]}）")
    parser.add_argument("--output-dir", default=None, help="报告输出目录（可选）")
    args = parser.parse_args()

    if args.toml is None:
        if not builtins:
            print(f"未在 {examples_dir} 找到内置个股策略 TOML")
            sys.exit(1)
        toml_path = builtins[0]
        print(f"未指定 TOML，默认运行: {toml_path}\n")
    else:
        toml_path = args.toml

    run_stock_strategy(toml_path, args.output_dir)


if __name__ == "__main__":
    main()

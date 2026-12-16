"""
策略运行器：TOML → alphalab 回测引擎 → 指标/持仓/调仓报告

用法（在 E:/agilab 项目根目录下）：
    python alphalab/lab/strategies/run_strategy.py alphalab/lab/strategies/examples/etf_trend_rotation.toml
    python alphalab/lab/strategies/run_strategy.py alphalab/lab/strategies/examples/etf_trend_rotation_rsrs.toml --output-dir reports/

    # 不传参数时列出内置示例并默认跑第一个
    python alphalab/lab/strategies/run_strategy.py

设计要点：
1. ETFDataProvider 从 alphalab.data.Storage 的 etf_bars 分区取数（后复权），
   与 alphalab.backtest.data_provider.DataProvider 接口兼容；
2. 预计算 trend_score2 / rsrs_right 因子列，由 provider 直接注入行情长表；
3. 复用 alphalab.backtest 的 Engine / PerformanceOne，输出指标、当前持仓、历史调仓；
4. 进程内修复 ExpressionEvaluator 索引对齐 bug（不改 alphalab 源码）。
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

# 项目根目录加入 sys.path（run_strategy.py 位于 alphalab/lab/strategies/ 下）
ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alphalab.backtest.account import PortfolioAccount  # noqa: E402
from alphalab.backtest.data_provider import DataProvider  # noqa: E402
from alphalab.backtest.engine import Engine  # noqa: E402
from alphalab.backtest.performance import PerformanceOne  # noqa: E402
from alphalab.backtest.strategy import StrategyConfig  # noqa: E402

# 注：alphalab/backtest/expression_engine.py 的索引对齐 bug（stack 后
# (date, symbol) 与 df.index 的 (symbol, date) 层级相反导致表达式全 NaN）
# 已在 alphalab 源码内正式修复，此处不再需要 monkey-patch。

# ---------------------------------------------------------------------------
# 数据提供器：ETF（etf_bars 分区）+ 因子预计算
# ---------------------------------------------------------------------------


def calc_trend_score2_matrix(close: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """
    trend_score2 = 年化收益 × R²，基于 log 收盘价的加权最小二乘。
    close: 宽表（index=date str, columns=symbol）。
    与 alphalab 专栏引擎口径一致（自研 engine_from_json.py 已验证 30.67% 对齐）。
    """
    x = np.arange(period, dtype=float)
    w = np.linspace(1.0, 2.0, period) ** 2
    w_sum = w.sum()
    x_bar = (w * x).sum() / w_sum
    dx = x - x_bar
    variance_x = (w * dx ** 2).sum()

    def _score(window: np.ndarray) -> float:
        if np.isnan(window).any():
            return np.nan
        y = np.log(window)
        y_bar = (w * y).sum() / w_sum
        slope = (w * dx * (y - y_bar)).sum() / variance_x
        intercept = y_bar - slope * x_bar
        y_pred = slope * np.arange(period) + intercept
        ss_res = (w * (y - y_pred) ** 2).sum()
        ss_tot = (w * (y - y_bar) ** 2).sum()
        r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        r_squared = min(max(r_squared, 0.0), 1.0)
        annualized_return = np.exp(slope * 250) - 1.0
        return annualized_return * r_squared

    # 逐 symbol 独立 rolling（不全局 ffill，避免停牌价参与计算）
    out = {}
    for sym in close.columns:
        series = close[sym].dropna()
        if len(series) < period:
            out[sym] = pd.Series(np.nan, index=close.index)
            continue
        rolled = series.rolling(window=period).apply(_score, raw=True)
        out[sym] = pd.Series(rolled, index=series.index).reindex(close.index)
    return pd.DataFrame(out, index=close.index)


def calc_rsrs_right_matrix(high: pd.DataFrame, low: pd.DataFrame,
                           n: int = 18, m: int = 600) -> pd.DataFrame:
    """
    光大 RSRS 右偏标准分（逐 symbol）：
      beta[t]     = OLS(high ~ low) 在 [t-n+1, t] 上的斜率
      R2[t]       = 同窗口回归 R²
      beta_norm   = (beta - mean(beta[-m..-1 前 M 个)) / std(...)  （shift 1 防未来）
      rsrs_right  = beta_norm * R2 * beta
    与自研 engine_from_json.py 已验证口径一致。
    """
    df_beta = calc_rsrs_beta_matrix(high, low, n)
    out = {}
    for sym in high.columns:
        beta_s = df_beta[sym].reindex(high.index) if sym in df_beta.columns else pd.Series(np.nan, index=high.index)
        h = high[sym].dropna()
        if len(h) < n:
            out[sym] = pd.Series(np.nan, index=high.index)
            continue
        # R² 与 beta 同窗口，从 beta 计算过程同步取得（重算一次 R2）
        r2 = _r2_series(h, low[sym].reindex(h.index), n)
        r2_s = r2.reindex(beta_s.index)
        beta_mean = beta_s.shift(1).rolling(window=m, min_periods=2).mean()
        beta_std = beta_s.shift(1).rolling(window=m, min_periods=2).std()
        beta_norm = (beta_s - beta_mean) / beta_std
        rsrs_right = beta_norm * r2_s * beta_s
        out[sym] = rsrs_right
    return pd.DataFrame(out, index=high.index)


def calc_rsrs_beta_matrix(high: pd.DataFrame, low: pd.DataFrame, n: int = 18) -> pd.DataFrame:
    """RSRS 原始 beta（18 日 OLS(high~low) 斜率，非标准分）——光大研报的
    非标准化变体口径，供 `beta < 0.8` 类固定阈值卖出规则使用。"""
    out = {}
    for sym in high.columns:
        h = high[sym].dropna()
        l = low[sym].reindex(h.index)
        if len(h) < n:
            out[sym] = pd.Series(np.nan, index=high.index)
            continue
        beta = np.full(len(h), np.nan)
        hv, lv = h.values, l.values
        for i in range(n - 1, len(h)):
            y = hv[i - n + 1:i + 1]
            x = lv[i - n + 1:i + 1]
            if np.isnan(x).any() or np.isnan(y).any():
                continue
            x_c = x - x.mean()
            denom = (x_c ** 2).sum()
            if denom == 0:
                continue
            beta[i] = (x_c * (y - y.mean())).sum() / denom
        out[sym] = pd.Series(beta, index=h.index).reindex(high.index)
    return pd.DataFrame(out, index=high.index)


def _r2_series(h: pd.Series, l: pd.Series, n: int) -> pd.Series:
    """与 beta 同窗口的回归 R² 序列"""
    r2 = np.full(len(h), np.nan)
    hv, lv = h.values, l.values
    for i in range(n - 1, len(h)):
        y = hv[i - n + 1:i + 1]
        x = lv[i - n + 1:i + 1]
        if np.isnan(x).any() or np.isnan(y).any():
            continue
        x_c = x - x.mean()
        denom = (x_c ** 2).sum()
        if denom == 0:
            continue
        slope = (x_c * (y - y.mean())).sum() / denom
        intercept = y.mean() - slope * x.mean()
        y_pred = slope * x + intercept
        ss_res = ((y - y_pred) ** 2).sum()
        ss_tot = ((y - y.mean()) ** 2).sum()
        r2[i] = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return pd.Series(r2, index=h.index)


class ETFDataProvider(DataProvider):
    """基于 alphalab.data.Storage etf_bars 分区的数据提供器（后复权），

    支持在 load_bars 返回的行情上追加预计算因子列（trend_score2 / rsrs_right），
    引擎侧对引用这些列名的表达式直接命中、跳过重算。
    """

    def __init__(self):
        self._storage = None
        self._name_map: Optional[dict] = None
        self.factor_config: dict = {}

    @property
    def storage(self):
        if self._storage is None:
            from alphalab.data.storage import Storage

            self._storage = Storage()
        return self._storage

    def load_bars(
        self,
        symbols: List[str],
        start_date: str,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        if not end_date:
            end_date = datetime.now().strftime("%Y%m%d")

        start_year = int(start_date[:4])
        end_year = int(end_date[:4])

        parts = []
        for year in range(start_year, end_year + 1):
            df = self.storage.load_daily(year, category="etf_bars")
            if df.empty:
                continue
            parts.append(df)

        if not parts:
            return pd.DataFrame(columns=["symbol", "date", "open", "high", "low", "close", "volume"])

        df = pd.concat(parts, ignore_index=True)
        df = df.rename(columns={"trade_date": "date"})
        df["date"] = df["date"].astype(str)
        df = df[df["symbol"].isin(symbols)]
        df = df[(df["date"] >= start_date) & (df["date"] <= end_date)]

        # 后复权
        if "factor" in df.columns:
            for col in ["open", "high", "low", "close", "amount"]:
                if col in df.columns:
                    df[col] = df[col] * df["factor"]

        if "amount" in df.columns and "volume" in df.columns and (df["volume"] != 0).all():
            df["vwap"] = df["amount"] * 10 / df["volume"]
        else:
            df["vwap"] = df["close"]

        # 追加预计算因子列
        if self.factor_config:
            close_w = df.pivot(index="date", columns="symbol", values="close").sort_index()
            for name, cfg in self.factor_config.items():
                if cfg["type"] == "trend_score2":
                    mat = calc_trend_score2_matrix(close_w, cfg["period"])
                elif cfg["type"] == "rsrs_right":
                    high_w = df.pivot(index="date", columns="symbol", values="high").sort_index()
                    low_w = df.pivot(index="date", columns="symbol", values="low").sort_index()
                    mat = calc_rsrs_right_matrix(high_w, low_w, n=cfg["n"], m=cfg["m"])
                elif cfg["type"] == "rsrs_beta":
                    high_w = df.pivot(index="date", columns="symbol", values="high").sort_index()
                    low_w = df.pivot(index="date", columns="symbol", values="low").sort_index()
                    mat = calc_rsrs_beta_matrix(high_w, low_w, n=cfg["n"])
                elif cfg["type"] == "pool_mom20":
                    # 池级 20 日动量中位数（gate 信号）：每日横截面中位数广播到每只 ETF
                    mom20 = close_w.pct_change(cfg["mom_days"])
                    med = mom20.median(axis=1)
                    mat = pd.DataFrame(
                        np.repeat(med.values[:, None], close_w.shape[1], axis=1),
                        index=close_w.index, columns=close_w.columns,
                    )
                else:
                    continue
                long = mat.stack(future_stack=True).reset_index()
                long.columns = ["date", "symbol", name]
                df = df.merge(long, on=["date", "symbol"], how="left")

        return df.sort_values(["symbol", "date"]).reset_index(drop=True)

    def load_benchmark(
        self,
        benchmark: str,
        start_date: str,
        end_date: Optional[str] = None,
    ) -> pd.Series:
        df = self.load_bars([benchmark], start_date, end_date)
        if df.empty:
            return pd.Series(dtype=float)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").set_index("date")
        return df["close"].pct_change().fillna(0)

    def query_symbol_name(self, symbol: str) -> str:
        """从 etf_basic 表查询基金名称，查不到返回 symbol 本身"""
        if self._name_map is None:
            self._name_map = {}
            try:
                basic = self.storage.read_etf_basic()
                if not basic.empty and "symbol" in basic.columns and "name" in basic.columns:
                    self._name_map = dict(zip(basic["symbol"], basic["name"]))
            except Exception:
                pass
        return self._name_map.get(symbol, symbol)


# ---------------------------------------------------------------------------
# TOML → StrategyConfig
# ---------------------------------------------------------------------------

DEFAULT_SYMBOLS = [
    "510300.SH",  # 华泰柏瑞沪深300ETF
    "588000.SH",  # 华夏上证科创板50成份ETF
    "510880.SH",  # 华泰柏瑞上证红利ETF
    "159980.SZ",  # 大成有色金属期货ETF
    "159985.SZ",  # 华夏饲料豆粕期货ETF
    "513100.SH",  # 国泰纳斯达克100ETF(QDII)
    "513520.SH",  # 华夏野村日经225ETF(QDII)
    "513500.SH",  # 博时标普500ETF(QDII)
    "513030.SH",  # 华安国际龙头(DAX)ETF(QDII)
    "501018.SH",  # 南方原油(QDII-LOF-FOF)-A
    "513180.SH",  # 华夏恒生科技ETF(QDII)
    "159915.SZ",  # 易方达创业板ETF
    "512890.SH",  # 华泰柏瑞中证红利低波动ETF
    "511090.SH",  # 鹏扬中债-30年期国债ETF
    "510180.SH",  # 华安上证180ETF
]


def load_toml(path: str | Path) -> tuple[StrategyConfig, dict]:
    """读取 TOML 策略配置，返回 (StrategyConfig, 原始 toml dict)"""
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
    config.symbols = universe.get("symbols", DEFAULT_SYMBOLS)
    config.start_date = bt.get("start_date", "20200101")
    config.end_date = bt.get("end_date", "")
    config.benchmark = bt.get("benchmark", "510300.SH")
    config.buy_rules = signal.get("buy_rules", [])
    config.sell_rules = signal.get("sell_rules", [])
    config.buy_at_least_count = signal.get("buy_at_least_count", 1)
    config.sell_at_least_count = signal.get("sell_at_least_count", 1)
    config.order_by = signal.get("order_by", "")
    config.order_by_topk = signal.get("order_by_topk", 4)
    config.order_by_topk_buffer = signal.get("order_by_topk_buffer", 1)
    config.order_by_topk_strict = signal.get("order_by_topk_strict", True)
    config.period = rebalance.get("period", "RunDaily")
    # RunEveryNdays(n) 的 n 从 rebalance.n_days 注入（config.add_parameter 动态属性）
    if config.period == "RunEveryNdays":
        config.add_parameter("n_days", rebalance.get("n_days", 5))
    config.weight = weight.get("method", "WeightEqually")
    # weight_params 按 TOML [weight] 全量透传（WeightEqually 用 max_weight，
    # WeightInvVol 用 lookback/lag/annualization_factor）
    config.weight_params = {
        k: v for k, v in weight.items() if k != "method"
    }
    config.capital = bt.get("capital", 1000000.0)
    config.commission = bt.get("commission", 0.0001)
    # Rebalance 阈值经 dynamic attr 注入（alphalab 默认 0.0005，专栏口径 0.05）
    config.add_parameter("rebalance_threshold", rebalance.get("threshold", 0.05))

    # 表达式预处理：trend_score2(close,20) -> trend_score2（列已预计算注入）
    import re
    def _simplify(expr: str) -> str:
        if not expr:
            return expr
        expr = re.sub(r"trend_score2\(\s*close\s*,\s*\d+\s*\)", "trend_score2", expr)
        expr = re.sub(r"rsrs_right\(\s*close\s*(?:,\s*\d+\s*)?(?:,\s*\d+\s*)?\)", "rsrs_right", expr)
        expr = re.sub(r"rsrs_beta\(\s*close\s*(?:,\s*\d+\s*)?\)", "rsrs_beta", expr)
        expr = re.sub(r"pool_mom20\(\s*\)", "pool_mom20", expr)
        return expr

    config.buy_rules = [_simplify(r) for r in config.buy_rules]
    config.sell_rules = [_simplify(r) for r in config.sell_rules]
    config.order_by = _simplify(config.order_by)
    return config, data


# ---------------------------------------------------------------------------
# 因子注入：trend_score2 / rsrs_right 预计算后挂到 config.factors
# ---------------------------------------------------------------------------

def attach_factors(config: StrategyConfig, toml_data: dict, provider: ETFDataProvider):
    """
    预计算策略用到的因子（trend_score2 / rsrs_right），注入 provider，
    provider.load_bars 返回时直接追加列，引擎侧对这些表达式直接命中列名跳过计算。
    """
    all_exprs = list(config.buy_rules or []) + list(config.sell_rules or [])
    if config.order_by:
        all_exprs.append(config.order_by)

    need_ts2 = any("trend_score2" in e for e in all_exprs)
    need_rsrs = any("rsrs_right" in e for e in all_exprs)
    need_beta = any("rsrs_beta" in e for e in all_exprs)
    need_pool_gate = any("pool_mom20" in e for e in all_exprs)

    provider.factor_config = {}
    if need_ts2:
        import re
        period = 20
        for e in all_exprs:
            m = re.search(r"trend_score2\([^)]*,\s*(\d+)\s*\)", e)
            if m:
                period = int(m.group(1))
                break
        provider.factor_config["trend_score2"] = {"type": "trend_score2", "period": period}

    if need_pool_gate:
        gate_cfg = toml_data.get("gate", {})
        provider.factor_config["pool_mom20"] = {
            "type": "pool_mom20",
            "mom_days": gate_cfg.get("mom_days", 20),
        }

    if need_rsrs:
        rsrs_cfg = toml_data.get("rsrs", {})
        provider.factor_config["rsrs_right"] = {
            "type": "rsrs_right",
            "n": rsrs_cfg.get("n", 18),
            "m": rsrs_cfg.get("m", 600),
        }

    if need_beta:
        rsrs_cfg = toml_data.get("rsrs", {})
        provider.factor_config["rsrs_beta"] = {
            "type": "rsrs_beta",
            "n": rsrs_cfg.get("n", 18),
        }


# ---------------------------------------------------------------------------
# 报告输出
# ---------------------------------------------------------------------------

def print_report(config: StrategyConfig, perf: PerformanceOne, engine: Engine, outdir: Optional[Path] = None):
    metrics, equity_dict, benchmark_dict, drawdown_dict = perf.calculate_statistics(output=False)

    print("=" * 60)
    print(f"策略: {config.name}")
    print(f"区间: {metrics['start_date']} ~ {metrics['end_date']}")
    print("-" * 60)
    print(f"{'总收益':<12}: {metrics['total_return']:.2%}")
    print(f"{'年化收益':<12}: {metrics['annual_return']:.2%}")
    print(f"{'年化波动':<12}: {metrics['return_std']:.2%}")
    print(f"{'最大回撤':<12}: {metrics['mdd']:.2%}")
    print(f"{'夏普比率':<12}: {metrics['sharpe_ratio']:.2f}")
    print(f"{'基准年化':<12}: {metrics['annual_return_benchmark']:.2%}")
    print(f"{'回撤区间':<12}: {metrics['mdd_start']} ~ {metrics['mdd_end']}")
    print(f"{'盈利天数':<12}: {metrics['profit_days']}")
    print(f"{'亏损天数':<12}: {metrics['loss_days']}")
    print("-" * 60)

    # 当前持仓
    positions = perf.show_positions()
    name_map = {}
    try:
        for pos in positions:
            name_map[pos["symbol"]] = pos.get("name") or pos["symbol"]
    except Exception:
        pass
    # 补充全量 symbol 名称（调仓记录里可能含未持仓的）
    if engine.data_provider is not None:
        for sym in set(config.symbols):
            if sym not in name_map:
                name_map[sym] = engine.data_provider.query_symbol_name(sym)

    print(f"当前持仓 ({len(positions)} 只):")
    for pos in sorted(positions, key=lambda x: -x["pos"]):
        print(f"  {pos['symbol']:<12} {name_map.get(pos['symbol'], ''):<24} {pos['pos']:.2%}")
    if not positions:
        print("  (空仓)")
    print("-" * 60)

    # 交易统计
    trades = perf.show_trades(max_rows=99999)
    n_trades = len(trades)
    total_commission = sum(t.get("commission", 0) for t in trades)
    print(f"总交易笔数: {n_trades}")
    print(f"总手续费: {total_commission:.2f}")
    print("-" * 60)

    # 历史调仓（最近 20 条）
    print("最近 20 条调仓记录:")
    for t in trades[:20]:
        print(f"  {t['date']}  {t['symbol']:<12} {name_map.get(t['symbol'], ''):<24} {t['desc']:<6} "
              f"{t['percent_from']:.2%} -> {t['percent_to']:.2%}")

    # 导出 CSV 报告
    if outdir:
        outdir.mkdir(parents=True, exist_ok=True)
        stem = config.id or "strategy"

        # 净值
        equity_s = pd.Series(equity_dict, dtype=float)
        equity_s.index = pd.to_datetime(equity_s.index, format="%Y%m%d")
        equity_s.to_csv(outdir / f"{stem}_nav.csv", header=["nav"])

        # 回撤
        dd_s = pd.Series(drawdown_dict, dtype=float)
        dd_s.index = pd.to_datetime(dd_s.index, format="%Y%m%d")
        dd_s.to_csv(outdir / f"{stem}_drawdown.csv", header=["drawdown"])

        # 全部交易（带基金名称）
        trades_df = pd.DataFrame(trades)
        if not trades_df.empty:
            trades_df["name"] = trades_df["symbol"].map(
                lambda s: name_map.get(s, engine.data_provider.query_symbol_name(s))
            )
        trades_df.to_csv(outdir / f"{stem}_trades.csv", index=False)

        # 日度账户
        account_df = pd.DataFrame([{
            "date": r.date, "cash": r.cash,
            "holdings_value": r.holdings_value, "total_value": r.total_value,
        } for r in engine.portfolio_account.daily_results])
        account_df.to_csv(outdir / f"{stem}_daily.csv", index=False)

        # 当前持仓快照（带名称）
        pos_df = pd.DataFrame([{
            "symbol": p["symbol"],
            "name": name_map.get(p["symbol"], p["symbol"]),
            "percent": p["pos"],
        } for p in positions])
        pos_df.to_csv(outdir / f"{stem}_positions.csv", index=False)

        # 指标摘要
        summary = {
            "name": config.name,
            "start_date": str(metrics["start_date"]),
            "end_date": str(metrics["end_date"]),
            "total_return": metrics["total_return"],
            "annual_return": metrics["annual_return"],
            "annual_volatility": metrics["return_std"],
            "max_drawdown": metrics["mdd"],
            "sharpe_ratio": metrics["sharpe_ratio"],
            "annual_return_benchmark": metrics["annual_return_benchmark"],
            "trade_count": n_trades,
            "total_commission": total_commission,
        }
        pd.Series(summary).to_csv(outdir / f"{stem}_summary.csv", header=["value"])

        print(f"\n报告已导出到: {outdir}")


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def run_strategy(toml_path: str | Path, output_dir: Optional[str] = None) -> dict:
    config, toml_data = load_toml(toml_path)

    provider = ETFDataProvider()
    attach_factors(config, toml_data, provider)

    engine = Engine(data_provider=provider)
    engine.run(config)

    perf = PerformanceOne(engine)

    outdir = Path(output_dir) if output_dir else None
    print_report(config, perf, engine, outdir)

    return {
        "config": config,
        "engine": engine,
        "perf": perf,
    }


def main():
    examples_dir = Path(__file__).resolve().parent / "examples"
    builtins = sorted(examples_dir.glob("*.toml"))

    parser = argparse.ArgumentParser(description="运行 TOML 定义的 ETF 规则策略回测")
    parser.add_argument("toml", nargs="?", default=None,
                        help=f"策略 TOML 路径（可选，内置示例: {[p.name for p in builtins]}）")
    parser.add_argument("--output-dir", default=None, help="报告输出目录（可选）")
    args = parser.parse_args()

    if args.toml is None:
        if not builtins:
            print(f"未在 {examples_dir} 找到内置示例 TOML")
            sys.exit(1)
        print(f"内置示例: {[p.name for p in builtins]}")
        # 默认优先跑 v2 优化池版，其次 RSRS 版，都不存在则退回第一个
        toml_path = next(
            (p for p in builtins if "v6" in p.stem.lower()),
            None,
        ) or next(
            (p for p in builtins if "rsrs" in p.stem.lower()),
            builtins[0],
        )
        print(f"未指定 TOML，默认运行: {toml_path}\n")
    else:
        toml_path = args.toml

    run_strategy(toml_path, args.output_dir)


if __name__ == "__main__":
    main()

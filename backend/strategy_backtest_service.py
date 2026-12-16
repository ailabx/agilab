"""策略回测服务：内置策略 TOML → alphalab 引擎 → 回测结果

支持三类策略（按 TOML [universe] data_category 自动分流）：
  - etf_bars：ETF 规则策略（run_strategy.py 通路：ETFDataProvider）
  - factors：个股复合因子策略（run_stock_strategy.py 通路：
    StockCompositeDataProvider——因子宽表 + 指数动态池 + composite 预计算）
  - cb_bars：可转债策略（run_cb.py 通路：CBDataProvider——
    cb_bars + cb_share PIT + 正股联动，双低等衍生因子预计算）
"""

from __future__ import annotations

import sys
import threading
import tomllib
from pathlib import Path

import pandas as pd

# 项目根目录（backend/ 的上一级）
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alphalab.lab.strategies.run_strategy import (  # noqa: E402
    ETFDataProvider,
    PerformanceOne,
    attach_factors,
    load_toml,
)
from alphalab.backtest.engine import Engine  # noqa: E402

STRATEGY_DIR = ROOT / "alphalab" / "lab" / "strategies" / "examples"
CB_STRATEGY_DIR = ROOT / "alphalab" / "lab" / "strategies" / "cb"


def _strategy_kind(toml_path: Path) -> str:
    """判断策略类型：factors（个股）| cb_bars（可转债）| etf_bars（ETF，默认）"""
    try:
        with open(toml_path, "rb") as f:
            data = tomllib.load(f)
        return data.get("universe", {}).get("data_category", "etf_bars")
    except Exception:
        return "etf_bars"


class StrategyBacktestService:
    """内置策略回测服务（线程安全缓存已跑过的结果）"""

    def __init__(self):
        self._lock = threading.Lock()
        self._cache: dict = {}

    # ------------------------------------------------------------------
    # 策略列表
    # ------------------------------------------------------------------
    def list_strategies(self) -> list:
        """列出内置策略（examples/ + cb/，解析 id/description）"""
        strategies = []
        for toml_path in sorted(STRATEGY_DIR.glob("*.toml")) + sorted(CB_STRATEGY_DIR.glob("*.toml")):
            try:
                kind = _strategy_kind(toml_path)
                if kind == "factors":
                    # 个股策略：只读 id/description（完整解析需加载宽表，太重）
                    with open(toml_path, "rb") as f:
                        data = tomllib.load(f)
                    strategies.append({
                        "id": data.get("id", {}).get("name", toml_path.stem),
                        "name": toml_path.stem,
                        "description": data.get("id", {}).get("description", ""),
                        "symbols_count": 0,  # 动态池，运行时确定
                        "kind": "stock",
                    })
                elif kind == "cb_bars":
                    # 可转债策略：只读 id/description（券池动态，运行时确定）
                    with open(toml_path, "rb") as f:
                        data = tomllib.load(f)
                    strategies.append({
                        "id": data.get("id", {}).get("name", toml_path.stem),
                        "name": toml_path.stem,
                        "description": data.get("id", {}).get("description", ""),
                        "symbols_count": 0,  # 全市场动态池，运行时确定
                        "kind": "cb",
                    })
                else:
                    config, toml_data = load_toml(toml_path)
                    strategies.append({
                        "id": config.id,
                        "name": toml_path.stem,
                        "description": config.description or "",
                        "symbols_count": len(config.symbols),
                        "kind": "etf",
                    })
            except Exception:
                continue
        return strategies

    # ------------------------------------------------------------------
    # 运行回测
    # ------------------------------------------------------------------
    def run_backtest(self, strategy_name: str, force: bool = False) -> dict:
        """运行指定策略回测，返回结构化结果（带缓存）"""
        # 先在 examples/ 找，再到 cb/ 找（两个目录共用的命名空间）
        toml_path = STRATEGY_DIR / f"{strategy_name}.toml"
        if not toml_path.exists():
            toml_path = CB_STRATEGY_DIR / f"{strategy_name}.toml"
        if not toml_path.exists():
            raise FileNotFoundError(f"策略不存在: {strategy_name}")

        with self._lock:
            if not force and strategy_name in self._cache:
                return self._cache[strategy_name]

            # 个股策略：在独立子进程跑（uvicorn 进程内直接跑因子宽表
            # 加载+回测会触发原生层崩溃——pandas/pyarrow 与事件循环
            # 服务进程共存时的实际观察，三次进程无日志死亡）
            if _strategy_kind(toml_path) == "factors":
                result = self._run_stock_isolated(str(toml_path))
            else:
                result = self._run(toml_path)
            self._cache[strategy_name] = result
            return result

    def _run_stock_isolated(self, toml_path_str: str) -> dict:
        """子进程隔离执行个股策略回测（崩溃隔离 + 结果 JSON 传递）"""
        import json as _json
        import subprocess
        import tempfile

        runner = ROOT / "backend" / "_stock_backtest_runner.py"
        with tempfile.NamedTemporaryFile(
                suffix=".json", delete=False, prefix="stock_bt_") as tf:
            out_path = tf.name

        try:
            # 用独立 Python 进程跑（同 venv）
            venv_py = ROOT / ".venv" / "Scripts" / "python.exe"
            py = str(venv_py) if venv_py.exists() else sys.executable
            proc = subprocess.run(
                [py, str(runner), toml_path_str, out_path],
                capture_output=True, text=True, timeout=900, cwd=str(ROOT))
            if proc.returncode != 0:
                raise RuntimeError(
                    f"个股回测子进程失败: {proc.stderr[-2000:] if proc.stderr else '无输出'}")
            with open(out_path, encoding="utf-8") as f:
                return _json.load(f)
        finally:
            try:
                import os
                os.unlink(out_path)
            except OSError:
                pass

    def _run(self, toml_path: Path) -> dict:
        kind = _strategy_kind(toml_path)
        if kind == "factors":
            return self._run_stock(toml_path)
        if kind == "cb_bars":
            return self._run_cb(toml_path)
        return self._run_etf(toml_path)

    def _run_etf(self, toml_path: Path) -> dict:
        config, toml_data = load_toml(toml_path)

        provider = ETFDataProvider()
        attach_factors(config, toml_data, provider)

        engine = Engine(data_provider=provider)
        engine.run(config)

        return self._build_result(config, engine, provider)

    def _run_stock(self, toml_path: Path) -> dict:
        from alphalab.lab.strategies.run_stock_strategy import (
            StockCompositeDataProvider,
            load_stock_toml,
        )

        provider_kwargs = {"horizon": 5, "lookback": 250}
        config, toml_data = load_stock_toml(toml_path, provider_kwargs)

        provider = StockCompositeDataProvider(**provider_kwargs)

        # 预加载确定池 union（engine.run 会再次 load_bars）
        df = provider.load_bars(config.symbols or [], config.start_date, config.end_date)
        pool_union = sorted(df["symbol"].unique().tolist())
        config.symbols = pool_union

        engine = Engine(data_provider=provider)
        engine.run(config)

        config.asset_kind = "stock"  # 前端详情页跳转标记（/quant/stock/）
        return self._build_result(config, engine, provider, name_map_fallback=provider.query_symbol_name)

    def _run_cb(self, toml_path: Path) -> dict:
        from alphalab.lab.strategies.cb.provider import CBDataProvider
        from alphalab.lab.strategies.cb.run_cb import load_cb_toml

        config, toml_data, provider_params = load_cb_toml(toml_path)

        provider = CBDataProvider(**provider_params)

        # 预加载确定全市场动态池（engine.run 会再次 load_bars，走 provider 缓存）
        df = provider.load_bars(config.symbols or [], config.start_date, config.end_date)
        pool_union = sorted(df["symbol"].unique().tolist())
        config.symbols = pool_union

        engine = Engine(data_provider=provider)
        engine.run(config)

        config.asset_kind = "cb"  # 前端详情页跳转标记
        return self._build_result(config, engine, provider, name_map_fallback=provider.query_symbol_name)

    def _build_result(self, config, engine, provider, name_map_fallback=None) -> dict:
        perf = PerformanceOne(engine)
        metrics, equity_dict, benchmark_dict, drawdown_dict = perf.calculate_statistics(output=False)

        # 名称映射（持仓/交易展示用）
        name_map = {}
        try:
            for sym in set(config.symbols):
                if name_map_fallback is not None:
                    name_map[sym] = name_map_fallback(sym)
                else:
                    name_map[sym] = provider.query_symbol_name(sym)
        except Exception:
            pass

        # 当前持仓
        positions = []
        for pos in perf.show_positions():
            positions.append({
                "symbol": pos["symbol"],
                "name": name_map.get(pos["symbol"], pos["symbol"]),
                "percent": round(pos["pos"], 4),
            })
        positions.sort(key=lambda x: -x["percent"])

        # 历史调仓（全部，倒序）
        trades = []
        for t in perf.show_trades(max_rows=99999):
            trades.append({
                "date": str(t.get("date", "")),
                "symbol": t.get("symbol", ""),
                "name": name_map.get(t.get("symbol", ""), t.get("symbol", "")),
                "desc": t.get("desc", ""),
                "percent_from": round(t.get("percent_from", 0), 4),
                "percent_to": round(t.get("percent_to", 0), 4),
                "commission": round(t.get("commission", 0), 2),
            })

        total_commission = sum(t["commission"] for t in trades)

        # equity / drawdown 曲线（降采样到 ~500 点，前端图表够用）
        equity_s = pd.Series(equity_dict, dtype=float).sort_index()
        drawdown_s = pd.Series(drawdown_dict, dtype=float).sort_index()
        benchmark_s = pd.Series(benchmark_dict, dtype=float).sort_index() if benchmark_dict else pd.Series(dtype=float)

        def _downsample(s: pd.Series, max_points: int = 500):
            if len(s) <= max_points:
                return {"dates": list(s.index), "values": [round(v, 4) for v in s.values]}
            step = len(s) / max_points
            idx = [int(i * step) for i in range(max_points)] + [len(s) - 1]
            idx = sorted(set(idx))
            sub = s.iloc[idx]
            return {"dates": list(sub.index), "values": [round(v, 4) for v in sub.values]}

        # 年度收益
        yearly_returns = {}
        if len(equity_s) > 1:
            years = sorted(set(str(d)[:4] for d in equity_s.index))
            for y in years:
                sub = equity_s[[str(d).startswith(y) for d in equity_s.index]]
                if len(sub) > 1 and sub.iloc[0] > 0:
                    yearly_returns[y] = float(round(sub.iloc[-1] / sub.iloc[0] - 1, 4))

        return {
            "strategy": {
                "id": config.id,
                "description": config.description or "",
                # 个股/转债策略池 union 可达数百只——只返回数量，持仓明细看 positions
                "symbols": [
                    {"symbol": s, "name": name_map.get(s, s)}
                    for s in config.symbols[:50]
                ] if len(config.symbols) <= 50 else [],
                "symbols_count": len(config.symbols),
                "start_date": str(metrics["start_date"]),
                "end_date": str(metrics["end_date"]),
                "capital": config.capital,
                # 前端按 kind 区分详情页跳转（cb → /quant/stock/，etf → /quant/etf/）
                "kind": str(getattr(config, "asset_kind", "") or ""),
            },
            "metrics": {
                "total_return": metrics["total_return"],
                "annual_return": metrics["annual_return"],
                "annual_volatility": metrics["return_std"],
                "max_drawdown": metrics["mdd"],
                "sharpe_ratio": metrics["sharpe_ratio"],
                "annual_return_benchmark": metrics.get("annual_return_benchmark", 0.0),
                "mdd_start": str(metrics.get("mdd_start", "")),
                "mdd_end": str(metrics.get("mdd_end", "")),
                "profit_days": metrics.get("profit_days", 0),
                "loss_days": metrics.get("loss_days", 0),
                "trade_count": len(trades),
                "total_commission": round(total_commission, 2),
                "end_value": round(equity_s.iloc[-1] * config.capital, 2) if len(equity_s) > 0 else config.capital,
            },
            "equity_curve": _downsample(equity_s),
            "benchmark_curve": _downsample(benchmark_s) if len(benchmark_s) > 0 else {"dates": [], "values": []},
            "drawdown_curve": _downsample(drawdown_s),
            "yearly_returns": yearly_returns,
            "positions": positions,
            "trades": trades,
        }

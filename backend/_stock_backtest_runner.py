"""个股策略回测独立 runner（子进程隔离执行）。

用法：python _stock_backtest_runner.py <toml_path> <out_json_path>

背景：uvicorn 服务进程内直接跑因子宽表加载 + 回测会触发原生层崩溃
（pandas 3.1 / pyarrow 26 与事件循环进程共存时的实际观察，多次无日志死亡）。
本 runner 在干净子进程里执行，结果写 JSON 由父进程读取——崩溃时只影响
子进程，服务本身不受累。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    toml_path = sys.argv[1]
    out_path = sys.argv[2]

    from alphalab.lab.strategies.run_stock_strategy import (
        StockCompositeDataProvider,
        load_stock_toml,
    )
    from alphalab.backtest.engine import Engine
    from alphalab.lab.strategies.run_strategy import PerformanceOne

    provider_kwargs = {"horizon": 5, "lookback": 250}
    config, toml_data = load_stock_toml(toml_path, provider_kwargs)

    provider = StockCompositeDataProvider(**provider_kwargs)

    # 预加载确定池 union（engine.run 会再次 load_bars）
    df = provider.load_bars(config.symbols or [], config.start_date, config.end_date)
    pool_union = sorted(df["symbol"].unique().tolist())
    config.symbols = pool_union

    engine = Engine(data_provider=provider)
    engine.run(config)

    # 组装结果（与 service._build_result 相同结构）
    perf = PerformanceOne(engine)
    metrics, equity_dict, benchmark_dict, drawdown_dict = perf.calculate_statistics(output=False)

    import pandas as pd

    name_map = {}
    try:
        for sym in set(config.symbols):
            name_map[sym] = provider.query_symbol_name(sym)
    except Exception:
        pass

    positions = []
    for pos in perf.show_positions():
        positions.append({
            "symbol": pos["symbol"],
            "name": name_map.get(pos["symbol"], pos["symbol"]),
            "percent": round(pos["pos"], 4),
        })
    positions.sort(key=lambda x: -x["percent"])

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

    yearly_returns = {}
    if len(equity_s) > 1:
        years = sorted(set(str(d)[:4] for d in equity_s.index))
        for y in years:
            sub = equity_s[[str(d).startswith(y) for d in equity_s.index]]
            if len(sub) > 1 and sub.iloc[0] > 0:
                yearly_returns[y] = round(sub.iloc[-1] / sub.iloc[0] - 1, 4)

    result = {
        "strategy": {
            "id": config.id,
            "description": config.description or "",
            "symbols": [],
            "symbols_count": len(config.symbols),
            "start_date": str(metrics["start_date"]),
            "end_date": str(metrics["end_date"]),
            "capital": config.capital,
            "kind": "stock",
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

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    print("OK")


if __name__ == "__main__":
    main()

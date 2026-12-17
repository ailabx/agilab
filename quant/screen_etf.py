"""场内 ETF 筛选数据（v11_plus 标的池）

口径说明：
- 标的池、指标与排序全部来自 strategies/v11_plus.toml，与回测引擎一致：
  * 候选池 = universe 去掉 cash_symbol（511090.SH，承接腿不参与候选）
  * rsrs_right 用 TOML 的 [rsrs] 的 n/m（18/600），与 engine 同一条计算路径
  * 排序分 = cs_zscore(trend_score2(close,20))，即 TOML 的 signal.order_by
  * 买入/卖出条件数、是否满足 buy_ok/sell_ok、持仓状态，与 engine 的
    stateful_signal 同一语义
- 收益列：昨日（1 交易日）、近一周（5）、20 日、近半年（120）
- 输出为纯数据 dict，页面渲染在 build_site.py 的 build_screen_etf_page
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from engine import STRATEGIES_DIR, load_bars, load_strategy_config
from indicators import FactorEvaluator, stateful_signal
from tushare_utils import BENCHMARK_OF_UNIVERSE, ETF_POOL

TOML_PATH = STRATEGIES_DIR / "v11_plus.toml"

# 收益区间（交易日）
RET_WINDOWS: List[Tuple[str, int]] = [
    ("r1", 1),
    ("r5", 5),
    ("r20", 20),
    ("r120", 120),
]


def _trend_period(signal: Dict[str, Any], default: int = 20) -> int:
    """从 buy/sell/order_by 表达式里解析 trend_score2 的窗口，缺省 20"""
    texts: List[str] = [str(signal.get("order_by", ""))]
    texts += [str(x) for x in signal.get("buy_rules", [])]
    texts += [str(x) for x in signal.get("sell_rules", [])]
    for t in texts:
        m = re.search(r"trend_score2\s*\(\s*close\s*,\s*(\d+)\s*\)", t)
        if m:
            return int(m.group(1))
    return default


def _last_num(x: pd.Series, symbol: str) -> Optional[float]:
    try:
        v = x.get(symbol)
        if v is None:
            return None
        v = float(v)
        if np.isnan(v):
            return None
        return round(v, 6)
    except Exception:
        return None


def compute_etf_screen(
    toml_path: Path = TOML_PATH,
    start: str = "20200101",
    end: str = "20991231",
) -> Dict[str, Any]:
    """按 v11_plus.toml 计算 ETF 筛选表（最后交易日的截面）"""
    cfg = load_strategy_config(toml_path)
    universe: List[str] = list(cfg["universe"]["symbols"])
    signal: Dict[str, Any] = cfg["signal"]
    rsrs_cfg: Dict[str, Any] = cfg.get("rsrs", {})
    weight_cfg: Dict[str, Any] = cfg.get("weight", {})
    cash_symbol = str(weight_cfg.get("cash_symbol", "") or "")

    df = load_bars(list(dict.fromkeys(universe + ([cash_symbol] if cash_symbol else []))), start, end)
    if df.empty:
        raise RuntimeError(f"本地数据为空: {universe}")

    close_all = df.pivot(index="date", columns="symbol", values="adj_close").sort_index()
    high_all = df.pivot(index="date", columns="symbol", values="high").sort_index()
    low_all = df.pivot(index="date", columns="symbol", values="low").sort_index()
    # 与 engine 相同：QDII 偶发缺数，high/low 按 close 交易日对齐后 ffill
    high_all = high_all.reindex(close_all.index).ffill()
    low_all = low_all.reindex(close_all.index).ffill()
    close_all = close_all.ffill()

    # 承接腿（债券）不参与股票候选与信号计算，与 engine 一致
    symbols = [s for s in universe if s in close_all.columns and not (cash_symbol and s == cash_symbol)]
    close = close_all[symbols]
    high = high_all[symbols]
    low = low_all[symbols]
    dates = close_all.index
    if len(dates) < 2:
        raise RuntimeError("交易日不足，无法计算筛选指标")

    ev = FactorEvaluator(
        close, high, low,
        rsrs_n=int(rsrs_cfg.get("n", 18)),
        rsrs_m=int(rsrs_cfg.get("m", 600)),
    )

    tp = _trend_period(signal)
    buy_exprs = [str(x) for x in signal.get("buy_rules", [])]
    sell_exprs = [str(x) for x in signal.get("sell_rules", [])]
    buy_mats = [ev.eval(e) for e in buy_exprs]
    sell_mats = [ev.eval(e) for e in sell_exprs]
    buy_at_least = int(signal.get("buy_at_least_count", 1))
    sell_at_least = int(signal.get("sell_at_least_count", 1))

    if buy_mats:
        buy_cnt = sum(m.astype(float) for m in buy_mats)
        buy_ok = buy_cnt >= buy_at_least
    else:
        buy_cnt = pd.DataFrame(0.0, index=dates, columns=symbols)
        buy_ok = pd.DataFrame(False, index=dates, columns=symbols)
    if sell_mats:
        sell_cnt = sum(m.astype(float) for m in sell_mats)
        sell_ok = sell_cnt >= sell_at_least
    else:
        sell_cnt = pd.DataFrame(0.0, index=dates, columns=symbols)
        sell_ok = pd.DataFrame(False, index=dates, columns=symbols)

    sig = stateful_signal(buy_ok, sell_ok)                 # 1=持仓状态, 0=空仓
    order_by = str(signal.get("order_by", f"cs_zscore(trend_score2(close,{tp}))"))
    order_mat = ev.eval(order_by)                          # 排序分（横截面 zscore）
    ts2 = ev.eval(f"trend_score2(close,{tp})")             # trend_score2 原值
    rsrs = ev.eval("rsrs_right")                           # RSRS 右偏标准分

    last = dates[-1]
    r1 = (close.iloc[-1] / close.iloc[-2] - 1.0) if len(close) >= 2 else pd.Series(dtype=float)
    rets: Dict[str, pd.Series] = {}
    for key, w in RET_WINDOWS:
        if len(close) > w:
            rets[key] = close.iloc[-1] / close.iloc[-1 - w] - 1.0
        else:
            rets[key] = pd.Series(np.nan, index=close.columns)

    rows: List[Dict[str, Any]] = []
    for s in symbols:
        cs_val = _last_num(order_mat.loc[last], s)
        rows.append({
            "symbol": s,
            "name": ETF_POOL.get(s, ""),
            "role": "candidate",
            "cs": cs_val,
            "trend_score2": _last_num(ts2.loc[last], s),
            "rsrs_right": _last_num(rsrs.loc[last], s),
            "signal": int(sig.loc[last, s]) if s in sig.columns else 0,
            "buy_count": int(sig.loc[last, s]) if False else int(buy_cnt.loc[last, s]),
            "buy_need": buy_at_least,
            "buy_ok": bool(buy_ok.loc[last, s]),
            "sell_count": int(sell_cnt.loc[last, s]),
            "sell_need": sell_at_least,
            "sell_ok": bool(sell_ok.loc[last, s]),
            "r1": float(rets["r1"].get(s)) if pd.notna(rets["r1"].get(s)) else None,
            "r5": float(rets["r5"].get(s)) if pd.notna(rets["r5"].get(s)) else None,
            "r20": float(rets["r20"].get(s)) if pd.notna(rets["r20"].get(s)) else None,
            "r120": float(rets["r120"].get(s)) if pd.notna(rets["r120"].get(s)) else None,
        })

    # 默认按 TOML 的 order_by（cs_zscore）降序；无值排最后
    rows.sort(key=lambda r: (r["cs"] is None, -(r["cs"] or 0.0)))
    for i, r in enumerate(rows):
        r["rank"] = i + 1

    # 承接腿（债券 ETF）单独一行，只给收益，不参与排名/信号
    cash_row: Optional[Dict[str, Any]] = None
    if cash_symbol and cash_symbol in close_all.columns:
        c = close_all[cash_symbol]
        def _cr(w: int):
            if len(c) > w:
                return float(c.iloc[-1] / c.iloc[-1 - w] - 1.0)
            return None
        cash_row = {
            "symbol": cash_symbol,
            "name": ETF_POOL.get(cash_symbol, ""),
            "role": "cash",
            "r1": _cr(1), "r5": _cr(5), "r20": _cr(20), "r120": _cr(120),
        }

    return {
        "as_of": last.strftime("%Y-%m-%d"),
        "toml": toml_path.name,
        "strategy_name": cfg.get("name", ""),
        "universe": universe,
        "cash_symbol": cash_symbol,
        "topk": int(signal.get("topk", 4)),
        "buffer": int(signal.get("buffer", 1)),
        "order_by": order_by,
        "buy_rules": buy_exprs,
        "sell_rules": sell_exprs,
        "buy_at_least_count": buy_at_least,
        "sell_at_least_count": sell_at_least,
        "rsrs": {"n": int(rsrs_cfg.get("n", 18)), "m": int(rsrs_cfg.get("m", 600))},
        "trend_period": tp,
        "benchmark": cfg.get("backtest", {}).get("benchmark", BENCHMARK_OF_UNIVERSE),
        "rows": rows,
        "cash": cash_row,
    }


if __name__ == "__main__":
    data = compute_etf_screen()
    print("as_of:", data["as_of"], "| rows:", len(data["rows"]), "| order_by:", data["order_by"])
    for r in data["rows"]:
        print(
            f'{r["rank"]:>2} {r["symbol"]} {r["name"]:<22} cs={r["cs"]:>7.3f} '
            f'ts2={r["trend_score2"]:>7.3f} rsrs={r["rsrs_right"]:>7.3f} '
            f'sig={r["signal"]} 昨={r["r1"]*100:>6.2f}% 周={r["r5"]*100:>6.2f}% '
            f'20={r["r20"]*100:>6.2f}% 半年={r["r120"]*100:>6.2f}%'
        )

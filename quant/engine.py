"""统一回测引擎（场外基金 + 场内 ETF，TOML 驱动，引擎独立）

设计：
- 引擎只做编排：TOML 装载 → 数据加载 → indicators（因子/指标/绩效）→ 执行循环
- 指标计算唯一出处：indicators.py（trend_score2 / rsrs_right / cs_zscore /
  FactorEvaluator 表达式 / calc_metrics / stateful_signal 全部复用）
- 两种策略类型（按 TOML 段落自动识别）：
  1. [weights]  → static  恒定权重定期再平衡（场外基金组合，月/季频）
  2. [signal]   → signal  有状态信号轮动（v11 型：买入触发→持仓资格保持
     直到卖出触发；order_by 排名 topk + 持仓 buffer；等权 + max_weight 上限）
- 数据：data/<symbol>.csv，按代码后缀自动识别（.OF 场外净值 / .SH .SZ 场内日线），
  同池可混合；场外无 high/low 时 RSRS 表达式自动报错提示
- 口径：T 收盘信号 T 收盘成交（无未来函数）、换手 × 佣金、
  年化收益 = CAGR（(终值/初值)^(252/交易日)），与 labx/聚宽版可比

用法：
  python engine.py                          # 跑全部策略
  python engine.py -s <策略名>              # 单个策略（strategies/<策略名>.toml）
  python engine.py -s <策略名> --start 20200101 --end 20251231
  python engine.py -s <静态策略> --freq monthly --cost 0.0005

兼容层（report.py / daily_update.py 等旧入口）：
  run_backtest(weights, ...)     → 静态权重回测（BacktestResult）
  run_toml(path, ...)            → 按类型自动分发
  load_strategy_config / list_strategies / STRATEGIES_DIR
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

try:
    import tomllib
except ImportError:
    import tomli as tomllib  # type: ignore

from tushare_utils import DATA_DIR, ETF_POOL, FUND_POOL, INDUSTRY_ETF_POOL
from indicators import (
    FactorEvaluator,
    calc_metrics,
    stateful_signal,
)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

STRATEGIES_DIR = Path(__file__).parent / "strategies"

DEFAULT_START = "20200101"
DEFAULT_END = "20991231"
DEFAULT_COST = 0.0005  # 静态策略单边调仓成本


# ---------------------------------------------------------------------------
# 数据加载（场外 / 场内统一）
# ---------------------------------------------------------------------------

def _name_of(sym: str) -> str:
    for pool in (ETF_POOL, FUND_POOL, INDUSTRY_ETF_POOL):
        if sym in pool:
            return pool[sym]
    return sym


def load_bars(symbols: Sequence[str], start: str = DEFAULT_START, end: str = DEFAULT_END) -> pd.DataFrame:
    """加载一组标的的本地 CSV（场外净值 / 场内日线同构：8 列长表）

    symbol 后缀自动识别类型；缺数据文件直接报错并指明路径。
    """
    parts: List[pd.DataFrame] = []
    missing: List[str] = []
    for sym in symbols:
        path = DATA_DIR / f"{sym}.csv"
        if not path.exists():
            missing.append(str(path))
            continue
        df = pd.read_csv(path, parse_dates=["date"])
        parts.append(df)
    if missing:
        raise FileNotFoundError(f"本地数据缺失: {missing}（请先运行 tushare_utils.py 下载数据）")
    if not parts:
        return pd.DataFrame(columns=["date", "symbol", "close", "adj_close"])
    df = pd.concat(parts, ignore_index=True)
    df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]
    return df.sort_values(["date", "symbol"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 策略一：signal 有状态信号轮动（v11 型）
# ---------------------------------------------------------------------------

def _update_drift(drift_w: Dict[str, float], day_ret: pd.Series, port: float) -> Dict[str, float]:
    """更新漂移权重：持仓份额不变，价格变化 → 市值占比重新归一。

    drift_w[sym] = 前一日权重 × (1 + 当日收益) / (1 + 组合当日收益)。
    现金部分（1 - Σdrift_w）按 0 收益自然保持。
    """
    if not drift_w:
        return {}
    r = sum(w * day_ret.get(s, 0.0) for s, w in drift_w.items())
    denom = 1.0 + r
    if denom <= 0:
        return {s: 0.0 for s in drift_w}
    return {s: w * (1 + day_ret.get(s, 0.0)) / denom for s, w in drift_w.items()}


def run_signal_strategy(cfg: Dict[str, Any], start: str, end: str) -> Dict[str, Any]:
    """跑有状态信号轮动策略

    语义（对齐 labx 原版引擎）：
    - buy_rules 满足 buy_at_least_count → 当日获得持仓资格并保持（ffill），
      直到 sell_rules 满足 sell_at_least_count 触发离场
    - 选股池 = sig>0 的标的，按 order_by 排名取 topk，buffer 名单中已持有的保留
      （strict：非持仓 buffer 等量顶替 top 中非持仓）
    - 权重 = max_weight 等权（不足 topk 时剩余为现金）
    - T 收盘信号 T 收盘成交；换手 × 佣金；权重偏差 < threshold 不调仓
    """
    universe = list(cfg["universe"]["symbols"])
    signal = cfg["signal"]
    rsrs_cfg = cfg.get("rsrs", {})
    weight_cfg = cfg.get("weight", {})
    reb_cfg = cfg.get("rebalance", {})
    bt_cfg = cfg.get("backtest", {})

    name = cfg.get("id", {}).get("name", cfg.get("name", "signal strategy"))
    topk = int(signal.get("topk", signal.get("order_by_topk", 4)))
    buffer = int(signal.get("buffer", signal.get("order_by_topk_buffer", 1)))
    buy_at_least = int(signal.get("buy_at_least_count", 1))
    sell_at_least = int(signal.get("sell_at_least_count", 1))
    order_by = signal.get("order_by", "cs_zscore(close)")
    max_weight = float(weight_cfg.get("max_weight", 0.25))
    period = reb_cfg.get("period", "daily")
    threshold = float(reb_cfg.get("threshold", 0.05))

    # ---- 权重归一化（可选）----
    # normalize=true 时 w = min(max_weight, 1/n)，即「不满 topk 时也不留白」；
    # 恒有 w <= 1/n，永不隐含杠杆。max_weight 仍作为单标的上限。
    normalize = bool(weight_cfg.get("normalize", False))

    # ---- 闲置资金承接腿（可选）----
    # 目标权重合计 < 1 时，差额配到 cash_symbol（如债券 ETF），
    # 避免大量资金长期零收益。cash_symbol 不参与股票候选竞争。
    #
    # 关于「承接腿的阈值」：不需要单独一个 cash_threshold。
    # 承接腿的重置时机由「股票腿是否真的调仓」决定（见 _execute），
    # 股票腿不动时承接腿保持旧权重一起漂移，因此它天然不会被每日微调。
    # 早期版本曾引入 cash_threshold，实测是死参数（从未被读取），已删除。
    cash_symbol = str(weight_cfg.get("cash_symbol", "") or "")

    daily_exit = bool(reb_cfg.get("daily_exit", False))  # RRG 型：离场信号每日生效
    daily_entry = bool(reb_cfg.get("daily_entry", False))  # CTA 型：非调仓日事件触发补仓
    entry_delay = int(reb_cfg.get("entry_delay", 0))  # 买入信号延迟 N 天确认（>=0）
    commission = float(bt_cfg.get("commission", 0.0001))
    benchmark_code = bt_cfg.get("benchmark", "") or cfg.get("benchmark", "")

    # ---- 估值 boost（可选）----
    val_cfg = cfg.get("valuation", {})
    val_mode = val_cfg.get("mode", "none")  # none / boost / gate
    val_max = float(val_cfg.get("max_pct", 0.80))
    val_lookback = int(val_cfg.get("lookback", 750))

    # ---- 基准趋势风控（可选）----
    bench_filter = bool(cfg.get("bench_filter", {}).get("enabled", False))
    bench_ma_w = int(cfg.get("bench_filter", {}).get("ma", 200))

    # ---- 集中度风控（可选，中金三象限简化：月末集中度超阈值清仓）----
    conc_cfg = cfg.get("conc_filter", {})
    conc_enabled = bool(conc_cfg.get("enabled", False))
    conc_topk = int(conc_cfg.get("topk", 3))
    conc_window = int(conc_cfg.get("window", 60))
    conc_threshold = float(conc_cfg.get("threshold", 0.6))

    df = load_bars(list(dict.fromkeys(universe + ([cash_symbol] if cash_symbol else []))), start, end)
    if df.empty:
        raise RuntimeError(f"[{name}] 本地数据为空: {universe}")

    close_all = df.pivot(index="date", columns="symbol", values="adj_close").sort_index()
    high = df.pivot(index="date", columns="symbol", values="high").sort_index()
    low = df.pivot(index="date", columns="symbol", values="low").sort_index()
    # QDII 等偶发缺数：对齐 close 交易日，high/low ffill
    high = high.reindex(close_all.index).ffill()
    low = low.reindex(close_all.index).ffill()
    close_all = close_all.ffill()

    # 承接腿（债券 ETF 等）不参与股票候选与信号计算，只做资金容器。
    # 若承接腿同时出现在 universe 里（v11_plus 就是这种情况），
    # 必须从候选池剔除——否则它会今天靠信号入选、明天当闲置资金承接，
    # 同一标的双角色反复进出，实测把交易笔数从 1471 虚增到 1900+。
    has_cash = bool(cash_symbol) and cash_symbol in close_all.columns
    symbols = [s for s in universe
               if s in close_all.columns and not (has_cash and s == cash_symbol)]
    close = close_all[symbols]
    dates = close_all.index

    if has_cash:
        print(f"[{name}] 承接腿: {cash_symbol}（闲置资金配置，不参与股票候选）")

    # 池子太小会让 topk + buffer 永远取不满，结果是一笔都不交易且完全静默。
    # 这是新手配 TOML 最容易踩的坑（池 3 只、topk 4 → 全期空仓、收益 0%），
    # 提前警告比让人盯着 0.00% 猜原因友好得多。
    if len(symbols) < topk + buffer:
        print(
            f"[{name}] 警告: 标的池只有 {len(symbols)} 只，但 topk + buffer = "
            f"{topk + buffer} -> 横截面永远不足，回测将全程空仓。"
            f"请调小 topk/buffer，或扩充 [universe]"
        )

    # ---- benchmark 加载（rs_ratio / 基准风控需要）----
    bench: Optional[pd.Series] = None
    bench_ma: Optional[pd.Series] = None
    if benchmark_code and (benchmark_code in universe or (DATA_DIR / f"{benchmark_code}.csv").exists()):
        bdf = df[df["symbol"] == benchmark_code].set_index("date")["adj_close"].sort_index()
        if bdf.empty:
            bpath = DATA_DIR / f"{benchmark_code}.csv"
            if bpath.exists():
                b = pd.read_csv(bpath, parse_dates=["date"]).set_index("date")["adj_close"].sort_index()
                bdf = b[(b.index >= dates[0]) & (b.index <= dates[-1])]
        if not bdf.empty:
            bench = bdf.reindex(dates).ffill()
            if bench_filter:
                bench_ma = bench.rolling(bench_ma_w).mean()

    # ---- SW 估值分位（pe_pct 需要时加载）----
    sw_pe_pct = None
    needs_flow = "share_chg" in str(order_by) or any(
        "flow_state" in r or "share_chg" in r
        for r in signal.get("buy_rules", []) + signal.get("sell_rules", [])
        + reb_cfg.get("entry_rules", [])
    )
    if val_mode in ("boost", "gate") or "pe_pct" in order_by or any(
        "pe_pct" in r for r in signal.get("buy_rules", []) + signal.get("sell_rules", [])
    ):
        from indicators import load_sw_pe_pct
        sw_pe_pct = load_sw_pe_pct(val_lookback)
        if sw_pe_pct.empty:
            print(f"[{name}] 警告: 本地无 SW 估值数据（data/sw_val_*.csv），估值门控降级为 none")
            val_mode = "none"

    # ---- ETF 份额日变动率（share_chg / flow_state 需要时加载）----
    share_chg = None
    if needs_flow:
        from indicators import load_share_chg
        share_chg = load_share_chg(list(symbols))
        if share_chg.empty:
            # 策略显式依赖 flow_state / share_chg，数据缺失不能静默降级成
            # 空矩阵（会在 np.select 里炸出难懂的 numpy 错误），直接给出可执行提示。
            raise RuntimeError(
                f"[{name}] 策略使用 flow_state / share_chg 因子，但本地无份额数据。"
                f"请先运行：python tushare_utils.py --share --start 20190101"
            )

    print(f"[{name}] 计算因子（{len(symbols)} 只标的）...")
    ev = FactorEvaluator(
        close, high, low,
        open_=df.pivot(index="date", columns="symbol", values="open").sort_index().reindex(close.index),
        volume=df.pivot(index="date", columns="symbol", values="volume").sort_index().reindex(close.index),
        rsrs_n=int(rsrs_cfg.get("n", 18)), rsrs_m=int(rsrs_cfg.get("m", 600)),
        benchmark=bench, sw_pe_pct=sw_pe_pct, share_chg=share_chg,
    )

    # ---- 信号矩阵（有状态）----
    buy_mats = [ev.eval(r) for r in signal.get("buy_rules", [])]
    sell_mats = [ev.eval(r) for r in signal.get("sell_rules", [])]
    if buy_mats:
        buy_ok = sum(m.astype(float) for m in buy_mats) >= buy_at_least
    else:
        buy_ok = pd.DataFrame(False, index=dates, columns=symbols)
    if sell_mats:
        sell_ok = sum(m.astype(float) for m in sell_mats) >= sell_at_least
    else:
        sell_ok = pd.DataFrame(False, index=dates, columns=symbols)

    # ---- 买入延迟确认（可选）----
    # entry_delay > 0 时，条件满足后延迟 N 天再触发买入信号。
    # 这会把 buy_ok 向下平移 N 天：T 日满足 → T+N 日才真正变为可买入状态。
    # sell_ok 仍按 T 日生效，离场不延迟。注意 shift 会在开头产生 NaN，填 False。
    if entry_delay > 0:
        buy_ok = buy_ok.shift(entry_delay).fillna(False).astype(bool)

    sig = stateful_signal(buy_ok, sell_ok)
    order_mat = ev.eval(order_by)
    # 日频事件进场的触发条件：
    # [rebalance] entry_rules（独立表达式，如事件触发），缺省沿用 buy_ok
    entry_rules = reb_cfg.get("entry_rules", [])
    if daily_entry and entry_rules:
        entry_mats = [ev.eval(r) for r in entry_rules]
        entry_count = int(reb_cfg.get("entry_at_least_count", 1))
        buy_ok_today = sum(m.astype(float) for m in entry_mats) >= entry_count
    else:
        buy_ok_today = buy_ok

    # ---- 估值 boost 排序系数（乘到 order_by 上；低估值优先）----
    val_stats: Dict[str, Any] = {"blocked": 0}
    val_boost_coef: Optional[pd.DataFrame] = None
    val_gate_mask: Optional[pd.DataFrame] = None
    if val_mode == "boost" and sw_pe_pct is not None:
        pct = sw_pe_pct.reindex(dates).ffill().reindex(columns=symbols)
        val_boost_coef = (1.0 - 0.5 * pct.fillna(0.5)).clip(lower=0.1)  # NaN 取中位 0.5 中性
    elif val_mode == "gate" and sw_pe_pct is not None:
        pct = sw_pe_pct.reindex(dates).ffill().reindex(columns=symbols)
        val_gate_mask = (pct >= val_max).fillna(False)

    # 调仓周期闸门（默认日频；monthly/weekly 为月末/周末最后交易日）
    if period == "weekly":
        gate = pd.Series(
            [i == len(dates) - 1 or dates[i + 1].week != d.week for i, d in enumerate(dates)],
            index=dates,
        )
    elif period == "monthly":
        gate = pd.Series(
            [i == len(dates) - 1 or dates[i + 1].month != d.month for i, d in enumerate(dates)],
            index=dates,
        )
    else:
        gate = pd.Series(True, index=dates)

    # 集中度风控矩阵（月末口径：宽表同值，> threshold 触发清仓）
    conc_mat: Optional[pd.DataFrame] = None
    if conc_enabled:
        from indicators import concentration
        vol_mat = df.pivot(index="date", columns="symbol", values="volume").sort_index()
        vol_mat = vol_mat.reindex(close.index).reindex(columns=close.columns)
        conc_mat = concentration(vol_mat, conc_topk, conc_window).reindex(dates)

    # ---- 主循环 ----
    # positions 记录目标权重；drift_w 记录漂移后实际权重（市值占比）。
    # 每日收益按漂移权重计（真实组合语义）；rebalance 阈值对漂移权重判断。
    port = 1.0
    navs: List[float] = []
    positions: Dict[str, float] = {}
    drift_w: Dict[str, float] = {}  # 漂移后实际权重（当日收盘口径）
    n_trades = 0
    weight_rows: List[Dict[str, Any]] = []
    trade_records: List[Dict[str, Any]] = []

    def _execute(new_pos: Dict[str, float], d_str: str, trigger: str = "") -> None:
        """按目标持仓执行调仓（含佣金），并记录交易。

        阈值对「漂移权重 vs 目标权重」判断：偏差 < threshold 不动
        （持仓保留漂移权重，不记录调仓）；清仓（目标 0）不受阈值保护，
        必须执行——卖出信号无条件离场。

        承接腿（cash_symbol）例外：它必须是严格残差 1 - Σ股票权重，
        绝不能参与阈值冻结。否则股票腿照常加仓、承接腿被冻在旧权重，
        两者合计会超过 100%（实测曾达 116%，即隐含杠杆）。
        """
        nonlocal port, positions, drift_w, n_trades
        d_ts = pd.Timestamp(d_str)

        # 1) 先定股票腿（走普通阈值保护）
        stock_targets = {s: w for s, w in new_pos.items()
                         if not (has_cash and s == cash_symbol)}
        held_stock = {s: w for s, w in drift_w.items()
                      if not (has_cash and s == cash_symbol)}
        for sym in set(stock_targets) | set(held_stock):
            old_w = held_stock.get(sym, 0.0)
            new_w = stock_targets.get(sym, 0.0)
            if sym in held_stock and new_w > 0 and abs(new_w - old_w) < threshold:
                stock_targets[sym] = old_w
            elif new_w <= 0:
                stock_targets.pop(sym, None)

        # 注意：这里不做「总仓位缩放」。
        # 目标层面由 min(max_weight, 1/n) 保证 n*w <= 1，绝不会超配；
        # 而漂移后合计略高于 1（v11 实测 1.035）是价格涨跌导致的正常
        # 组合漂移，不是杠杆，无需也不该压回。若强行 scale，会破坏上面
        # 的阈值保护（每只被等比缩小 → 每天产生微小调仓）：
        #   v11  交易 1228 → 1735，CAGR 31.96% → 31.61%
        #   plus 交易 1519 → 2085，CAGR 35.57% → 33.19%

        # 2) 承接腿：只在「股票腿确有调仓」时重置
        # 若每天都按残差重设，债券腿会随价格漂移被每日微调（实测 300+ 笔），
        # 换手与成本都白增。正确做法：股票腿不动 → 债券腿也不动，
        # 让整个组合一起漂移；股票腿调仓 → 用剩余资金配平。
        #
        # 关于「残差为负」：阈值保护会把盈利仓位回填成漂移权重
        # （这是 v11 的原生设计，收益正来自让盈利仓跑），
        # 因此股票腿合计可能瞬时 > 1（v11 实测 1.035，plus 因 normalize
        # 在极端日可达 1.16）。此时组合已经没有闲置资金，
        # 承接腿必须清零，绝不能按负残差「反向配资」。
        stock_changed = False
        for sym in set(stock_targets) | set(held_stock):
            if abs(stock_targets.get(sym, 0.0) - held_stock.get(sym, 0.0)) > 1e-9:
                stock_changed = True
                break

        final: Dict[str, float] = {s: w for s, w in stock_targets.items() if w > 0}
        if has_cash:
            old_cash = drift_w.get(cash_symbol, 0.0)
            residual = 1.0 - sum(final.values())
            can_trade_cash = not pd.isna(close_all.loc[d_ts, cash_symbol])
            if residual <= 1e-9:
                pass                      # 无闲置资金 → 不持承接腿
            elif stock_changed and can_trade_cash:
                final[cash_symbol] = residual
            elif old_cash > 0 and can_trade_cash:
                final[cash_symbol] = old_cash   # 股票腿没动 → 承接腿保持

        turnover = 0.0
        for sym in set(final) | set(drift_w):
            old_w = drift_w.get(sym, 0.0)
            new_w = final.get(sym, 0.0)
            if abs(new_w - old_w) < 1e-9:
                continue
            turnover += abs(new_w - old_w)
            n_trades += 1
            action = "卖出" if new_w == 0.0 else (
                "买入" if old_w == 0.0 else ("加仓" if new_w > old_w else "减仓")
            )
            trade_records.append({
                "date": d_str, "symbol": sym, "name": _name_of(sym),
                "action": action, "prev_weight": old_w, "target_weight": new_w,
                "trigger": trigger,
            })
        if turnover > 0:
            port *= (1 - turnover * commission)
        positions = {s: w for s, w in final.items() if w > 0}
        # 调仓后漂移权重 = 目标权重
        drift_w = dict(positions)

    def _targets(selected: List[str], d: pd.Timestamp) -> Dict[str, float]:
        """按候选列表生成目标权重

        - 普通模式：每只固定 max_weight（不足 topk 时剩余为现金，v11 原语义）
        - normalize=true：w = min(max_weight, 1/n)，不满 topk 也不留白，
          且恒有 w <= 1/n，永不隐含杠杆
        - cash_symbol 存在时，权重合计 < 1 的差额配给承接腿
        """
        if not selected:
            return {}
        n = len(selected)
        if normalize:
            w = min(max_weight, 1.0 / n)
        else:
            w = max_weight
        out = {s: w for s in selected}
        idle = 1.0 - w * n
        if has_cash and idle > 1e-9:
            px = close_all.loc[d, cash_symbol]
            if not pd.isna(px):
                out[cash_symbol] = idle
        return out

    def _execute_partial_exit(exited: List[str], d_str: str) -> None:
        """daily_exit 分支：仅卖出指定持仓（其余保持不动，权重不变）"""
        nonlocal port, positions, drift_w, n_trades
        if not exited:
            return
        turnover = 0.0
        for sym in exited:
            old_w = drift_w.get(sym, 0.0)
            turnover += old_w
            n_trades += 1
            trade_records.append({
                "date": d_str, "symbol": sym, "name": _name_of(sym),
                "action": "卖出(日频退出)", "prev_weight": old_w, "target_weight": 0.0,
                "trigger": "信号离场",
            })
            positions.pop(sym, None)
            drift_w.pop(sym, None)
        if turnover > 0:
            port *= (1 - turnover * commission)

    for t, d in enumerate(dates):
        # ---- 1. 当日收益（昨收 → 今收，持仓按漂移权重享受今日收益）----
        if t > 0 and positions:
            day_ret = close_all.iloc[t] / close_all.iloc[t - 1] - 1.0
            r = sum(drift_w[sym] * day_ret.get(sym, 0.0) for sym in positions)
            port *= (1 + r)
            # 漂移权重更新：份额不变，价格变化 → 权重重新归一
            drift_w = _update_drift(drift_w, day_ret, port)

        d_str = d.strftime("%Y%m%d")

        # ---- 1.9 每日生效分支：基准风控 + 信号离场（daily_exit 语义）----
        # RRG 型策略（[rebalance] daily_exit=true）离场不等周频：跌出当日即卖。
        # 卖出后：空仓 → 跳过周频闸门；仍有持仓 → 继续当日周五流程。
        if daily_exit and positions:
            # 基准趋势风控：benchmark < MA 时全清仓
            if bench_filter and bench_ma is not None and not pd.isna(bench_ma.loc[d]) \
                    and bench.loc[d] < bench_ma.loc[d]:
                _execute({}, d_str, "基准风控")
                navs.append(port)
                continue
            # 信号离场：sig 掉 0 的持仓当日卖出
            exited = [s for s in positions
                      if s in sig.columns and sig.loc[d, s] <= 0]
            if exited:
                _execute_partial_exit(exited, d_str)
                if positions:
                    weight_rows.append({"date": d_str, **{s: drift_w.get(s, 0.0) for s in symbols}})
                if not positions:
                    navs.append(port)
                    continue

        # ---- 调仓周期闸门 ----
        if not gate.iloc[t]:
            # ---- 1.95 日频事件进场（非调仓日补仓，可选）----
            # 当日 buy 条件触发（sig 由 0→1）且有空位 → 按排序补 1 个
            # （含空仓状态：空位 = topk - len(positions) > 0）
            if daily_entry and len(positions) < topk:
                newly = [s for s in symbols if s not in positions and buy_ok_today.loc[d, s]]
                if newly:
                    scores = order_mat.loc[d].reindex(newly).dropna()
                    if len(scores):
                        s_new = scores.sort_values(ascending=False).index[0]
                        cand = list(positions) + [s_new]
                        targets = _targets(cand, d)
                        _execute(targets, d_str, "事件进场")
                        if positions:
                            weight_rows.append({"date": d_str, **{s: drift_w.get(s, 0.0) for s in symbols}})
            navs.append(port)
            continue

        # ---- 周期闸门内的完整信号 ----
        # 基准趋势风控：触发期间既清仓也禁止新买入（对 daily_exit / 周频均生效）
        if bench_filter and bench_ma is not None and not pd.isna(bench_ma.loc[d]) \
                and bench.loc[d] < bench_ma.loc[d]:
            if positions:
                _execute({}, d_str, "基准风控")
            navs.append(port)
            continue

        # ---- 1.96 集中度风控（月末口径）：集中度分位 > 阈值 → 全清仓 ----
        if conc_mat is not None:
            cv = conc_mat.loc[d].dropna()
            if len(cv) and float(cv.iloc[0]) > conc_threshold:
                if positions:
                    _execute({}, d_str, "集中度风控")
                navs.append(port)
                continue

        # ---- 2. T 收盘信号 ----
        order_row = order_mat.loc[d]
        valid = order_row.dropna()
        if len(valid) < topk + buffer:
            # 横截面样本不足 → 空仓
            if positions:
                _execute({}, d_str, "横截面不足")
                weight_rows.append({"date": d_str, **{s: 0.0 for s in symbols}})
            navs.append(port)
            continue

        pool = [s for s in symbols if sig.loc[d, s] > 0]
        if not pool:
            if positions:
                _execute({}, d_str, "信号离场")
                weight_rows.append({"date": d_str, **{s: 0.0 for s in symbols}})
            navs.append(port)
            continue

        # ---- 2.1 估值 gate：高分位行业从候选池剔除（可选）----
        if val_gate_mask is not None:
            blocked = [s for s in pool if val_gate_mask.loc[d, s]]
            if blocked:
                val_stats["blocked"] += len(blocked)
                pool = [s for s in pool if s not in blocked]
            if not pool:
                if positions:
                    _execute({}, d_str, "估值剔除")
                navs.append(port)
                continue

        # ---- 3. 排名 + topK + 持仓 buffer ----
        # boost 模式：排序分 = order_by × 估值系数（低估值优先）
        if val_boost_coef is not None:
            scores = order_row * val_boost_coef.loc[d]
        else:
            scores = order_row
        ranked = scores.reindex(pool).dropna().sort_values(ascending=False)
        top = list(ranked.index[:topk])
        buffer_syms = list(ranked.index[topk:topk + buffer])
        holdings = set(positions.keys())
        keep = [s for s in buffer_syms if s in holdings]
        if keep and len(top) > len(keep):
            to_drop = [s for s in top if s not in holdings][-len(keep):]
            top = [s for s in top if s not in to_drop]
        candidates = list(dict.fromkeys(top + keep))  # 去重保序
        if len(candidates) > topk:
            candidates = candidates[:topk]

        targets = _targets(candidates, d)
        _execute(targets, d_str)
        if positions:
            weight_rows.append({"date": d_str, **{s: drift_w.get(s, 0.0) for s in symbols}})

        navs.append(port)

    nav = pd.Series(navs, index=dates)
    metrics = calc_metrics(nav, n_trades)
    metrics["val_stats"] = val_stats if val_mode != "none" else None
    return {
        "name": name,
        "nav": nav,
        "weights": pd.DataFrame(weight_rows) if weight_rows else pd.DataFrame(),
        "metrics": metrics,
        "positions": [
            {"symbol": s, "name": _name_of(s), "weight": w}
            for s, w in drift_w.items()
        ],
        "trades": trade_records,
    }


# ---------------------------------------------------------------------------
# 策略二：static 恒定权重定期再平衡（场外基金组合）
# ---------------------------------------------------------------------------

@dataclass
class BacktestResult:
    name: str
    nav: pd.Series
    weights: pd.DataFrame
    metrics: Dict[str, Any] = field(default_factory=dict)
    positions: List[Dict[str, Any]] = field(default_factory=list)
    trades: List[Dict[str, Any]] = field(default_factory=list)


def run_backtest(
    weights_cfg: Dict[str, float],
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    freq: str = "quarterly",
    cost: float = DEFAULT_COST,
) -> BacktestResult:
    """执行恒定市值再平衡回测（场外基金组合，兼容旧接口）"""
    symbols = list(weights_cfg.keys())
    raw_df = load_bars(symbols, start, end)
    if raw_df.empty:
        raise RuntimeError("本地数据为空，请先运行 tushare_utils.py 下载数据")

    raw = raw_df.pivot(index="date", columns="symbol", values="adj_close").sort_index()

    # 交易日历：任一基金有净值即算交易日；QDII 滞后用 ffill 对齐
    raw = raw.dropna(how="all")
    piv = raw.ffill().bfill()
    available = raw.notna()

    if piv.empty:
        raise RuntimeError("目标基金在指定区间内无有效净值数据")

    ret = piv.pct_change().fillna(0.0)
    dates = ret.index

    w0 = np.array([weights_cfg.get(s, 0.0) for s in piv.columns], dtype=float)
    w0 = w0 / w0.sum()

    def _normalize_avail(t: int) -> np.ndarray:
        avail = available.iloc[t].values
        w = w0 * avail
        s = w.sum()
        return w / s if s > 0 else w

    # 再平衡周期标记
    if freq == "monthly":
        periods = pd.Series([d.strftime("%Y%m") for d in dates], index=dates)
    elif freq == "quarterly":
        periods = pd.Series(
            [f"{d.year}Q{(d.month - 1) // 3 + 1}" for d in dates], index=dates
        )
    else:
        raise ValueError(f"未知频率 {freq}，仅支持 monthly / quarterly")

    port = 1.0
    navs, weight_rows = [], []
    weights = _normalize_avail(0)
    last_period = None
    trade_records: List[Dict[str, Any]] = []
    prev_weights = {s: float(w) for s, w in zip(piv.columns, weights)}

    for t, d in enumerate(dates):
        r = ret.loc[d].values
        p = periods.loc[d]
        if last_period is not None and p != last_period:
            d_str = d.strftime("%Y%m%d")
            new_weights = _normalize_avail(t)
            for s, w_old, w_new in zip(piv.columns, prev_weights.values(), new_weights):
                if abs(w_new - w_old) >= 0.005:
                    avail = bool(available.iloc[t][s])
                    if not avail:
                        action = "未上市"
                    elif w_old == 0.0 and w_new > 0:
                        action = "买入"
                    elif w_old > 0 and w_new == 0.0:
                        action = "卖出"
                    elif w_new > w_old:
                        action = "加仓"
                    else:
                        action = "减仓"
                    trade_records.append({
                        "date": d_str, "symbol": s,
                        "name": _name_of(s),
                        "action": action,
                        "prev_weight": float(w_old), "target_weight": float(w_new),
                    })
            prev_weights = {s: float(w) for s, w in zip(piv.columns, new_weights)}
            weights = new_weights
            port *= (1 - cost)
            weight_rows.append({"date": d_str, **dict(zip(piv.columns, weights.round(4)))})
        # 未上市基金收益按 0 处理
        r_eff = r * available.iloc[t].values
        port *= (1 + (weights * r_eff).sum())
        navs.append(port)
        last_period = p

    nav = pd.Series(navs, index=dates)
    metrics = calc_metrics(nav, len(weight_rows))
    return BacktestResult(
        name="",
        nav=nav,
        weights=pd.DataFrame(weight_rows) if weight_rows else pd.DataFrame(),
        metrics=metrics,
        positions=[
            {"symbol": s, "name": _name_of(s), "weight": float(w)}
            for s, w in zip(piv.columns, weights) if w > 0
        ],
        trades=trade_records,
    )


# ---------------------------------------------------------------------------
# TOML 装载与统一入口
# ---------------------------------------------------------------------------

def load_strategy_config(path: Path) -> Dict[str, Any]:
    """读取 TOML 策略配置（原始 dict）"""
    if not path.exists():
        raise FileNotFoundError(f"策略文件不存在: {path}")
    with open(path, "rb") as f:
        return tomllib.load(f)


def list_strategies() -> List[str]:
    """列出 strategies/ 下所有 .toml 策略文件名"""
    return sorted([p.stem for p in STRATEGIES_DIR.glob("*.toml")])


def strategy_type(cfg: Dict[str, Any]) -> str:
    """识别策略类型：signal（[signal] 段）或 static（[weights] 段）"""
    if "signal" in cfg:
        return "signal"
    if "weights" in cfg:
        return "static"
    raise ValueError("TOML 缺少 [signal] 或 [weights] 段，无法识别策略类型")


def run_toml(
    path: Path,
    start: Optional[str] = None,
    end: Optional[str] = None,
    freq: Optional[str] = None,
    cost: Optional[float] = None,
):
    """按 TOML 自动分发到 signal / static 策略执行器

    显式传入的 start/end/freq/cost 覆盖 TOML 内的默认值。
    返回：signal → dict（run_v11 同构）；static → BacktestResult。
    """
    cfg = load_strategy_config(Path(path))
    stype = strategy_type(cfg)
    bt = cfg.get("backtest", {})
    _start = start or bt.get("start_date", DEFAULT_START)
    _end = end or bt.get("end_date", "") or DEFAULT_END

    if stype == "signal":
        return run_signal_strategy(cfg, _start, _end)
    weights = cfg.get("weights", {})
    _freq = freq or cfg.get("rebalance", {}).get("period", "quarterly")
    _cost = cost if cost is not None else float(bt.get("commission", DEFAULT_COST))
    res = run_backtest(weights, _start, _end, _freq, _cost)
    res.name = cfg.get("name", Path(path).stem)
    return res


def print_result(res, is_signal: bool = False, weights_cfg: Optional[Dict[str, float]] = None) -> None:
    """打印回测结果（signal dict / static BacktestResult 通用）"""
    if isinstance(res, dict):
        name, nav, m = res["name"], res["nav"], res["metrics"]
    else:
        name, nav, m = res.name, res.nav, res.metrics
    print(f"\n===== {name} =====")
    print(f"区间: {nav.index[0].date()} ~ {nav.index[-1].date()}")
    print(f"年化收益(CAGR): {m['annual_return']:.2%}")
    print(f"年化波动: {m['annual_vol']:.2%}")
    print(f"夏普比率: {m['sharpe']:.2f}")
    print(f"最大回撤: {m['max_drawdown']:.2%}")
    print(f"累计收益: {m['total_return']:.2%}")
    print(f"交易笔数: {m['n_rebalance']}")
    print("\n逐年收益:")
    for y, r in m["yearly"].items():
        print(f"  {y}: {r:.2%}")
    if is_signal:
        print("\n当前持仓:")
        positions = res["positions"]
        if not positions:
            print("  (空仓)")
        for p in positions:
            print(f"  {p['symbol']} {p['name']}: {p['weight']:.1%}")
    if weights_cfg:
        print("\n目标权重（本金 100 万的金额）:")
        for sym, w in weights_cfg.items():
            print(f"  {sym}  {_name_of(sym)}:  {w:.0%}  ({w * 100:.0f} 万)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="统一回测引擎：跑 strategies/*.toml")
    parser.add_argument("--strategy", "-s", default=None, help="策略名（不含 .toml），缺省跑全部")
    parser.add_argument("--start", default=None, help="起始日期 YYYYMMDD（覆盖 TOML）")
    parser.add_argument("--end", default=None, help="结束日期 YYYYMMDD（覆盖 TOML）")
    parser.add_argument("--freq", default=None, choices=["monthly", "quarterly"], help="静态策略再平衡频率")
    parser.add_argument("--cost", type=float, default=None, help="静态策略单边成本")
    # 与 daily_update.py 的 --strategies-dir 对齐：用于跑 strategies/lab/ 这类
    # 对照实验目录，避免实验文件混进每日报告（daily_update 只扫 strategies/*.toml）。
    parser.add_argument("--strategies-dir", type=Path, default=STRATEGIES_DIR,
                        help="策略目录（默认 strategies/，实验可用 strategies/lab）")
    args = parser.parse_args()

    strat_dir: Path = args.strategies_dir
    if args.strategy:
        stems = [args.strategy]
    else:
        stems = sorted(p.stem for p in strat_dir.glob("*.toml"))
    skipped: List[str] = []
    failed: List[str] = []
    for stem in stems:
        path = strat_dir / f"{stem}.toml"
        cfg = load_strategy_config(path)
        # 期货策略（[[leg]] 结构）走 futures_engine.py：本引擎的
        # weight ∈ [0, max_weight] 语义表达不了空头。全量运行时跳过，
        # 避免一天刷一条误导性的 traceback（daily_update 已有同款判断）。
        if "leg" in cfg and "signal" not in cfg and "weights" not in cfg:
            skipped.append(f"{stem}（期货策略，走 futures_engine.py）")
            continue
        try:
            res = run_toml(path, args.start, args.end, args.freq, args.cost)
            print_result(res, is_signal=strategy_type(cfg) == "signal",
                         weights_cfg=cfg.get("weights"))
        except Exception as exc:  # 单个策略失败不拖垮其余策略
            failed.append(f"{stem}: {exc}")
            print(f"[error] {stem} 运行失败: {exc}", file=sys.stderr)

    if skipped:
        print(f"\n[跳过] {len(skipped)} 个策略: " + "; ".join(skipped))
    if failed:
        print(f"[失败] {len(failed)} 个策略:", file=sys.stderr)
        for f in failed:
            print(f"  - {f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
32_core_satellite_gate.py — 三层架构：跨资产核心 + 行业卫星 + 全局 gate

31 课的教训：行业池单独跑 (-4.8%) 输在 2022 熊市满仓挨打——
纯行业池没有避险资产，trend_score 的截面排序在系统性下跌里选不出正收益标的。

本课的三层架构：
  ┌─ 核心层（60% 资金）：旧池 15 只跨资产（股票宽基+海外+商品+红利）
  │    → 2022 年有豆粕+64%/原油+36%/红利+7% 对冲，任何年份都有正趋势资产
  ├─ 卫星层（40% 资金）：280 只行业池按 trend_score 精选 top2
  │    → 吃行业轮动宽度（行业景气弹性）
  └─ gate 层（全局）：核心池 20 日动量中位数 ≤0 → 总仓位减半
       → 2022 型系统性熊市的第二道防线（仅核心层生效，保留对冲资产仓位）

执行模型（诚实口径）：
  - T 日信号 → T+1 收盘成交
  - 单边费率 fee（默认万 5）
  - 卫星层动态入池（上市满 60 日）
  - 尾部数据对齐截断

用法:
    python 32_core_satellite_gate.py
    python 32_core_satellite_gate.py --fee 0.0005 --core-w 0.6 --sat-k 2
"""

import argparse
import os

import numpy as np
import pandas as pd

from utils import calc_metrics

OLD_DIR = os.path.join(os.path.dirname(__file__), "data_from_alphalab")
POOL_PATH = os.path.join(os.path.dirname(__file__), "data_industry_etf", "etf_pool.csv")

OLD_SYMBOLS = [
    "510300.SH", "588000.SH", "510880.SH", "159980.SZ", "159985.SZ",
    "513100.SH", "513520.SH", "513500.SH", "513030.SH", "501018.SH",
    "513180.SH", "159915.SZ", "512890.SH", "511090.SH", "510180.SH",
]


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------

def load_old_pool_close():
    frames = []
    for s in OLD_SYMBOLS:
        path = os.path.join(OLD_DIR, f"{s}.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, parse_dates=["date"])
        df = df.sort_values("date").drop_duplicates("date").set_index("date")
        frames.append(df["close"].rename(s))
    close = pd.concat(frames, axis=1, sort=True).ffill()
    return close


def load_industry_close(symbols, start="20200101", end="20261116"):
    from alphalab.data.storage import Storage

    storage = Storage()
    parts = []
    for year in range(int(start[:4]), int(end[:4]) + 1):
        df = storage.load_daily(year, "etf_bars")
        if not df.empty:
            parts.append(df)
    bars = pd.concat(parts, ignore_index=True)
    bars = bars[bars["symbol"].isin(symbols)].copy()
    bars["trade_date"] = pd.to_datetime(bars["trade_date"], format="%Y%m%d")
    bars["adj_close"] = bars["close"] * bars["factor"]
    mat = bars.pivot_table(index="trade_date", columns="symbol", values="adj_close")
    return mat.sort_index().ffill()


def trim_frozen_tail(close):
    """截断到尾部价格冻结前（数据源截止日不一致的保护）"""
    last_real = close.index[-1]
    for c in close.columns:
        tail = close[c].dropna().tail(5)
        if len(tail) == 5 and tail.nunique() == 1 and tail.index[-1] < last_real:
            last_real = min(last_real, tail.index[-1])
    return close.loc[:last_real]


# ---------------------------------------------------------------------------
# trend_score2（与 30/31 课一致）
# ---------------------------------------------------------------------------

def calc_trend_score2(prices, period):
    x = np.arange(period, dtype=float)
    w = np.linspace(1.0, 2.0, period) ** 2
    w_sum = w.sum()
    x_bar = (w * x).sum() / w_sum
    dx = x - x_bar
    variance_x = (w * dx ** 2).sum()

    def _score(window):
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

    return pd.DataFrame(
        {col: prices[col].rolling(window=period).apply(_score, raw=True) for col in prices.columns},
        index=prices.index,
    )


def cs_zscore(df):
    return (df - df.mean(axis=1).values[:, None]) / df.std(axis=1).values[:, None]


# ---------------------------------------------------------------------------
# 三层架构回测
# ---------------------------------------------------------------------------

def backtest_three_layer(
    core_close, sat_close,
    core_w=0.6, core_top_k=4, core_max_weight=0.25,
    sat_top_k=2,
    fee=0.0005, exec_lag=1, capital=1_000_000.0,
    gate=True, gate_mom_days=20, sat_warmup=60,
):
    """
    核心层：core_w 比例资金，旧池 trend_score top core_top_k（原 30 课逻辑）
    卫星层：1-core_w 比例资金，行业池 trend_score top sat_top_k
    gate：核心池 20 日动量中位数 ≤0 → 核心层仓位减半（对冲资产保留）

    两层独立记账，共享一个 cash 池（按 equity 比例分配）。
    """
    # 统一时间轴（外层取并集，各自列 NaN 不参与）
    all_dates = core_close.index.union(sat_close.index).sort_values()
    core_close = core_close.reindex(all_dates).ffill()
    sat_close = sat_close.reindex(all_dates).ffill()

    # 尾部对齐
    end_common = min(core_close.dropna(how="all").index[-1],
                     sat_close.dropna(how="all").index[-1])
    core_close = trim_frozen_tail(core_close)
    sat_close = trim_frozen_tail(sat_close)
    all_dates = all_dates[all_dates <= end_common]
    core_close = core_close.loc[:end_common]
    sat_close = sat_close.loc[:end_common]

    # 信号
    core_score = cs_zscore(calc_trend_score2(core_close, 20))
    core_roc1 = core_close.pct_change(1)
    sat_score = cs_zscore(calc_trend_score2(sat_close, 20))
    sat_roc1 = sat_close.pct_change(1)

    # 卫星层动态入池日期
    sat_entry = {}
    for c in sat_close.columns:
        fv = sat_close[c].first_valid_index()
        if fv is None:
            continue
        idx = sat_close.index.get_indexer([fv])[0]
        ready = min(idx + sat_warmup, len(sat_close.index) - 1)
        sat_entry[c] = sat_close.index[ready]

    # gate 信号：核心池 20 日收益中位数（T 日可见）
    core_mom = core_close.pct_change(gate_mom_days).median(axis=1)

    dates = all_dates
    n = len(dates)
    cash = capital
    core_positions = {}   # 核心层持仓（份数）
    sat_positions = {}    # 卫星层持仓（份数）
    nav = pd.Series(index=dates, dtype=float)
    trade_count = 0

    for i in range(n):
        date = dates[i]
        exec_i = min(i + exec_lag, n - 1)
        exec_date = dates[exec_i]
        px = {"core": core_close.loc[exec_date], "sat": sat_close.loc[exec_date]}
        today = {"core": core_close.loc[date], "sat": sat_close.loc[date]}

        # 总净值（估值用今日价）
        core_equity = sum(
            core_positions[s] * today["core"].get(s, np.nan)
            for s in core_positions if pd.notna(today["core"].get(s, np.nan))
        )
        sat_equity = sum(
            sat_positions[s] * today["sat"].get(s, np.nan)
            for s in sat_positions if pd.notna(today["sat"].get(s, np.nan))
        )
        total_equity = cash + core_equity + sat_equity

        # ===== gate（全局风控，T 日信号）=====
        gate_active = False
        if gate and date in core_mom.index:
            gate_active = core_mom.loc[date] <= 0

        # ===== 核心层 =====
        s_row = core_score.loc[date] if date in core_score.index else pd.Series(dtype=float)
        r_row = core_roc1.loc[date] if date in core_roc1.index else pd.Series(dtype=float)
        row = s_row.dropna()
        if not r_row.empty:
            row = row[r_row.reindex(row.index) >= -0.05].dropna()
        core_targets = row.sort_values(ascending=False).head(core_top_k).index.tolist() if len(row) > 0 else []

        # 卖出
        for sym in list(core_positions.keys()):
            s = s_row.get(sym)
            if pd.notna(s) and (s >= 5 or s <= 0):
                p = px["core"].get(sym, np.nan)
                if pd.notna(p):
                    cash += core_positions[sym] * p * (1 - fee)
                    del core_positions[sym]
                    trade_count += 1
        for sym in list(core_positions.keys()):
            if sym not in core_targets:
                p = px["core"].get(sym, np.nan)
                if pd.notna(p):
                    cash += core_positions[sym] * p * (1 - fee)
                    del core_positions[sym]
                    trade_count += 1

        # 买入/再平衡（gate 时核心目标仓位减半）
        if core_targets:
            layer_w = core_w * (0.5 if gate_active else 1.0)
            w = min(1.0 / len(core_targets), core_max_weight) * layer_w
            for sym in core_targets:
                p = px["core"].get(sym, np.nan)
                if pd.isna(p) or p <= 0:
                    continue
                target_amount = total_equity * w
                if sym in core_positions:
                    current_amount = core_positions[sym] * p
                    delta = target_amount - current_amount
                    if delta > 0:
                        cash -= delta * (1 + fee)
                        core_positions[sym] += delta / p
                    elif delta < 0:
                        cash += -delta * (1 - fee)
                        core_positions[sym] -= -delta / p
                else:
                    core_positions[sym] = target_amount / (1 + fee) / p
                    cash -= target_amount
                    trade_count += 1

        # ===== 卫星层 =====
        ss_row = sat_score.loc[date].copy() if date in sat_score.index else pd.Series(dtype=float)
        # 屏蔽未入池的列
        for c in ss_row.index:
            if c in sat_entry and date < sat_entry[c]:
                ss_row[c] = np.nan
        rr_row = sat_roc1.loc[date] if date in sat_roc1.index else pd.Series(dtype=float)
        srow = ss_row.dropna()
        if not rr_row.empty:
            srow = srow[rr_row.reindex(srow.index) >= -0.05].dropna()
        sat_targets = srow.sort_values(ascending=False).head(sat_top_k).index.tolist() if len(srow) > 0 else []

        # 卖出
        for sym in list(sat_positions.keys()):
            s = ss_row.get(sym)
            if pd.notna(s) and (s >= 5 or s <= 0):
                p = px["sat"].get(sym, np.nan)
                if pd.notna(p):
                    cash += sat_positions[sym] * p * (1 - fee)
                    del sat_positions[sym]
                    trade_count += 1
        for sym in list(sat_positions.keys()):
            if sym not in sat_targets:
                p = px["sat"].get(sym, np.nan)
                if pd.notna(p):
                    cash += sat_positions[sym] * p * (1 - fee)
                    del sat_positions[sym]
                    trade_count += 1

        # 买入/再平衡（gate 时卫星清仓防守——卫星全是行业，熊市无对冲价值）
        if sat_targets and not gate_active:
            layer_w = 1.0 - core_w
            w = (1.0 / len(sat_targets)) * layer_w
            for sym in sat_targets:
                p = px["sat"].get(sym, np.nan)
                if pd.isna(p) or p <= 0:
                    continue
                target_amount = total_equity * w
                if sym in sat_positions:
                    current_amount = sat_positions[sym] * p
                    delta = target_amount - current_amount
                    if delta > 0:
                        cash -= delta * (1 + fee)
                        sat_positions[sym] += delta / p
                    elif delta < 0:
                        cash += -delta * (1 - fee)
                        sat_positions[sym] -= -delta / p
                else:
                    sat_positions[sym] = target_amount / (1 + fee) / p
                    cash -= target_amount
                    trade_count += 1

        # 记净值
        core_equity = sum(
            core_positions[s] * today["core"].get(s, np.nan)
            for s in core_positions if pd.notna(today["core"].get(s, np.nan))
        )
        sat_equity = sum(
            sat_positions[s] * today["sat"].get(s, np.nan)
            for s in sat_positions if pd.notna(today["sat"].get(s, np.nan))
        )
        nav.loc[date] = cash + core_equity + sat_equity

    return nav.dropna(), trade_count


def report(nav, trades, label):
    m = calc_metrics(nav)
    yearly = {}
    ret = nav.pct_change().dropna()
    for y, g in ret.groupby(ret.index.year):
        yearly[y] = (1 + g).prod() - 1
    yr = " ".join(f"{v:+6.1%}" for v in yearly.values())
    allpos = all(v > 0 for v in yearly.values())
    print(f"\n[{label}] {m['start_date']} ~ {m['end_date']}")
    print(f"  年化={m['annualized_return']:.2%}, 夏普={m['sharpe']:.2f}, "
          f"回撤={m['max_drawdown']:.2%}, 总收益={m['total_return']:.2%}, 交易{trades}次")
    print(f"  年度: {yr} | 全正: {'✓' if allpos else '✗'}")
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fee", type=float, default=0.0005)
    parser.add_argument("--core-w", type=float, default=0.6, help="核心层资金比例")
    parser.add_argument("--core-top-k", type=int, default=4)
    parser.add_argument("--sat-top-k", type=int, default=2)
    parser.add_argument("--start", type=str, default="2021-01-01")
    parser.add_argument("--no-gate", action="store_true")
    args = parser.parse_args()

    print("加载数据...")
    core_close = load_old_pool_close()
    pool = pd.read_csv(POOL_PATH)
    sat_close = load_industry_close(pool["symbol"].tolist())
    print(f"核心池 {core_close.shape[1]} 只, 卫星池 {sat_close.shape[1]} 只")

    # A) 基准：旧池单层（同费率，31 课 A 结果复核）
    from importlib import import_module
    m31 = import_module("31_industry_etf_pool")
    old = trim_frozen_tail(core_close)
    old = old[old.index >= args.start]
    # 单层逻辑直接复用 31 课的 run_pool
    m31.run_pool(core_close, f"A 基准:旧池单层 (费率{args.fee*10000:.0f}bp)",
                 4, 0.25, args.fee, args.start)

    # B) 三层：核心+卫星+gate
    nav, trades = backtest_three_layer(
        core_close, sat_close,
        core_w=args.core_w, core_top_k=args.core_top_k, sat_top_k=args.sat_top_k,
        fee=args.fee, gate=not args.no_gate,
    )
    nav = nav[nav.index >= args.start]
    report(nav, trades, f"B 三层架构(核心{args.core_w:.0%}+卫星+gate) (费率{args.fee*10000:.0f}bp)")

    # C) 三层无 gate（对照 gate 的贡献）
    nav_ng, trades_ng = backtest_three_layer(
        core_close, sat_close,
        core_w=args.core_w, core_top_k=args.core_top_k, sat_top_k=args.sat_top_k,
        fee=args.fee, gate=False,
    )
    nav_ng = nav_ng[nav_ng.index >= args.start]
    report(nav_ng, trades_ng, f"C 三层无gate (费率{args.fee*10000:.0f}bp)")


if __name__ == "__main__":
    main()

"""
33_short_momentum_overlay.py — 短动量轮动 + 波动率仓位：行业 ETF 增强

32 课证明：20 日 trend_score 在行业池上太慢（A 股行业是 2-4 周脉冲）。
本课验证互补频段：

  信号：10 日动量截面排序（已验证多空 +0.15%/5日，折年化 ~7.5%）
  仓位：波动率倒数加权（高波动行业少配——用户"行业波动像个股"直觉的落地）
  换仓：5 日（对齐信号半衰期）
  风控：池 20 日动量中位数 ≤0 空仓（gate，同 32 课）

三组对照：
  A 旧池 15 只 trend_score 主干（费率万5，对照）
  B 短动量行业轮动 单独跑（增强本体验证）
  C 主干 + 短动量叠层（各 50% 资金，最终架构）

诚实口径：T 日信号 → T+1 收盘成交，单边费率。

用法:
    python 33_short_momentum_overlay.py
    python 33_short_momentum_overlay.py --fee 0.0005 --mom-days 10 --top-k 3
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
# 数据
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
    return pd.concat(frames, axis=1, sort=True).ffill()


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
    last_real = close.index[-1]
    for c in close.columns:
        tail = close[c].dropna().tail(5)
        if len(tail) == 5 and tail.nunique() == 1 and tail.index[-1] < last_real:
            last_real = min(last_real, tail.index[-1])
    return close.loc[:last_real]


# ---------------------------------------------------------------------------
# A 主干：trend_score2（复用 31 课）
# ---------------------------------------------------------------------------

def calc_trend_score2(prices, period=20):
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
        return (np.exp(slope * 250) - 1.0) * r_squared

    return pd.DataFrame(
        {col: prices[col].rolling(window=period).apply(_score, raw=True) for col in prices.columns},
        index=prices.index,
    )


def cs_zscore(df):
    return (df - df.mean(axis=1).values[:, None]) / df.std(axis=1).values[:, None]


def backtest_core(close, top_k=4, max_weight=0.25, fee=0.0005, capital=1_000_000.0):
    """旧池 trend_score 主干（30 课逻辑，T+1 成交）"""
    score = cs_zscore(calc_trend_score2(close, 20))
    roc1 = close.pct_change(1)
    dates = close.index
    n = len(dates)
    cash = capital
    positions = {}
    nav = pd.Series(index=dates, dtype=float)
    trades = 0

    for i in range(n):
        date = dates[i]
        exec_date = dates[min(i + 1, n - 1)]
        px = close.loc[exec_date]
        today = close.loc[date]

        s_row = score.loc[date]
        r_row = roc1.loc[date]
        row = s_row.dropna()
        if not r_row.empty:
            row = row[r_row.reindex(row.index) >= -0.05].dropna()
        targets = row.sort_values(ascending=False).head(top_k).index.tolist() if len(row) > 0 else []

        for sym in list(positions.keys()):
            s = s_row.get(sym)
            if pd.notna(s) and (s >= 5 or s <= 0):
                p = px.get(sym, np.nan)
                if pd.notna(p):
                    cash += positions[sym] * p * (1 - fee)
                    del positions[sym]
                    trades += 1
        for sym in list(positions.keys()):
            if sym not in targets:
                p = px.get(sym, np.nan)
                if pd.notna(p):
                    cash += positions[sym] * p * (1 - fee)
                    del positions[sym]
                    trades += 1

        equity = cash + sum(
            positions[sym] * today.get(sym, np.nan) for sym in positions
            if pd.notna(today.get(sym, np.nan))
        )
        if targets:
            w = min(1.0 / len(targets), max_weight)
            for sym in targets:
                p = px.get(sym, np.nan)
                if pd.isna(p) or p <= 0:
                    continue
                target_amount = equity * w
                if sym in positions:
                    current = positions[sym] * p
                    delta = target_amount - current
                    if delta > 0:
                        cash -= delta * (1 + fee)
                        positions[sym] += delta / p
                    elif delta < 0:
                        cash += -delta * (1 - fee)
                        positions[sym] -= -delta / p
                else:
                    positions[sym] = target_amount / (1 + fee) / p
                    cash -= target_amount
                    trades += 1

        nav.loc[date] = cash + sum(
            positions[sym] * today.get(sym, np.nan) for sym in positions
            if pd.notna(today.get(sym, np.nan))
        )
    return nav.dropna(), trades


# ---------------------------------------------------------------------------
# B 短动量轮动（增强本体）
# ---------------------------------------------------------------------------

def backtest_short_momentum(close, mom_days=10, top_k=3, hold_days=5,
                            fee=0.0005, capital=1_000_000.0, gate=True,
                            vol_weight=True, vol_days=20, warmup=60):
    """
    短动量截面轮动：
    - 信号：mom_days 日收益截面排序 top_k（T 日收盘计算）
    - 仓位：等权 或 波动率倒数（近 vol_days 日年化波动率，高波少配）
    - 换仓：每 hold_days 日
    - gate：行业池 20 日收益中位数 <=0 → 空仓
    - warmup：上市不足 warmup 日的新 ETF 不参与
    """
    close = trim_frozen_tail(close)
    mom = close.pct_change(mom_days)
    ret = close.pct_change()
    vol = ret.rolling(vol_days).std() * np.sqrt(252)
    pool_mom20 = close.pct_change(20).median(axis=1)

    dates = close.index
    n = len(dates)
    cash = capital
    positions = {}
    nav = pd.Series(index=dates, dtype=float)
    trades = 0

    # 上市满 warmup 的动态入池
    def ready(c, date):
        fv = close[c].first_valid_index()
        if fv is None:
            return False
        idx = close.index.get_indexer([fv])[0]
        d_idx = close.index.get_indexer([date])[0]
        return d_idx - idx >= warmup

    i = 0
    while i < n:
        date = dates[i]
        # 信号（T 日）
        m = mom.loc[date].dropna()
        m = m[[c for c in m.index if ready(c, date)]]
        if len(m) < top_k:
            i += 1
            continue

        gate_on = gate and (date in pool_mom20.index and pool_mom20.loc[date] <= 0)
        if gate_on:
            targets = {}
        else:
            ranked = m.sort_values(ascending=False).head(top_k)
            # 仓位：波动率倒数 or 等权
            if vol_weight:
                vols = vol.loc[date, ranked.index]
                inv = 1.0 / vols.replace(0, np.nan).fillna(0.30)  # 缺失波动率给保守值
                weights = inv / inv.sum()
                targets = {sym: float(weights[sym]) for sym in ranked.index}
            else:
                targets = {sym: 1.0 / top_k for sym in ranked.index}

        # 执行（T+1 收盘调仓），持有 hold_days
        exec_i = min(i + 1, n - 1)
        exec_date = dates[exec_i]
        px = close.loc[exec_date]

        # 卖出不在目标的
        for sym in list(positions.keys()):
            if sym not in targets or targets.get(sym, 0) == 0:
                p = px.get(sym, np.nan)
                if pd.notna(p):
                    cash += positions[sym] * p * (1 - fee)
                    del positions[sym]
                    trades += 1

        # 买入/调仓到目标权重
        equity = cash + sum(
            positions[sym] * close.loc[date].get(sym, np.nan) for sym in positions
            if pd.notna(close.loc[date].get(sym, np.nan))
        )
        for sym, w in targets.items():
            p = px.get(sym, np.nan)
            if pd.isna(p) or p <= 0:
                continue
            target_amount = equity * w
            if sym in positions:
                current = positions[sym] * p
                delta = target_amount - current
                if delta > 0:
                    cash -= delta * (1 + fee)
                    positions[sym] += delta / p
                elif delta < 0:
                    cash += -delta * (1 - fee)
                    positions[sym] -= -delta / p
            else:
                positions[sym] = target_amount / (1 + fee) / p
                cash -= target_amount
                trades += 1

        # 持有期逐日估值
        d_end = min(i + hold_days, n)
        for dp in range(i, d_end):
            d = dates[dp]
            today = close.loc[d]
            nav.loc[d] = cash + sum(
                positions[sym] * today.get(sym, np.nan) for sym in positions
                if pd.notna(today.get(sym, np.nan))
            )
        i += hold_days

    return nav.dropna(), trades


# ---------------------------------------------------------------------------
# C 叠层：主干 + 短动量（各半资金）
# ---------------------------------------------------------------------------

def backtest_overlay(core_close, sat_close, mom_days=10, top_k=3, hold_days=5,
                     fee=0.0005, capital=1_000_000.0, core_split=0.5):
    """两层各持一半资金独立记账，合并净值"""
    core_nav, core_tr = backtest_core(core_close, fee=fee, capital=capital * core_split)
    sat_nav, sat_tr = backtest_short_momentum(
        sat_close, mom_days=mom_days, top_k=top_k, hold_days=hold_days,
        fee=fee, capital=capital * (1 - core_split))

    # 合并（日期对齐，各自现金部分按 0 收益）
    all_dates = core_nav.index.union(sat_nav.index).sort_values()
    core_r = core_nav.pct_change().reindex(all_dates).fillna(0)
    sat_r = sat_nav.pct_change().reindex(all_dates).fillna(0)
    # 各层资金占比固定 → 合并收益 = split 加权
    merged_r = core_split * core_r + (1 - core_split) * sat_r
    merged_nav = (1 + merged_r).cumprod() * capital
    return merged_nav, core_tr + sat_tr


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------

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
    parser.add_argument("--mom-days", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--hold-days", type=int, default=5)
    parser.add_argument("--core-split", type=float, default=0.5, help="主干资金占比")
    parser.add_argument("--start", type=str, default="2021-01-01")
    parser.add_argument("--no-vol-weight", action="store_true", help="关掉波动率倒数仓位（对照）")
    parser.add_argument("--no-gate", action="store_true", help="关掉短动量层 gate（对照）")
    args = parser.parse_args()

    print("加载数据...")
    core_close = load_old_pool_close()
    core_close = core_close[core_close.index >= args.start]
    core_close = trim_frozen_tail(core_close)

    pool = pd.read_csv(POOL_PATH)
    sat_close = load_industry_close(pool["symbol"].tolist())
    sat_close = sat_close[sat_close.index >= args.start]
    print(f"核心池 {core_close.shape[1]} 只, 行业池 {sat_close.shape[1]} 只")

    # A 主干（对照）
    core_nav, core_tr = backtest_core(core_close, fee=args.fee)
    report(core_nav, core_tr, f"A 主干:旧池trend_score (费率{args.fee*10000:.0f}bp)")

    # B 短动量单独（增强本体）
    sat_nav, sat_tr = backtest_short_momentum(
        sat_close, mom_days=args.mom_days, top_k=args.top_k,
        hold_days=args.hold_days, fee=args.fee,
        gate=not args.no_gate, vol_weight=not args.no_vol_weight)
    vw = "波动率仓位" if not args.no_vol_weight else "等权"
    g = "gate" if not args.no_gate else "无gate"
    report(sat_nav, sat_tr,
           f"B 短动量{args.mom_days}日top{args.top_k}/{vw}/{g} (费率{args.fee*10000:.0f}bp)")

    # B' 对照：等权仓位（波动率仓位的贡献）
    sat_nav_eq, sat_tr_eq = backtest_short_momentum(
        sat_close, mom_days=args.mom_days, top_k=args.top_k,
        hold_days=args.hold_days, fee=args.fee,
        gate=not args.no_gate, vol_weight=False)
    report(sat_nav_eq, sat_tr_eq,
           f"B' 短动量等权仓位 (费率{args.fee*10000:.0f}bp)")

    # C 叠层：主干 + 短动量
    ov_nav, ov_tr = backtest_overlay(
        core_close, sat_close, mom_days=args.mom_days, top_k=args.top_k,
        hold_days=args.hold_days, fee=args.fee, core_split=args.core_split)
    report(ov_nav, ov_tr,
           f"C 叠层:主干{args.core_split:.0%}+短动量{1-args.core_split:.0%} (费率{args.fee*10000:.0f}bp)")


if __name__ == "__main__":
    main()

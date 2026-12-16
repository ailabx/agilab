"""
ETF 轮动策略诚实裁决：180% vs 65% vs 33% 口径差异根因

原版（30_self_engine_same_data.py）问题：
  1. 信号与成交同日：trend_score 用 T 日收盘价算，又用 T 日收盘价成交
     —— 收盘后才知道的信号不可能用当天的收盘价执行（前视）
  2. roc1 过滤同样是 T 日信息 T 日执行

本脚本三个版本对照：
  A 原版复现（T 日信号 → T 日收盘成交）
  B 诚实版（T 日信号 → T+1 日收盘成交，T 日收盘后决策）
  C 诚实版 + 真实成本（fee 0.0005 单边 + 滑点近似）

策略逻辑与原版完全一致（trend_score2 周期20 + roc1>-5% 过滤 + top4 + max_weight 0.25）。
"""

import os
import sys

import numpy as np
import pandas as pd

DEFAULT_DIR = "e:/agilab/程序员的量化实战课-专栏配套代码/data_from_alphalab"

DEFAULT_SYMBOLS = [
    "510300.SH.csv", "588000.SH.csv", "510880.SH.csv", "159980.SZ.csv", "159985.SZ.csv",
    "513100.SH.csv", "513520.SH.csv", "513500.SH.csv", "513030.SH.csv", "501018.SH.csv",
    "513180.SH.csv", "159915.SZ.csv", "512890.SH.csv", "511090.SH.csv", "510180.SH.csv",
]


def load_ohlc(path):
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values("date").drop_duplicates("date").set_index("date")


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


def backtest_honest(close, score, roc1, top_k=4, max_weight=0.25, fee=0.0001,
                    exec_lag=1, capital=1_000_000.0):
    """
    exec_lag=0: 原版（T 信号 → T 收盘成交，前视）
    exec_lag=1: 诚实版（T 信号 → T+1 收盘成交）
    """
    dates = close.index
    n = len(dates)
    cash = capital
    positions = {}
    nav = pd.Series(index=dates, dtype=float)
    trade_count = 0

    for i in range(n):
        date = dates[i]

        # --- 信号日：T（用 T 及以前收盘价，无未来函数）---
        sig_date = date
        # --- 执行日：T+exec_lag（诚实版用次日的收盘价成交）---
        exec_i = i + exec_lag
        if exec_i >= n:
            # 尾日无法成交，用当日价估值
            exec_date = date
            px_close = close.loc[date]
        else:
            exec_date = dates[exec_i]
            px_close = close.loc[exec_date]

        today_close = close.loc[date]

        # --- 卖出：trend_score2 >= 5 or <= 0（信号日数据）---
        s_row = score.loc[sig_date] if sig_date in score.index else pd.Series(dtype=float)
        r_row = roc1.loc[sig_date] if sig_date in roc1.index else pd.Series(dtype=float)

        # 买入候选（信号日）
        row = s_row.dropna()
        if not r_row.empty:
            row = row[r_row.reindex(row.index) >= -0.05].dropna()
        targets = row.sort_values(ascending=False).head(top_k).index.tolist() if len(row) > 0 else []

        # 卖出规则：分数出界
        for sym in list(positions.keys()):
            s = s_row.get(sym)
            if pd.notna(s) and (s >= 5 or s <= 0):
                px = px_close[sym]
                if pd.notna(px):
                    cash += positions[sym] * px * (1 - fee)
                    del positions[sym]
                    trade_count += 1

        # 清仓不在目标中的
        for sym in list(positions.keys()):
            if sym not in targets:
                px = px_close[sym]
                if pd.notna(px):
                    cash += positions[sym] * px * (1 - fee)
                    del positions[sym]
                    trade_count += 1

        # 买入/再平衡（用执行日价格）
        equity = cash + sum(
            positions[sym] * today_close.get(sym, np.nan) for sym in positions
            if pd.notna(today_close.get(sym, np.nan))
        )

        if targets:
            w = min(1.0 / len(targets), max_weight)
            for sym in targets:
                px = px_close.get(sym, np.nan)
                if pd.isna(px) or px <= 0:
                    continue
                target_amount = equity * w
                if sym in positions:
                    current_amount = positions[sym] * px
                    delta = target_amount - current_amount
                    if delta > 0:
                        cash -= delta * (1 + fee)
                        positions[sym] += delta / px
                    elif delta < 0:
                        cash += -delta * (1 - fee)
                        positions[sym] -= -delta / px
                else:
                    positions[sym] = target_amount / (1 + fee) / px
                    cash -= target_amount
                    trade_count += 1

        # 当日估值（用 T 日收盘价，非执行日）
        nav.loc[date] = cash + sum(
            positions[sym] * today_close.get(sym, np.nan) for sym in positions
            if pd.notna(today_close.get(sym, np.nan))
        )

    return nav.dropna(), trade_count


def calc_metrics(nav, ann_factor=252, risk_free=0.02):
    ret = nav.pct_change().dropna()
    years = len(ret) / ann_factor
    total = nav.iloc[-1] / nav.iloc[0] - 1
    annual = (1 + total) ** (1 / years) - 1
    vol = ret.std() * np.sqrt(ann_factor)
    sharpe = (ret.mean() * ann_factor - risk_free) / vol if vol > 0 else 0
    cummax = nav.cummax()
    mdd = (nav / cummax - 1).min()
    yearly = {}
    for y, g in ret.groupby(ret.index.year):
        yearly[y] = (1 + g).prod() - 1
    return {
        "start": str(nav.index[0].date()), "end": str(nav.index[-1].date()),
        "total": total, "annual": annual, "vol": vol, "sharpe": sharpe, "mdd": mdd,
        "yearly": yearly,
    }


def main():
    close_frames = []
    for s in DEFAULT_SYMBOLS:
        path = os.path.join(DEFAULT_DIR, s)
        if not os.path.exists(path):
            continue
        df = load_ohlc(path)
        close_frames.append(df["close"].rename(s.replace(".csv", "")))

    close = pd.concat(close_frames, axis=1, sort=True).ffill()
    close = close[close.index >= "2020-01-01"]
    print(f"数据区间: {close.index[0].date()} ~ {close.index[-1].date()}, {len(close.columns)} 只 ETF")

    score = cs_zscore(calc_trend_score2(close, 20))
    roc1 = close.pct_change(1)

    # 基准：510300 池等权
    bench = close.pct_change().mean(axis=1)
    bench_nav = (1 + bench.fillna(0)).cumprod()
    b = calc_metrics(bench_nav)
    print(f"\n基准(15 ETF 等权): 年化={b['annual']:+.1%}, 回撤={b['mdd']:.1%}")

    configs = [
        ("A 原版(T成交,前视)", dict(exec_lag=0, fee=0.0001)),
        ("B 诚实(T+1成交)", dict(exec_lag=1, fee=0.0001)),
        ("C 诚实+真实成本", dict(exec_lag=1, fee=0.0005)),
        ("D 诚实+悲观成本", dict(exec_lag=1, fee=0.0015)),
    ]

    print(f"\n{'版本':>22s} | {'年化':>7s} | {'夏普':>5s} | {'回撤':>7s} | {'总收益':>8s} | 交易数 | 年年正?")
    print("-" * 100)

    for label, kwargs in configs:
        nav, trades = backtest_honest(close, score, roc1, **kwargs)
        m = calc_metrics(nav)
        yr = " ".join(f"{m['yearly'].get(y, 0):>+6.1%}" for y in range(2020, 2027))
        allpos = all(v > 0 for v in m["yearly"].values())
        print(f"{label:>22s} | {m['annual']:>+7.1%} | {m['sharpe']:>5.2f} | {m['mdd']:>+7.1%} | {m['total']:>+8.1%} | {trades:>5d} | {'✓' if allpos else '✗'}")

    # 分年度明细（诚实版）
    nav_b, _ = backtest_honest(close, score, roc1, exec_lag=1, fee=0.0001)
    m_b = calc_metrics(nav_b)
    print(f"\nB 诚实版分年度:")
    for y, v in m_b["yearly"].items():
        print(f"  {y}: {v:+.1%}")
    nav_b.to_frame("nav").to_csv(os.path.expanduser("~/.agilab/etf_honest_nav.csv"))


if __name__ == "__main__":
    main()

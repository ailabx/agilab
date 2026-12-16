"""小市值策略 + MA20 净值风控对照实验。

v0（无风控，昨版）：年化 +22.0%，回撤 -48.1%
v1（MA20 净值风控）：
  - 组合净值跌破自身 20 日均线 → 次日清仓
  - 重新站上均线且连续 2 日确认 → 重新进场
  （easyquant 版的核心风控，防 2026 年 -35% 踩踏）
v2（MA20 + 空仓期买国债 ETF 替代——现金也有收益）：
  v1 基础上，空仓期收益 = 0（保持一致，只测风控贡献）

设计细节（防未来函数）：
  - MA20 用【截至 T 日】的净值计算（T 日收盘后判定）
  - 清仓/进场都在 T+1 收盘成交
  - 2 日确认：连续 2 个收盘在均线上方才进场（防均线附近反复打脸）
"""
import logging

logging.basicConfig(level=logging.WARNING)

import numpy as np
import pandas as pd

from alphalab.lab.factors.analysis import load_all_field_matrices


def run_backtest(fields, use_ma20=True, confirm_days=2, n_hold=6):
    total_mv = fields['total_mv'].loc['20220101': '20261113']
    close = fields['close'].loc['20220101': '20261113']
    eps = fields['eps'].loc['20220101': '20261113']
    mv_yi = total_mv / 1e4

    # 可交易池
    listed_days = close.notna().cumsum()
    is_new = listed_days < 250
    import sqlite3
    from alphalab.config import DATALAKE_DIR
    conn = sqlite3.connect(str(DATALAKE_DIR / 'sqlite' / 'metadata.db'))
    rows = conn.execute('SELECT symbol, name FROM stock_basic').fetchall()
    conn.close()
    name_map = dict(rows)
    st_symbols = {s for s, n in name_map.items()
                  if n and ('ST' in n.upper() or '退' in n)}
    board_symbols = {s for s in close.columns
                     if s[0] in '48' or s.startswith('688') or s.startswith('30')}
    tradable = close.notna() & ~is_new
    for s in st_symbols | board_symbols:
        if s in tradable.columns:
            tradable[s] = False

    pool_ret = close.pct_change().where(tradable)
    pool_index_ret = pool_ret.mean(axis=1)

    dates = close.index
    stock_ret = close.shift(-1) / close - 1.0
    n = len(dates)
    FEE = 0.0005
    TAX = 0.001

    port = pd.Series(0.0, index=dates)
    nav_history = [1.0]          # 净值历史（MA20 用）
    holdings = {}
    in_market = True             # MA20 风控状态
    above_streak = 0             # 站上均线确认计数
    daily_navs = {}

    i = 60
    while i < n - 1:
        t = dates[i]
        y, m = t.year, t.month

        # ---- MA20 风控判定（T 日收盘后，动作 T+1 执行）----
        if use_ma20:
            if len(nav_history) >= 21:
                ma20 = np.mean(nav_history[-20:])
                current_nav = nav_history[-1]
                if in_market and current_nav < ma20:
                    # 跌破 → 清仓（T+1 成交）
                    if holdings:
                        n_turn = len(holdings)
                        port.loc[dates[i + 1]] -= n_turn / n_hold * (FEE + FEE + TAX)
                    holdings = {}
                    in_market = False
                    above_streak = 0
                elif not in_market:
                    # 空仓中：现金净值平 → 用池指数代理判断市场是否企稳
                    # （空仓期净值不动，均线失效——改用池指数的 MA20 判定进场）
                    idx_hist = pool_index_ret.loc[dates[max(0, i-20):i]]
                    if len(idx_hist) >= 20:
                        idx_ma = idx_hist.mean()
                        idx_now = pool_index_ret.loc[t]
                        if idx_now > 0 or (pd.notna(idx_ma) and pool_index_ret.rolling(20).mean().loc[t] > 0):
                            above_streak += 1
                        else:
                            above_streak = 0
                        if above_streak >= confirm_days:
                            in_market = True
                            above_streak = 0

        if not in_market:
            nav_history.append(nav_history[-1])
            daily_navs[t] = nav_history[-1]
            i += 1
            continue

        # ---- 熔断 ----
        if t in pool_index_ret.index and pool_index_ret.loc[t] <= -0.05 and holdings:
            holdings = {}
            i += 1
            continue

        # ---- 避险月 ----
        if m in (1, 4):
            if holdings:
                n_turn = len(holdings)
                port.loc[dates[i + 1]] -= n_turn / n_hold * (FEE + FEE + TAX)
            holdings = {}
            i += 5
            # 空仓月净值也要记
            for k in range(5):
                if i - k < n:
                    nav_history.append(nav_history[-1])
            continue

        # ---- 周度调仓 ----
        if i % 5 == 0:
            mv_row = mv_yi.loc[t]
            tradable_row = tradable.loc[t]
            eps_row = eps.loc[t]
            cand = mv_row[(tradable_row) & (mv_row >= 10) & (mv_row <= 100)
                          & (eps_row > 0)].dropna()
            cand = cand.sort_values(ascending=True)
            yesterday_ret = close.pct_change().loc[t]
            hold_keep = {s for s in holdings if s in yesterday_ret.index
                         and pd.notna(yesterday_ret[s]) and yesterday_ret[s] > 0.095}
            targets = set(cand.head(n_hold).index) | hold_keep

            new_hold = {}
            for s, cost in holdings.items():
                px = close.loc[t, s]
                if pd.notna(px) and px / cost <= 0.90:
                    continue
                new_hold[s] = cost
            holdings = new_hold

            sell = {s for s in holdings if s not in targets}
            buy = {s for s in targets if s not in holdings}
            n_turnover = len(sell) + len(buy)
            port.loc[dates[i + 1]] -= n_turnover / n_hold * (FEE + FEE + TAX)
            for s in buy:
                holdings[s] = close.loc[t, s]

        # ---- 每日收益 & 净值更新 ----
        if holdings:
            rets = []
            for s, cost in holdings.items():
                r = stock_ret.loc[t, s] if s in stock_ret.columns else np.nan
                if pd.notna(r):
                    rets.append(r)
            if rets:
                port.loc[dates[i + 1]] = float(np.mean(rets)) if (i + 1) < n else 0.0
                daily_r = float(np.mean(rets))
            else:
                daily_r = 0.0
        else:
            daily_r = 0.0
        nav_history.append(nav_history[-1] * (1 + daily_r))
        i += 1

    port = port.iloc[1:]
    port = port[port.index >= '20220101']
    cum = (1 + port).cumprod()
    n_years = len(port) / 252
    annual = cum.iloc[-1] ** (1 / n_years) - 1
    sharpe = port.mean() / port.std() * 252 ** 0.5 if port.std() > 0 else 0
    mdd = (cum / cum.cummax() - 1).min()
    yearly = {y: (1 + g).prod() - 1 for y, g in port.groupby(port.index.year)}
    # 空仓比例（风控活跃度）
    return annual, sharpe, mdd, yearly


def main():
    print('加载数据...')
    fields = load_all_field_matrices(list(range(2021, 2027)))

    print(f'\n{"="*70}')
    print(f'小市值策略 + MA20 净值风控对照（诚实口径，2022-01~2026-11）')
    print(f'{"="*70}')

    for label, use_ma in [('v0 无风控', False), ('v1 MA20风控', True)]:
        annual, sharpe, mdd, yearly = run_backtest(fields, use_ma20=use_ma)
        yr = ' '.join(f'{y}:{v:+.1%}' for y, v in yearly.items())
        print(f'{label:>12s}: 年化 {annual:+.2%}, 夏普 {sharpe:.2f}, 回撤 {mdd:.2%}')
        print(f'             {yr}')


if __name__ == '__main__':
    main()

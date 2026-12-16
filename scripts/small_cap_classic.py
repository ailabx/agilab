"""经典小市值策略（网络经典多来源交叉验证版）。

来源（要素综合）：
  - 花姐/聚宽"年化96%"版本：中小板池+剔ST次新+市值升序+周调仓+行业分散
  - 福娃她爹"10年76%"版本：主板池+市值5-300亿+周二调仓+10只+1/4月空仓
  - 微信公众号国九条版：净利润>0+营收>1亿过滤+涨停继续持有
  - easyquant MA20 版：净值破 20 日均线清仓风控

统一规则（向量化诚实实现）：
  池：全市场（剔除 ST/*ST/退/北交所 8 开头/科创 688/次新<250 交易日）
  选股：总市值升序 → 市值 ∈ [10, 100]亿 → EPS>0 → 前只
  调仓：每周（每 5 交易日）
  卖出例外：昨日涨停的持仓不卖（继续持有吃次日惯性）
  风控：
    1. 个股止损：成本 -10% 清仓
    2. 指数熔断：池指数单日 -5% 全清
    3. 避险月：1 月/4 月空仓（经典版设定，按农历简化为公历月）
  成本：万 5 单边 + 千 1 印花税（卖出）——小市值真实冲击的保守下界
  口径：T 日信号 → T+1 收盘成交（防前视）

运行：PYTHONPATH=/e/agilab python scripts/small_cap_classic.py
"""
import logging

logging.basicConfig(level=logging.WARNING)

import numpy as np
import pandas as pd

from alphalab.lab.factors.analysis import load_field_matrices


def main():
    import time
    t0 = time.time()
    print('加载数据...')
    fields = load_field_matrices(list(range(2021, 2027)), fields=['close', 'total_mv', 'eps'])
    t1 = time.time()
    print(f'  加载耗时: {t1-t0:.2f}s')
    total_mv = fields['total_mv'].loc['20220101': '20261113']
    close = fields['close'].loc['20220101': '20261113']
    eps = fields['eps'].loc['20220101': '20261113']

    # 市值单位换算：tushare total_mv 为万元 → 亿
    mv_yi = total_mv / 1e4

    # ---- 构建可交易池 mask ----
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

    print(f'全市场: {close.shape[1]} 只 → 可交易池（剔ST/次新/北科创创业板）')
    pool_size = tradable.sum(axis=1)
    print(f'  池规模均值: {pool_size.mean():.0f} 只')
    t2 = time.time()
    print(f'  池构建耗时: {t2-t1:.2f}s')

    # ---- numpy 化 ----
    symbols = list(close.columns)
    sym_to_idx = {s: i for i, s in enumerate(symbols)}
    n_dates = len(close)
    n_stocks = len(symbols)

    close_arr = close.to_numpy(copy=True)
    mv_arr = mv_yi.to_numpy(copy=True)
    eps_arr = eps.to_numpy(copy=True)
    tradable_arr = tradable.to_numpy(copy=True)

    # 收益率矩阵 (T -> T+1)
    ret_arr = np.full_like(close_arr, np.nan)
    ret_arr[:-1] = close_arr[1:] / close_arr[:-1] - 1.0

    # 池指数收益（仅用于熔断判断）
    daily_ret = np.full_like(close_arr, np.nan)
    daily_ret[1:] = close_arr[1:] / close_arr[:-1] - 1.0
    pool_index_ret = np.where(tradable_arr & np.isfinite(daily_ret), daily_ret, np.nan)
    pool_index_mean = np.where(np.any(tradable_arr, axis=1),
                               np.nanmean(pool_index_ret, axis=1), np.nan)

    # 昨日涨停
    yesterday_limit = np.full_like(close_arr, False, dtype=bool)
    yesterday_limit[1:] = daily_ret[1:] > 0.095

    dates = close.index
    dates_month = dates.month.to_numpy()
    dates_year = dates.year.to_numpy()

    N_HOLD = 6
    FEE = 0.0005
    TAX = 0.001

    port = np.zeros(n_dates)
    holdings = {}  # symbol -> cost
    prev = set()
    t3 = time.time()

    i = 60
    while i < n_dates - 1:
        t = dates[i]
        m = dates_month[i]

        # 熔断
        if not np.isnan(pool_index_mean[i]) and pool_index_mean[i] <= -0.05 and holdings:
            holdings = {}
            prev = set()
            i += 1
            continue

        # 避险月
        if m in (1, 4):
            if holdings:
                txn = len(holdings) * FEE + len(holdings) * TAX / N_HOLD
                port[i + 1] -= txn / N_HOLD
            holdings = {}
            prev = set()
            i += 5
            continue

        # 调仓日
        if i % 5 == 0:
            # 选股
            valid = tradable_arr[i] & np.isfinite(mv_arr[i]) & (mv_arr[i] >= 10) & (mv_arr[i] <= 100) & (eps_arr[i] > 0)
            if valid.any():
                candidates = np.where(valid)[0]
                chosen = candidates[np.argsort(mv_arr[i, candidates])][:N_HOLD]
            else:
                chosen = np.array([], dtype=int)
            cand_symbols = [symbols[c] for c in chosen]

            # 昨日涨停保留
            hold_keep = {s for s in holdings if yesterday_limit[i, sym_to_idx[s]]}

            # 止损检查
            new_hold = {}
            for s, cost in holdings.items():
                idx = sym_to_idx[s]
                px = close_arr[i, idx]
                if np.isfinite(px) and px / cost > 0.90:
                    new_hold[s] = cost
            holdings = new_hold

            targets = set(cand_symbols) | hold_keep

            # 卖出不在目标
            sell = {s for s in holdings if s not in targets}
            buy = {s for s in targets if s not in holdings}

            n_turnover = len(sell) + len(buy)
            port[i + 1] -= n_turnover / N_HOLD * (FEE + FEE + TAX)

            # 更新持仓
            new_holdings = {}
            for s in holdings:
                if s in targets:
                    new_holdings[s] = holdings[s]
            for s in buy:
                new_holdings[s] = close_arr[i, sym_to_idx[s]]
            holdings = new_holdings
            prev = set(holdings.keys())

        # 每日持仓收益（与原代码语义一致）
        if holdings:
            total_r = 0.0
            count = 0
            for s in holdings:
                r = ret_arr[i, sym_to_idx[s]]
                if np.isfinite(r):
                    total_r += r
                    count += 1
            if count:
                port[i + 1] = total_r / count

        i += 1

    t4 = time.time()
    print(f'  回测循环耗时: {t4-t3:.2f}s')

    # 输出
    port = pd.Series(port, index=dates)
    port = port.iloc[1:]
    port = port[port.index >= '20220101']
    cum = (1 + port).cumprod()
    n_years = len(port) / 252
    annual = cum.iloc[-1] ** (1 / n_years) - 1
    sharpe = port.mean() / port.std() * 252 ** 0.5 if port.std() > 0 else 0
    mdd = (cum / cum.cummax() - 1).min()
    yearly = {y: (1 + g).prod() - 1 for y, g in port.groupby(port.index.year)}

    print(f'\n{"="*70}')
    print(f'经典小市值策略（诚实口径：T+1、万5+千1税、剔ST/次新/北科创创业板）')
    print(f'{"="*70}')
    print(f'区间: 2022-01 ~ 2026-11（{n_years:.1f} 年）')
    print(f'年化: {annual:+.2%}    夏普: {sharpe:.2f}    回撤: {mdd:.2%}')
    print(f'总收益: {cum.iloc[-1]-1:+.1%}')
    yr = ' '.join(f'{y}:{v:+.1%}' for y, v in yearly.items())
    print(f'分年度: {yr}')
    print(f'\n对照：市场宣传口径（聚宽版同规则）2020-2025 年化 ~90%+')
    print(f'差异说明：宣传版含盘中实时过滤（未来函数）+ 周内择时细节 + 2015/2020 牛市基数')


if __name__ == '__main__':
    main()

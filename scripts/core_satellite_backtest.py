"""ETF 趋势主干 + 股票 composite 卫星叠层回测（引擎修复后）。

层 1（主干）：15 只跨资产 ETF 池 trend_score2 轮动（专栏 30 课逻辑，T+1 成交）
层 2（卫星）：CSI300 10 日调仓 composite（修复后 7 因子，滚动 IC 权重，T+1 成交）

先验证两层日收益相关性（正交性），再扫资金配比。
诚实口径：全区间滚动权重（无前视）、万 5 单边成本、T+1 收盘成交。
"""
import logging

logging.basicConfig(level=logging.WARNING)

import numpy as np
import pandas as pd

from alphalab.data.index_weight import apply_pool_mask, build_index_membership_matrix
from alphalab.lab.factors.analysis import FactorAnalyzer, load_all_field_matrices
from alphalab.lab.factors.expression import ExpressionEngine

# ---------------------------------------------------------------------------
# 层 1：ETF 主干（30 课 trend_score2，自包含实现）
# ---------------------------------------------------------------------------

OLD_SYMBOLS = [
    "510300.SH", "588000.SH", "510880.SH", "159980.SZ", "159985.SZ",
    "513100.SH", "513520.SH", "513500.SH", "513030.SH", "501018.SH",
    "513180.SH", "159915.SZ", "512890.SH", "511090.SH", "510180.SH",
]


def load_etf_close(symbols, start='20220101', end='20261116'):
    from alphalab.data.storage import Storage
    storage = Storage()
    parts = []
    for year in range(int(start[:4]), int(end[:4]) + 1):
        df = storage.load_daily(year, 'etf_bars')
        if not df.empty:
            parts.append(df)
    bars = pd.concat(parts, ignore_index=True)
    bars = bars[bars['symbol'].isin(symbols)].copy()
    bars['trade_date'] = pd.to_datetime(bars['trade_date'], format='%Y%m%d')
    bars['adj_close'] = bars['close'] * bars['factor']
    mat = bars.pivot_table(index='trade_date', columns='symbol', values='adj_close')
    return mat.sort_index().ffill()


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


def run_etf_core(close, top_k=4, max_weight=0.25, fee=0.0005, capital=1_000_000.0):
    """30 课主干：T 日信号 → T+1 收盘成交"""
    score = (calc_trend_score2(close, 20) -
             calc_trend_score2(close, 20).mean(axis=1).values[:, None]) / \
            calc_trend_score2(close, 20).std(axis=1).values[:, None]
    roc1 = close.pct_change(1)
    dates = close.index
    n = len(dates)
    cash = capital
    positions = {}
    nav = pd.Series(index=dates, dtype=float)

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
        for sym in list(positions.keys()):
            if sym not in targets:
                p = px.get(sym, np.nan)
                if pd.notna(p):
                    cash += positions[sym] * p * (1 - fee)
                    del positions[sym]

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

        nav.loc[date] = cash + sum(
            positions[sym] * today.get(sym, np.nan) for sym in positions
            if pd.notna(today.get(sym, np.nan))
        )
    nav = nav.dropna()
    # nav 是绝对净值（首日=本金），返回日收益序列
    return nav.pct_change().dropna()


# ---------------------------------------------------------------------------
# 层 2：composite 卫星（修复后 7 因子，10 日调仓）
# ---------------------------------------------------------------------------

FACTOR_SET = {
    'turnover_10': 'cs_rank(-ts_mean(turnover_rate, 10))',
    'low_vol': 'cs_rank(-ts_std(ts_return(close, 1), 20))',
    'price_pos_40': 'cs_rank(signedpower(-(close - ts_min(low, 40)) / (ts_max(high, 15) - ts_min(low, 40) + 0.001), 2.0))',
    'hi_lo_age': 'cs_rank(-ts_argmax(high, 40) / 28.0 + ts_argmin(low, 40) / 28.0)',
    'skew_ret': 'cs_scale(-ts_skew(ts_return(close, 5), 20))',
    'neg_atr': 'cs_rank(-ts_atr(high, low, close, 14) / close)',
    'turnover_3': 'cs_rank(-ts_mean(turnover_rate, 3))',
}


def run_composite_sat(fields, close_pool, topk=20, fee=0.0005, hold=10):
    engine = ExpressionEngine()
    analyzer = FactorAnalyzer(quantiles=5, min_obs=30)
    fwd5 = close_pool.shift(-5) / close_pool - 1.0

    mats = {}
    ic_panel = {}
    for name, expr in FACTOR_SET.items():
        mat = apply_pool_mask(
            engine.eval(expr, fields).loc['20220101': '20261113'], close_pool.index, close_pool.columns
        ) if False else None
        # 直接用 pool mask 重算（下面统一处理）
        break

    # 统一处理（上面的占位跳过）
    from alphalab.data.index_weight import build_index_membership_matrix as _bim
    mask = _bim('000300.SH', list(range(2021, 2027)),
                close_pool.index, sorted(fields['close'].columns))
    for name, expr in FACTOR_SET.items():
        mat = apply_pool_mask(
            engine.eval(expr, fields).loc['20220101': '20261113'], mask)
        mat = mat[close_pool.columns]
        mats[name] = mat
        ic = analyzer.compute_ic(mat, fwd5).set_index('date')['rank_ic']
        ic_panel[name] = ic
    ic_panel = pd.DataFrame(ic_panel)

    lookback = 250
    roll_mean = ic_panel.rolling(lookback, min_periods=60).mean().shift(5)
    signed_w = (np.sign(roll_mean) * roll_mean.abs()).fillna(0)

    trade_dates = close_pool.index
    stock_ret = close_pool.shift(-1) / close_pool - 1.0

    dates = trade_dates
    n = len(dates)
    port = pd.Series(0.0, index=dates)
    prev = set()
    i = 0
    while i < n - 1:
        t = dates[i]
        comp = None
        for name, mat in mats.items():
            w = signed_w.loc[t, name] if t in signed_w.index else 0.0
            if w == 0 or pd.isna(w):
                continue
            contrib = mat.loc[t].rank(pct=True).fillna(0.0) * w
            comp = contrib if comp is None else comp + contrib
        if comp is None or comp.sum() == 0:
            prev = set()
            i += hold
            continue
        ranked = comp.sort_values(ascending=False)
        longs = set(ranked.head(topk).index)
        txn = (len(longs ^ prev) / max(len(longs), len(prev), 1)) * fee * 2 if (longs or prev) else 0
        d_end = min(i + hold, n - 1)
        for dp in range(i + 1, d_end + 1):
            d = dates[dp]
            port.loc[d] = float(stock_ret.loc[d, list(longs)].mean()) if longs else 0.0
        if (longs or prev) and i + 1 < n:
            port.loc[dates[i + 1]] -= txn
        prev = longs
        i += hold
    return port.iloc[1:]


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    print('加载数据...')
    fields = load_all_field_matrices(list(range(2021, 2027)))
    close = fields['close'].loc['20220101': '20261113']
    mask = build_index_membership_matrix(
        '000300.SH', list(range(2021, 2027)), close.index, sorted(close.columns))
    pool_cols = [c for c in mask.columns if mask[c].any()]
    close_pool = apply_pool_mask(close, mask)[pool_cols]

    # 层 1：ETF 主干
    etf_close = load_etf_close(OLD_SYMBOLS)
    etf_close = etf_close[etf_close.index >= '2022-01-01']
    print(f'ETF 池: {etf_close.shape[1]} 只, {etf_close.index[0].date()} ~ {etf_close.index[-1].date()}')
    core_ret = run_etf_core(etf_close)   # 日收益序列
    print(f'主干完成: 累计 {(1+core_ret).prod()-1:+.1%}')

    # 层 2：composite 卫星（10 日调仓）
    sat_ret = run_composite_sat(fields, close_pool, hold=10)
    print(f'卫星完成: 累计 {(1+sat_ret).prod()-1:+.1%}')

    # 对齐 + 相关性
    all_dates = core_ret.index.union(sat_ret.index).sort_values()
    cd = core_ret.reindex(all_dates).fillna(0)
    sd = sat_ret.reindex(all_dates).fillna(0)

    # 统一起点
    valid_start = max(core_ret.index[1], sat_ret.index[1])
    cd = cd[cd.index >= valid_start]
    sd = sd[sd.index >= valid_start]

    corr = cd.corr(sd)
    print(f'\n两层日收益相关性: {corr:.3f}（正交性检验，<0.3 为佳）')

    # 指标
    def metrics(daily):
        cum = (1 + daily).cumprod()
        annual = cum.iloc[-1] ** (252 / len(daily)) - 1
        sharpe = daily.mean() / daily.std() * 252 ** 0.5 if daily.std() > 0 else 0
        mdd = (cum / cum.cummax() - 1).min()
        yearly = {y: (1 + g).prod() - 1 for y, g in daily.groupby(daily.index.year)}
        return annual, sharpe, mdd, yearly

    print(f'\n单层指标:')
    a, s, m, y = metrics(cd)
    print(f'  ETF 主干: 年化 {a:+.1%}, 夏普 {s:.2f}, 回撤 {m:.1%}')
    a2, s2, m2, y2 = metrics(sd)
    print(f'  composite 卫星: 年化 {a2:+.1%}, 夏普 {s2:.2f}, 回撤 {m2:.1%}')

    print(f'\n=== 叠层扫描 ===')
    print(f'{"配比":>12s} | {"年化":>7s} | {"夏普":>5s} | {"回撤":>7s} | 年度收益 | 全正')
    print('-' * 100)
    for core_w in [1.0, 0.75, 0.6, 0.5, 0.0]:
        mix = core_w * cd + (1 - core_w) * sd
        a, s, m, y = metrics(mix)
        yr = ' '.join(f'{v:+.1%}' for v in y.values())
        allpos = all(v > 0 for v in y.values())
        label = f'{core_w:.0%}/{1-core_w:.0%}'
        print(f'{label:>12s} | {a:>+7.2%} | {s:>5.2f} | {m:>+7.2%} | {yr} | {"✓" if allpos else "✗"}')


if __name__ == '__main__':
    main()

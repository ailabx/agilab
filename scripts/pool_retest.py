"""CSI500 / CSI1000 重测（修复后引擎，昨天 bug 引擎结论作废重验）。

三池同口径对照（CSI300 已跑：向量化年化 +9.9%）：
1. 7 因子基线池分年度 IC（每池）
2. 诚实回测：滚动 250 日 IC 权重 + 池动量 gate(-3%) + 10 日调仓
3. 成本敏感性：小票真实冲击高于 CSI300——万5/万10/万15 三档
"""
import logging

logging.basicConfig(level=logging.WARNING)

import numpy as np
import pandas as pd

from alphalab.data.index_weight import apply_pool_mask, build_index_membership_matrix
from alphalab.lab.factors.analysis import FactorAnalyzer, load_all_field_matrices
from alphalab.lab.factors.expression import ExpressionEngine

FACTOR_SET = {
    'turnover_10': 'cs_rank(-ts_mean(turnover_rate, 10))',
    'low_vol': 'cs_rank(-ts_std(ts_return(close, 1), 20))',
    'price_pos_40': 'cs_rank(signedpower(-(close - ts_min(low, 40)) / (ts_max(high, 15) - ts_min(low, 40) + 0.001), 2.0))',
    'hi_lo_age': 'cs_rank(-ts_argmax(high, 40) / 28.0 + ts_argmin(low, 40) / 28.0)',
    'skew_ret': 'cs_scale(-ts_skew(ts_return(close, 5), 20))',
    'neg_atr': 'cs_rank(-ts_atr(high, low, close, 14) / close)',
    'turnover_3': 'cs_rank(-ts_mean(turnover_rate, 3))',
}


def main():
    print('加载数据...')
    fields = load_all_field_matrices(list(range(2021, 2027)))
    engine = ExpressionEngine()
    analyzer = FactorAnalyzer(quantiles=5, min_obs=30)

    for pool_code, pool_name in [('000300.SH', 'CSI300'), ('000905.SH', 'CSI500'), ('000852.SH', 'CSI1000')]:
        close = fields['close'].loc['20220101': '20261113']
        mask = build_index_membership_matrix(
            pool_code, list(range(2021, 2027)), close.index, sorted(close.columns))
        pool_cols = [c for c in mask.columns if mask[c].any()]
        close_pool = apply_pool_mask(close, mask)[pool_cols]
        fwd5 = close_pool.shift(-5) / close_pool - 1.0

        mats = {}
        ic_panel = {}
        for name, expr in FACTOR_SET.items():
            mat = apply_pool_mask(
                engine.eval(expr, fields).loc['20220101': '20261113'], mask)[pool_cols]
            mats[name] = mat
            ic = analyzer.compute_ic(mat, fwd5).set_index('date')['rank_ic']
            ic_panel[name] = ic
        ic_panel = pd.DataFrame(ic_panel)

        print(f'\n{"="*80}')
        print(f'{pool_name}（{len(pool_cols)} 只成分 union）')
        print(f'{"="*80}')
        print('7 因子分年度 IC:')
        yr = ic_panel.groupby(ic_panel.index.year).mean()
        print(yr.round(4).to_string())
        # IC 中位数 + 2025 存活数
        med = ic_panel.mean().median()
        alive_2025 = (yr.loc[2025] > 0.01).sum() if 2025 in yr.index else 0
        alive_2026 = (yr.loc[2026] > 0.01).sum() if 2026 in yr.index else 0
        print(f'因子 IC 均值中位数: {med:+.4f} | 2025 存活(>0.01): {alive_2025}/7 | 2026 存活: {alive_2026}/7')

        # 诚实回测（三档成本）
        trade_dates = close_pool.index
        stock_ret = close_pool.shift(-1) / close_pool - 1.0
        pool_mom = close_pool.pct_change(20).mean(axis=1)

        lookback = 250
        roll_mean = ic_panel.rolling(lookback, min_periods=60).mean().shift(5)
        signed_w = (np.sign(roll_mean) * roll_mean.abs()).fillna(0)

        def run(topk=20, fee=0.0005, hold=10):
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
                if t in pool_mom.index and pool_mom.loc[t] <= -0.03:
                    longs = set()
                txn = (len(longs ^ prev) / max(len(longs), len(prev), 1)) * fee * 2 if (longs or prev) else 0
                d_end = min(i + hold, n - 1)
                for dp in range(i + 1, d_end + 1):
                    d = dates[dp]
                    port.loc[d] = float(stock_ret.loc[d, list(longs)].mean()) if longs else 0.0
                if (longs or prev) and i + 1 < n:
                    port.loc[dates[i + 1]] -= txn
                prev = longs
                i += hold
            port = port.iloc[1:]
            cum = (1 + port).cumprod()
            annual = cum.iloc[-1] ** (252 / len(port)) - 1
            sharpe = port.mean() / port.std() * 252 ** 0.5 if port.std() > 0 else 0
            mdd = (cum / cum.cummax() - 1).min()
            yearly = {y: (1 + g).prod() - 1 for y, g in port.groupby(port.index.year)}
            return annual, sharpe, mdd, yearly

        for fee, tag in [(0.0005, '万5'), (0.001, '万10'), (0.0015, '万15')]:
            annual, sharpe, mdd, yearly = run(fee=fee)
            yr_str = ' '.join(f'{v:+.1%}' for v in yearly.values())
            allpos = all(v > 0 for v in yearly.values())
            print(f'  {tag}: 年化 {annual:+.2%}, 夏普 {sharpe:.2f}, 回撤 {mdd:.2%} | {yr_str} | 全正 {"✓" if allpos else "✗"}')


if __name__ == '__main__':
    main()

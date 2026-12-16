"""holdout 因子并入 composite 对照实验。

与上次 13 因子实验的本质区别：这次 4 个进化因子过了 holdout 样本外验证门
（2025-2026 区间 ortho IC > 0.01，上次 6 个 in-sample 直接入池 → 组合年化
-6pt）。验证"两阶段漏斗（in-sample 挖 + holdout 收）"设计是否兑现。
"""
import logging

logging.basicConfig(level=logging.WARNING)

import numpy as np
import pandas as pd

from alphalab.data.index_weight import apply_pool_mask, build_index_membership_matrix
from alphalab.lab.factors.analysis import FactorAnalyzer, load_all_field_matrices
from alphalab.lab.factors.expression import ExpressionEngine

BASE_7 = {
    'turnover_10': 'cs_rank(-ts_mean(turnover_rate, 10))',
    'low_vol': 'cs_rank(-ts_std(ts_return(close, 1), 20))',
    'price_pos_40': 'cs_rank(signedpower(-(close - ts_min(low, 40)) / (ts_max(high, 15) - ts_min(low, 40) + 0.001), 2.0))',
    'hi_lo_age': 'cs_rank(-ts_argmax(high, 40) / 28.0 + ts_argmin(low, 40) / 28.0)',
    'skew_ret': 'cs_scale(-ts_skew(ts_return(close, 5), 20))',
    'neg_atr': 'cs_rank(-ts_atr(high, low, close, 14) / close)',
    'turnover_3': 'cs_rank(-ts_mean(turnover_rate, 3))',
}

# 4 个过 holdout 门的进化因子（holdout oIC 0.012-0.035）
HOLDOUT_4 = {
    'ho_resi_x_to': 'cs_rank(-ts_corr(ts_resi(close, 20), turnover_rate_f, 20))',
    'ho_vr_x_rev': 'cs_rank(-ts_zscore(volume_ratio, 20) * ts_return(close, 5))',
    'ho_amt_x_vol': 'cs_rank(ts_decay_linear(-ts_zscore(log(amount), 20) * ts_delta(close, 5) / ts_std(ts_return(close, 1), 20), 5))',
    'ho_amt_x_px': 'cs_rank(-ts_zscore(log(amount), 20) * ts_delta(close, 5))',
}


def main():
    print('加载数据...')
    fields = load_all_field_matrices(list(range(2021, 2027)))
    close = fields['close'].loc['20220101': '20261113']
    mask = build_index_membership_matrix(
        '000300.SH', list(range(2021, 2027)), close.index, sorted(close.columns))
    pool_cols = [c for c in mask.columns if mask[c].any()]
    close_pool = apply_pool_mask(close, mask)[pool_cols]
    fwd5 = close_pool.shift(-5) / close_pool - 1.0

    engine = ExpressionEngine()
    analyzer = FactorAnalyzer(quantiles=5, min_obs=30)

    mats_all = {}
    ic_all = {}
    for name, expr in {**BASE_7, **HOLDOUT_4}.items():
        try:
            mat = apply_pool_mask(
                engine.eval(expr, fields).loc['20220101': '20261113'], mask)[pool_cols]
            mats_all[name] = mat
            ic = analyzer.compute_ic(mat, fwd5).set_index('date')['rank_ic']
            ic_all[name] = ic
        except Exception as ex:
            print(f'[FAIL] {name}: {ex}')

    trade_dates = close_pool.index
    stock_ret = close_pool.shift(-1) / close_pool - 1.0
    pool_mom = close_pool.pct_change(20).mean(axis=1)

    def run_honest(mats_dict, ic_panel_dict, topk=20, fee=0.0005, hold=10):
        ic_panel = pd.DataFrame(ic_panel_dict)
        lookback = 250
        roll_mean = ic_panel.rolling(lookback, min_periods=60).mean().shift(5)
        signed_w = (np.sign(roll_mean) * roll_mean.abs()).fillna(0)

        dates = trade_dates
        n = len(dates)
        port = pd.Series(0.0, index=dates)
        prev = set()
        i = 0
        while i < n - 1:
            t = dates[i]
            comp = None
            for name, mat in mats_dict.items():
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
        return annual, sharpe, mdd, yearly, ic_panel

    mats_base = {k: v for k, v in mats_all.items() if k in BASE_7}
    ic_base = {k: v for k, v in ic_all.items() if k in BASE_7}
    mats_ho = {k: v for k, v in mats_all.items() if k in HOLDOUT_4}
    ic_ho = {k: v for k, v in ic_all.items() if k in HOLDOUT_4}

    print(f'\n=== holdout 因子分年度 IC（样本外真面目）===')
    yr = pd.DataFrame(ic_ho).groupby(pd.DataFrame(ic_ho).index.year).mean()
    print(yr.round(4).to_string())

    print(f'\n=== 诚实回测对照（万5, 10日调仓, gate -3%）===')
    a, s, m, y, _ = run_honest(mats_base, ic_base)
    yr_str = ' '.join(f'{k}:{v:+.1%}' for k, v in y.items())
    print(f'  基线 7 因子: 年化 {a:+.2%}, 夏普 {s:.2f}, 回撤 {m:.2%} | {yr_str}')

    a2, s2, m2, y2, icp = run_honest(mats_all, ic_all)
    yr_str2 = ' '.join(f'{k}:{v:+.1%}' for k, v in y2.items())
    allpos = all(v > 0 for v in y2.values())
    print(f'  11 因子(含holdout): 年化 {a2:+.2%}, 夏普 {s2:.2f}, 回撤 {m2:.2%} | {yr_str2} | 全正 {"✓" if allpos else "✗"}')

    # 混合权重检查
    lookback = 250
    rm = icp.rolling(lookback, min_periods=60).mean().shift(5)
    latest = rm.iloc[-1].sort_values(key=abs, ascending=False)
    print(f'\n11 因子最新滚动权重:')
    for name, v in latest.items():
        if abs(v) > 0.001:
            print(f'  {name:>14s}: {v:+.4f}')


if __name__ == '__main__':
    main()

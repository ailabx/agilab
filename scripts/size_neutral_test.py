"""市值中性化对照实验。

诊断结论：turnover 族（最强因子族）与 log 市值截面相关 0.31——
1/3 的信号是"买小票"的市值暴露。本实验对照：

  A. 原版 7 因子 composite（基线，向量化年化 +6.0%）
  B. 市值中性化版：每因子逐日截面回归剥离 log(circ_mv) 后再合成

中性化方法（向量化）：
  f_neutral = f - beta × log_mv_centered
  beta = cov(f, log_mv) / var(log_mv)（逐日截面）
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


def neutralize_by_size(factor: pd.DataFrame, log_mv: pd.DataFrame) -> pd.DataFrame:
    """逐日截面回归剥离市值：f - beta*log_mv_centered（向量化）"""
    f_c = factor.sub(factor.mean(axis=1), axis=0)
    m_c = log_mv.sub(log_mv.mean(axis=1), axis=0)
    denom = (m_c ** 2).sum(axis=1).replace(0, np.nan)
    beta = (f_c * m_c).sum(axis=1) / denom
    # 只在有值处减
    beta = beta.fillna(0.0)
    return factor - beta.values[:, None] * m_c.values


def main():
    print('加载数据...')
    fields = load_all_field_matrices(list(range(2021, 2027)))
    close = fields['close'].loc['20220101': '20261113']
    mask = build_index_membership_matrix(
        '000300.SH', list(range(2021, 2027)), close.index, sorted(close.columns))
    pool_cols = [c for c in mask.columns if mask[c].any()]
    close_pool = apply_pool_mask(close, mask)[pool_cols]
    fwd5 = close_pool.shift(-5) / close_pool - 1.0

    log_mv = np.log(fields['circ_mv'].loc['20220101': '20261113'])[pool_cols]

    engine = ExpressionEngine()
    analyzer = FactorAnalyzer(quantiles=5, min_obs=30)

    mats_raw = {}
    mats_neutral = {}
    ic_raw = {}
    ic_neutral = {}
    for name, expr in FACTOR_SET.items():
        mat = apply_pool_mask(
            engine.eval(expr, fields).loc['20220101': '20261113'], mask)[pool_cols]
        mats_raw[name] = mat
        ic = analyzer.compute_ic(mat, fwd5).set_index('date')['rank_ic']
        ic_raw[name] = ic

        # 市值中性化
        mat_n = neutralize_by_size(mat, log_mv)
        mats_neutral[name] = mat_n
        icn = analyzer.compute_ic(mat_n, fwd5).set_index('date')['rank_ic']
        ic_neutral[name] = icn

    print('因子 IC：原版 vs 市值中性化版')
    print(f'{"因子":>14s} | {"原版IC":>7s} | {"中性IC":>7s} | 变化')
    print('-' * 50)
    for name in FACTOR_SET:
        r = ic_raw[name].mean()
        n = ic_neutral[name].mean()
        print(f'{name:>14s} | {r:>+7.4f} | {n:>+7.4f} | {"↓" if abs(n)<abs(r) else "↑"}{abs(abs(n)-abs(r)):.4f}')

    # 诚实回测对照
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
        return annual, sharpe, mdd, yearly

    print(f'\n=== 诚实回测对照（万5, 10日调仓, gate -3%）===')
    for label, mats_d, ic_d in [
        ('A 原版', mats_raw, ic_raw),
        ('B 市值中性化', mats_neutral, ic_neutral),
    ]:
        annual, sharpe, mdd, yearly = run_honest(mats_d, ic_d)
        yr = ' '.join(f'{y}:{v:+.1%}' for y, v in yearly.items())
        allpos = all(v > 0 for v in yearly.values())
        print(f'{label:>14s}: 年化 {annual:+.2%}, 夏普 {sharpe:.2f}, 回撤 {mdd:.2%}')
        print(f'               {yr} | 全正 {"✓" if allpos else "✗"}')


if __name__ == '__main__':
    main()

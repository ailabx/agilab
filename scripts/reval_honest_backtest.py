"""重估（引擎修复后）：7 因子诚实回测（滚动权重 + gate）。

背景：表达式引擎轴向 bug 修复（.T.rolling 沿 symbol 轴）后，
因子 IC 显著变化。本脚本验证修复后因子在诚实框架下的真实收益。

诊断结论（前一轮已确认）：
- composite 信号真实有效：2022-2024 年化超额 +21%/+28%/+26%（零成本口径）
- 2025 年 -19%（风格翻转年），2026 +3%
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
    fields = load_all_field_matrices(list(range(2021, 2027)))
    close = fields['close'].loc['20220101':'20261113']
    mask = build_index_membership_matrix(
        '000300.SH', list(range(2021, 2027)), close.index, sorted(close.columns))
    pool_cols = [c for c in mask.columns if mask[c].any()]
    close_pool = apply_pool_mask(close, mask)[pool_cols]
    fwd5 = close_pool.shift(-5) / close_pool - 1.0

    engine = ExpressionEngine()
    analyzer = FactorAnalyzer(quantiles=5, min_obs=30)

    mats = {}
    ic_panel = {}
    for name, expr in FACTOR_SET.items():
        mat = apply_pool_mask(
            engine.eval(expr, fields).loc['20220101':'20261113'], mask)[pool_cols]
        mats[name] = mat
        ic = analyzer.compute_ic(mat, fwd5).set_index('date')['rank_ic']
        ic_panel[name] = ic
    ic_panel = pd.DataFrame(ic_panel)

    # 滚动权重（动态方向+幅度，无 t 门槛——信噪比数据现实）
    lookback = 250
    roll_mean = ic_panel.rolling(lookback, min_periods=60).mean().shift(5)
    signed_w = (np.sign(roll_mean) * roll_mean.abs()).fillna(0)

    trade_dates = close_pool.index
    stock_ret = close_pool.shift(-1) / close_pool - 1.0
    pool_mom = close_pool.pct_change(20).mean(axis=1)

    def run_honest(topk=20, fee=0.0005, hold=5, use_gate=True):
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
            if use_gate and t in pool_mom.index and pool_mom.loc[t] <= 0:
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

    for label, kw in [
        ('top20+gate', dict(use_gate=True)),
        ('top20 无gate', dict(use_gate=False)),
        ('top10+gate', dict(use_gate=True, topk=10)),
        ('top20+gate/10日', dict(use_gate=True, hold=10)),
    ]:
        annual, sharpe, mdd, yearly = run_honest(**kw)
        yr = ' '.join(f'{y}:{v:+.1%}' for y, v in yearly.items())
        print(f'{label:>16s}: 年化 {annual:+.2%}, 夏普 {sharpe:.2f}, 回撤 {mdd:.2%}')
        print(f'                 {yr} | 全正 {"✓" if all(v > 0 for v in yearly.values()) else "✗"}')


if __name__ == '__main__':
    main()

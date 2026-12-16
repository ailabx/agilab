"""13 因子 composite 回测（进化增量验证）。

原 7 因子版（修复后引擎）+ 进化引擎挖出的 6 个量价交互因子，
对照回测验证"进化增量 → 组合收益"链路。

诚实口径：滚动 250 日 IC 权重（shift 5 防前视）、池动量 gate、
10 日调仓、万 5 单边、T 日信号 T+1 收盘成交。
"""
import logging

logging.basicConfig(level=logging.WARNING)

import numpy as np
import pandas as pd

from alphalab.data.index_weight import apply_pool_mask, build_index_membership_matrix
from alphalab.lab.factors.analysis import FactorAnalyzer, load_all_field_matrices
from alphalab.lab.factors.expression import ExpressionEngine

# 原 7 因子（修复后基线）
BASE_7 = {
    'turnover_10': 'cs_rank(-ts_mean(turnover_rate, 10))',
    'low_vol': 'cs_rank(-ts_std(ts_return(close, 1), 20))',
    'price_pos_40': 'cs_rank(signedpower(-(close - ts_min(low, 40)) / (ts_max(high, 15) - ts_min(low, 40) + 0.001), 2.0))',
    'hi_lo_age': 'cs_rank(-ts_argmax(high, 40) / 28.0 + ts_argmin(low, 40) / 28.0)',
    'skew_ret': 'cs_scale(-ts_skew(ts_return(close, 5), 20))',
    'neg_atr': 'cs_rank(-ts_atr(high, low, close, 14) / close)',
    'turnover_3': 'cs_rank(-ts_mean(turnover_rate, 3))',
}

# 进化新产出 6 个（evolution_run_postfix 的 gen>0 精英）
EVOLVED_6 = {
    'ev_corr_struct': 'cs_rank(ts_decay_linear(ts_corr(ts_delta(close, 5) * (amount / circ_mv), ts_std(ts_return(close, 1), 20) * (1 + ts_corr(volume, close, 3)), 10) / ts_std(ts_delta(close, 5) * (amount / circ_mv), 20), 10))',
    'ev_amount_x_px': 'cs_rank(-ts_zscore(amount, 10) * ts_delta(close, 5))',
    'ev_amtcmv_x_px': 'cs_rank(ts_decay_linear(-ts_zscore(amount / circ_mv, 20) * ts_delta(close, 5), 5) * cs_rank(-ts_corr(ts_return(close, 5), ts_delta(log(amount), 5), 20)))',
    'ev_vr_x_rev': 'cs_rank(-ts_zscore(volume_ratio, 20) * ts_return(close, 5))',
    'ev_resi_x_to': 'cs_rank(-ts_corr(ts_resi(close, 20), turnover_rate_f, 20))',
    'ev_vol_x_pvc': 'cs_rank(-ts_ema(ts_std(ts_return(close, 1), 3) * (1 + ts_corr(volume, close, 10)) * abs(ts_corr(close, volume, 5)), 40))',
}


def main():
    fields = load_all_field_matrices(list(range(2021, 2027)))
    close = fields['close'].loc['20220101': '20261113']
    mask = build_index_membership_matrix(
        '000300.SH', list(range(2021, 2027)), close.index, sorted(close.columns))
    pool_cols = [c for c in mask.columns if mask[c].any()]
    close_pool = apply_pool_mask(close, mask)[pool_cols]
    fwd5 = close_pool.shift(-5) / close_pool - 1.0

    engine = ExpressionEngine()
    analyzer = FactorAnalyzer(quantiles=5, min_obs=30)

    trade_dates = close_pool.index
    stock_ret = close_pool.shift(-1) / close_pool - 1.0
    pool_mom = close_pool.pct_change(20).mean(axis=1)

    def run_honest(mats_dict, topk=20, fee=0.0005, hold=10, use_gate=True):
        ic_panel = pd.DataFrame({
            name: analyzer.compute_ic(mat, fwd5).set_index('date')['rank_ic']
            for name, mat in mats_dict.items()
        })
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
        return annual, sharpe, mdd, yearly, ic_panel

    def report(label, mats_dict, **kw):
        annual, sharpe, mdd, yearly, ic_panel = run_honest(mats_dict, **kw)
        yr = ' '.join(f'{y}:{v:+.1%}' for y, v in yearly.items())
        allpos = all(v > 0 for v in yearly.values())
        print(f'{label:>22s}: 年化 {annual:+.2%}, 夏普 {sharpe:.2f}, 回撤 {mdd:.2%} | {yr} | 全正 {"✓" if allpos else "✗"}')
        return ic_panel

    # 计算 13 个因子矩阵
    print('计算因子矩阵...')
    mats_all = {}
    for name, expr in {**BASE_7, **EVOLVED_6}.items():
        try:
            mat = apply_pool_mask(
                engine.eval(expr, fields).loc['20220101': '20261113'], mask)[pool_cols]
            mats_all[name] = mat
        except Exception as ex:
            print(f'  [FAIL] {name}: {ex}')

    mats_base = {k: v for k, v in mats_all.items() if k in BASE_7}
    mats_evol = {k: v for k, v in mats_all.items() if k in EVOLVED_6}

    print(f'\n=== 对照回测（{len(mats_all)} 因子全部有效）===')
    ic1 = report('基线 7 因子', mats_base)
    ic2 = report('进化 6 因子(单独)', mats_evol)
    ic3 = report('合成 13 因子', mats_all)

    # 分年度 IC 对照（进化因子是否真的贡献了增量）
    print('\n=== 进化 6 因子分年度 IC ===')
    yr = ic2.groupby(ic2.index.year).mean()
    print(yr.round(4).to_string())

    # 基线 vs 合成的滚动权重活跃对比
    print('\n=== 合成 13 因子最新滚动权重 ===')
    lookback = 250
    rm = ic3.rolling(lookback, min_periods=60).mean().shift(5)
    latest = rm.iloc[-1].sort_values(key=abs, ascending=False)
    for name, v in latest.items():
        if abs(v) > 0.001:
            print(f'  {name:>16s}: {v:+.4f}')


if __name__ == '__main__':
    main()

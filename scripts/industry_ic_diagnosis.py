"""行业 IC 分布诊断（中性化裁决）。

方法：7 因子基线池在 CSI300 上按东财行业（stock_basic.industry，约 60 类）
分组计算分行业 IC，检验：
  1. 因子 IC 是否集中在少数行业（集中度 = top3 行业 IC 贡献占比）
  2. 某些行业里因子是否反向（风格暴露的信号）
  3. 市值暴露：因子值与 log(circ_mv) 的截面相关

裁决标准：
  - 某因子 top3 行业 IC 贡献 > 50% → 必须中性化
  - 市值相关 |corr| > 0.3 → 必须中性化
  - 分布均匀（top3 < 30% 且市值 |corr| < 0.15）→ 缓做
"""
import logging

logging.basicConfig(level=logging.WARNING)

import numpy as np
import pandas as pd

from alphalab.data.index_weight import apply_pool_mask, build_index_membership_matrix
from alphalab.data.tushare_client import TushareClient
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
    close = fields['close'].loc['20220101': '20261113']
    mask = build_index_membership_matrix(
        '000300.SH', list(range(2021, 2027)), close.index, sorted(close.columns))
    pool_cols = [c for c in mask.columns if mask[c].any()]
    close_pool = apply_pool_mask(close, mask)[pool_cols]
    fwd5 = close_pool.shift(-5) / close_pool - 1.0

    # 行业映射（东财行业，tushare stock_basic）
    client = TushareClient()
    basic = client.query('stock_basic', fields='ts_code,industry')
    # symbol 格式对齐：000001.SZ → ts_code 同格式
    industry_map = dict(zip(basic['ts_code'], basic['industry']))
    ind_series = pd.Series({c: industry_map.get(c, '未知') for c in pool_cols})
    print(f'行业映射: {ind_series.notna().sum()}/{len(pool_cols)}, 行业数: {ind_series.nunique()}')
    # CSI300 内的行业分布
    print(f'CSI300 内行业分布 top10:')
    print(ind_series.value_counts().head(10).to_string())

    # 市值矩阵
    circ_mv = fields['circ_mv'].loc['20220101': '20261113'] if 'circ_mv' in fields else None

    engine = ExpressionEngine()
    analyzer = FactorAnalyzer(quantiles=5, min_obs=30)

    print(f'\n{"="*90}')
    print(f'{"因子":>14s} | {"全池IC":>7s} | {"IC加权行业集中度":>10s} | {"top3行业":>28s} | {"市值|corr|":>8s} | 裁决')
    print('-' * 90)

    verdicts = []
    for name, expr in FACTOR_SET.items():
        mat = apply_pool_mask(
            engine.eval(expr, fields).loc['20220101': '20261113'], mask)[pool_cols]

        # 全池 IC
        ic_all = analyzer.compute_ic(mat, fwd5).set_index('date')['rank_ic'].mean()

        # 分行业 IC：逐日在每个行业内算 rank IC，再对行业取均值（按行业内股票数加权）
        ind_ics = {}
        for ind, syms in ind_series.groupby(ind_series).groups.items():
            cols = [s for s in syms if s in mat.columns]
            if len(cols) < 10:   # 行业股票太少跳过
                continue
            sub = mat[cols]
            sub_fwd = fwd5[cols]
            daily = analyzer.compute_ic(sub, sub_fwd).set_index('date')['rank_ic']
            if len(daily.dropna()) > 100:
                ind_ics[ind] = (daily.mean(), len(cols))

        # IC 加权集中度：贡献 = IC_ind × n_stocks
        if ind_ics:
            weights = {k: abs(v[0]) * v[1] for k, v in ind_ics.items()}
            total_w = sum(weights.values())
            top3 = sorted(weights.items(), key=lambda kv: -kv[1])[:3]
            top3_share = sum(w for _, w in top3) / total_w if total_w > 0 else 0
            top3_str = '/'.join(f'{k}({v[1]:.3f})' for k, v in top3)[:28]
        else:
            top3_share, top3_str = 0, ''

        # 市值相关：因子值 vs log(circ_mv) 逐日截面相关均值
        size_corr = 0.0
        if circ_mv is not None:
            cm = circ_mv.loc['20220101': '20261113'][pool_cols]
            both = mat.notna() & cm.notna()
            corrs = []
            sample_dates = mat.index[::20]
            for d in sample_dates:
                f = mat.loc[d][both.loc[d]]
                m = np.log(cm.loc[d][both.loc[d]])
                if len(f) > 30 and f.std() > 0 and m.std() > 0:
                    corrs.append(f.corr(m))
            size_corr = float(np.mean([abs(c) for c in corrs if pd.notna(c)])) if corrs else 0

        # 裁决
        need = (top3_share > 0.5) or (size_corr > 0.3)
        maybe = (top3_share > 0.35) or (size_corr > 0.2)
        verdict = '必须中性化' if need else ('建议中性化' if maybe else '可缓')
        verdicts.append((name, verdict))

        print(f'{name:>14s} | {ic_all:>+7.4f} | {top3_share:>10.1%} | {top3_str:>28s} | {size_corr:>8.3f} | {verdict}')

    print(f'\n=== 裁决汇总 ===')
    for name, v in verdicts:
        print(f'  {name:>14s}: {v}')


if __name__ == '__main__':
    main()

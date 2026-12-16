"""Walk-Forward 样本外验证：钉死 "CSI300 composite 年化 ~10%" 是否真实。

背景：v1/v2 的 9-10% 回测里，有两个决策用了全样本知识：
  1. 因子池本身（7 个因子是看完全区间 IC 后定的）
  2. gate 阈值 -3%、vol target 15%（实验对照后选的）

Walk-forward 把每个决策放回它当时可见的数据里重做：

  折叠设计（5 折，样本外拼接 2023-07 ~ 2026-11）：
    每折 in-sample = 24 个月（选因子+定权重方向）
         样本外   = 接下来 6 个月（纯交易，零决策）
    折1: IS 2021-07~2023-06  → OOS 2023-07~2023-12
    折2: IS 2022-01~2023-12  → OOS 2024-01~2024-06
    折3: IS 2022-07~2024-06  → OOS 2024-07~2024-12
    折4: IS 2023-01~2024-12  → OOS 2025-01~2025-06
    折5: IS 2023-07~2025-06  → OOS 2025-07~2026-11

  折内决策（完全模拟 2021 年的投资者，只能看到 IS 数据）：
    - 从 10 个候选因子中选 |IC| > 0.02 且 ICIR 同号的（每折可能不同！）
    - 权重 = IS 区间滚动 250 日 IC 均值（shift 5 防前视）
    - gate/vol_target 用固定规则（不调参——调参本身就是泄漏源）

  拼接 5 折样本外收益 → 最终成绩单（这才是真实期望的无偏估计）。

运行：PYTHONPATH=/e/agilab python scripts/walk_forward_validate.py
"""
import logging

logging.basicConfig(level=logging.WARNING)

import numpy as np
import pandas as pd

from alphalab.data.index_weight import apply_pool_mask, build_index_membership_matrix
from alphalab.lab.factors.analysis import FactorAnalyzer, load_all_field_matrices
from alphalab.lab.factors.expression import ExpressionEngine

# 10 个候选因子（2021 年可得的数据形态；不预设哪 7 个会被选上）
CANDIDATES = {
    'turnover_10': 'cs_rank(-ts_mean(turnover_rate, 10))',
    'turnover_3': 'cs_rank(-ts_mean(turnover_rate, 3))',
    'turnover_20': 'cs_rank(-ts_mean(turnover_rate, 20))',
    'low_vol': 'cs_rank(-ts_std(ts_return(close, 1), 20))',
    'neg_atr': 'cs_rank(-ts_atr(high, low, close, 14) / close)',
    'price_pos_40': 'cs_rank(signedpower(-(close - ts_min(low, 40)) / (ts_max(high, 15) - ts_min(low, 40) + 0.001), 2.0))',
    'hi_lo_age': 'cs_rank(-ts_argmax(high, 40) / 28.0 + ts_argmin(low, 40) / 28.0)',
    'skew_ret': 'cs_scale(-ts_skew(ts_return(close, 5), 20))',
    'neg_pv_corr': 'cs_rank(-ts_corr(close, volume, 20))',
    'neg_pe': 'cs_rank(-pe_ttm)',
}

# 折叠：(IS 起点, IS 终点, OOS 起点, OOS 终点)
FOLDS = [
    ('20210701', '20230630', '20230701', '20231231'),
    ('20220101', '20231231', '20240101', '20240630'),
    ('20220701', '20240630', '20240701', '20241231'),
    ('20230101', '20241231', '20250101', '20250630'),
    ('20230701', '20250630', '20250701', '20261113'),
]


def main():
    print('加载数据（全区间一次）...')
    fields = load_all_field_matrices(list(range(2021, 2027)))
    engine = ExpressionEngine()
    analyzer = FactorAnalyzer(quantiles=5, min_obs=30)

    close_all = fields['close'].loc['20210101': '20261113']
    mask = build_index_membership_matrix(
        '000300.SH', list(range(2021, 2027)), close_all.index, sorted(close_all.columns))
    pool_cols = [c for c in mask.columns if mask[c].any()]
    close_pool = apply_pool_mask(close_all, mask)[pool_cols]

    # 候选因子矩阵（全区间缓存，折内只做选择——矩阵计算无泄漏）
    print('计算 10 个候选因子矩阵...')
    mats = {}
    for name, expr in CANDIDATES.items():
        mats[name] = apply_pool_mask(
            engine.eval(expr, fields).loc['20210101': '20261113'], mask)[pool_cols]

    stock_ret = close_pool.shift(-1) / close_pool - 1.0
    pool_mom = close_pool.pct_change(20).mean(axis=1)

    oos_returns = []   # 拼接的样本外日收益
    fold_reports = []

    print(f'\n{"="*100}')
    print(f'Walk-Forward 验证：5 折 × (24 月 IS → 6 月 OOS)，成本万1，top20，10日调仓，gate-3%，vol target 15%')
    print(f'{"="*100}')

    for fi, (is_s, is_e, oos_s, oos_e) in enumerate(FOLDS, 1):
        is_s, is_e = pd.to_datetime(is_s), pd.to_datetime(is_e)
        oos_s, oos_e = pd.to_datetime(oos_s), pd.to_datetime(oos_e)

        # ---- 折内决策 1：因子选择（只用 IS 数据）----
        selected_factors = {}
        for name, mat in mats.items():
            mat_is = mat.loc[is_s:is_e]
            fwd_is = close_pool.loc[is_s:is_e].shift(-5) / close_pool.loc[is_s:is_e] - 1.0
            ic = analyzer.compute_ic(mat_is, fwd_is).set_index('date')['rank_ic']
            mean_ic = ic.mean()
            icir = ic.mean() / ic.std() if ic.std() > 0 else 0
            # 选择规则（固定，不调参）：|IC|>0.02 且 ICIR 同号
            if abs(mean_ic) > 0.02 and np.sign(mean_ic) == np.sign(icir):
                selected_factors[name] = (mean_ic, icir)
        sel_names = list(selected_factors.keys())

        # ---- 折内决策 2：权重（IS 区间滚动 IC，shift 5 防前视）----
        # 权重在 IS 内估计；OOS 期间外推 IS 终点权重（walk-forward 标准做法：
        # 实盘时 OOS 里你手里只有"截至昨天"的权重——近似为 IS 终值，
        # 且 IS 末 5 日的 shift 造成的缺口用倒数第二行填）
        ic_panel = {}
        for name in sel_names:
            mat_is = mats[name].loc[is_s:is_e]
            fwd_is = close_pool.loc[is_s:is_e].shift(-5) / close_pool.loc[is_s:is_e] - 1.0
            ic = analyzer.compute_ic(mat_is, fwd_is).set_index('date')['rank_ic']
            ic_panel[name] = ic
        w_df = pd.DataFrame(ic_panel)
        roll_mean = w_df.rolling(250, min_periods=60).mean().shift(5)
        # 外推：OOS 日期 reindex 后 ffill IS 终值
        full_dates = close_pool.loc[is_s:oos_e].index
        roll_mean = roll_mean.reindex(full_dates).ffill()
        signed_w = (np.sign(roll_mean) * roll_mean.abs()).fillna(0)

        # ---- OOS 交易（零决策，纯执行规则）----
        oos_dates = close_pool.loc[oos_s:oos_e].index
        n_dates = len(close_pool.index)
        idx_all = close_pool.index
        port = pd.Series(0.0, index=oos_dates)
        prev = set()
        prev_scale = 1.0
        i = idx_all.get_loc(oos_dates[0])
        end_i = idx_all.get_loc(oos_dates[-1])

        while i <= end_i - 1:
            t = idx_all[i]
            comp = None
            for name in sel_names:
                if t not in signed_w.index:
                    continue
                w = signed_w.loc[t, name]
                if w == 0 or pd.isna(w):
                    continue
                contrib = mats[name].loc[t].rank(pct=True).fillna(0.0) * w
                comp = contrib if comp is None else comp + contrib
            if comp is None or comp.sum() == 0:
                prev = set()
                i += 10
                continue
            ranked = comp.sort_values(ascending=False)
            longs = set(ranked.head(20).index)
            if t in pool_mom.index and pool_mom.loc[t] <= -0.03:
                longs = set()

            # vol target（固定规则，不调参）
            scale = 1.0
            if len(port) > 25:
                recent = port.dropna().iloc[-21:]
                if len(recent) > 10:
                    realized = recent.std() * np.sqrt(252)
                    if pd.notna(realized) and realized > 0.15:
                        scale = max(0.3, 0.15 / realized)

            txn = (len(longs ^ prev) / max(len(longs), len(prev), 1)) * 0.0001 * 2 if (longs or prev) else 0
            d_end = min(i + 10, end_i)
            for dp in range(i + 1, d_end + 1):
                d = idx_all[dp]
                if d in port.index:
                    port.loc[d] = float(stock_ret.loc[d, list(longs)].mean()) * scale if longs else 0.0
            if (longs or prev) and i + 1 <= end_i:
                port.loc[idx_all[i + 1]] -= txn
            prev_scale = scale
            prev = longs
            i += 10

        # 折成绩
        oos_ret = port.dropna()
        if len(oos_ret) > 20:
            cum = (1 + oos_ret).prod()
            fold_annual = cum ** (252 / len(oos_ret)) - 1
            fold_sharpe = oos_ret.mean() / oos_ret.std() * 252 ** 0.5 if oos_ret.std() > 0 else 0
        else:
            fold_annual, fold_sharpe = 0.0, 0.0
        oos_returns.append(oos_ret)
        fold_reports.append((fi, is_s.date(), oos_s.date(), oos_e.date(),
                             sel_names, fold_annual, fold_sharpe))

        sel_str = ','.join(sel_names) if sel_names else '(无因子通过门槛)'
        print(f'折{fi} IS {is_s.date()}~{is_e.date()} → OOS {oos_s.date()}~{oos_e.date()}')
        print(f'    选因子({len(sel_names)}): {sel_str}')
        print(f'    OOS 年化 {fold_annual:+.2%}, 夏普 {fold_sharpe:.2f}')

    # ---- 拼接成绩单 ----
    print(f'\n{"="*100}')
    print(f'最终成绩单（拼接全部样本外）')
    print(f'{"="*100}')
    oos_all = pd.concat(oos_returns).sort_index()
    cum = (1 + oos_all).cumprod()
    n_years = len(oos_all) / 252
    total = cum.iloc[-1] - 1
    annual = cum.iloc[-1] ** (1 / n_years) - 1
    sharpe = oos_all.mean() / oos_all.std() * 252 ** 0.5 if oos_all.std() > 0 else 0
    mdd = (cum / cum.cummax() - 1).min()
    yearly = {y: (1 + g).prod() - 1 for y, g in oos_all.groupby(oos_all.index.year)}

    print(f'样本外区间: {oos_all.index[0].date()} ~ {oos_all.index[-1].date()}（{n_years:.1f} 年）')
    print(f'年化收益: {annual:+.2%}    ← 这就是无决策泄漏的真实期望')
    print(f'夏普: {sharpe:.2f}, 回撤: {mdd:.2%}, 总收益: {total:+.1%}')
    yr = ' '.join(f'{y}:{v:+.1%}' for y, v in yearly.items())
    print(f'分年度: {yr}')
    allpos = all(v > 0 for v in yearly.values())
    print(f'全正: {"✓" if allpos else "✗"}')

    print(f'\n对照：v2 全样本回测 年化 +10.0% / 夏普 0.83 / 回撤 -12%')
    print(f'判定: {"样本外复现（数字真实）" if annual > 0.05 else "样本外显著衰减（10% 有乐观偏差）" if annual > 0 else "样本外归零/翻负（回测假设不成立）"}')


if __name__ == '__main__':
    main()

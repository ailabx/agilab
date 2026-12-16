"""composite v2 实验：自适应权重窗口 + 波动率目标仓位。

针对 v1 的两个已定位瓶颈：
  1. 权重滞后：250 日固定窗口对因子状态切换响应慢半年
     （holdout 因子 2026 IC 0.067，但被 2025 弱数据压制的权重接不住）
  2. 回撤 -14%：满仓 top20 无仓位管理

设计：
  A. 自适应窗口（adaptive）：
     每因子按"IC 半衰"动态定窗口——近期 IC 与长期 IC 的偏离度大（状态切换中）
     → 缩短窗口（120 日）；稳定 → 长窗（250 日）。
     响应速度对半，代价是噪音变大，用 2 倍 IC 衰减中值平滑。
  B. 波动率目标（vol_target）：
     组合近 20 日已实现波动年化 > 目标（15%）→ 按比例减仓；
     低波动 → 满仓（不加杠杆）。
  C. A+B 组合。

对照矩阵（全部诚实口径：T+1、万5、gate -3%、10 日调仓）：
  v1 基线 / A / B / C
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


def adaptive_weights(ic_panel: pd.DataFrame, horizon: int = 5,
                     long_lb: int = 250, short_lb: int = 120,
                     switch_quantile: float = 0.5) -> pd.DataFrame:
    """
    自适应窗口权重。

    切换检测：|ic_recent(60日) - ic_long(250日)| 的截面标准化值超过中位数的因子
    视为"状态切换中"→ 用短窗；否则长窗。输出与 v1 相同的 signed 权重矩阵。
    """
    recent = ic_panel.rolling(60, min_periods=30).mean()
    long_m = ic_panel.rolling(long_lb, min_periods=60).mean()
    # 偏离度：近期 IC 与长期 IC 的差（状态漂移信号）
    drift = (recent - long_m).abs()
    drift_std = drift.rolling(250, min_periods=60).std().replace(0, np.nan)
    drift_z = (drift - drift.rolling(250, min_periods=60).mean()) / drift_std

    # 逐日逐因子：drift_z 高于当日截面中位 → 短窗，否则长窗
    switch = drift_z.gt(drift_z.quantile(switch_quantile, axis=1), axis=0)

    mean_long = ic_panel.rolling(long_lb, min_periods=60).mean()
    mean_short = ic_panel.rolling(short_lb, min_periods=40).mean()
    roll_mean = mean_long.where(~switch, mean_short)
    # 防前视：T 日 IC 需 T+horizon 才可知
    roll_mean = roll_mean.shift(horizon)
    return (np.sign(roll_mean) * roll_mean.abs()).fillna(0)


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

    mats = {}
    ic_panel = {}
    for name, expr in FACTOR_SET.items():
        mat = apply_pool_mask(
            engine.eval(expr, fields).loc['20220101': '20261113'], mask)[pool_cols]
        mats[name] = mat
        ic = analyzer.compute_ic(mat, fwd5).set_index('date')['rank_ic']
        ic_panel[name] = ic
    ic_panel = pd.DataFrame(ic_panel)

    trade_dates = close_pool.index
    stock_ret = close_pool.shift(-1) / close_pool - 1.0
    pool_mom = close_pool.pct_change(20).mean(axis=1)

    # 两种权重
    w_v1 = (np.sign(ic_panel.rolling(250, min_periods=60).mean().shift(5)) *
            ic_panel.rolling(250, min_periods=60).mean().shift(5).abs()).fillna(0)
    w_ad = adaptive_weights(ic_panel)

    # 诊断：自适应窗口的切换频率
    switch_count = (w_ad != 0) & (w_v1 != 0)
    print(f'自适应权重激活天数占比: {(w_ad.abs().sum(axis=1) > 0).mean():.0%}')
    # 短窗生效日（权重非零且与 v1 不同）
    diff_days = ((w_ad.sum(axis=1) - w_v1.sum(axis=1)).abs() > 1e-9)
    print(f'与 v1 权重不同的天数: {diff_days.mean():.0%}')

    def run_honest(signed_w, use_vol_target=False, vol_target=0.15,
                   topk=20, fee=0.0005, hold=10):
        dates = trade_dates
        n = len(dates)
        port = pd.Series(0.0, index=dates)
        prev = set()
        prev_scale = 1.0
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

            # 波动率目标：用组合近 20 日已实现波动（含空仓期=0）
            scale = 1.0
            if use_vol_target and len(port.iloc[max(0, i-20):i]) > 10:
                recent_ret = port.iloc[max(0, i-20):i]
                realized = recent_ret.std() * np.sqrt(252)
                if pd.notna(realized) and realized > vol_target:
                    scale = max(0.3, vol_target / realized)

            txn = (len(longs ^ prev) / max(len(longs), len(prev), 1)) * fee * 2 if (longs or prev) else 0
            d_end = min(i + hold, n - 1)
            for dp in range(i + 1, d_end + 1):
                d = dates[dp]
                port.loc[d] = float(stock_ret.loc[d, list(longs)].mean()) * scale if longs else 0.0
            if (longs or prev) and i + 1 < n:
                # 仓位调整的换手按比例折算（粗略：scale 变化的 |Δ|）
                scale_chg = abs(scale - prev_scale) if (longs and prev) else 0
                port.loc[dates[i + 1]] -= txn * (1 + scale_chg * 0.5)
            prev_scale = scale
            prev = longs
            i += hold
        port = port.iloc[1:]
        cum = (1 + port).cumprod()
        annual = cum.iloc[-1] ** (252 / len(port)) - 1
        sharpe = port.mean() / port.std() * 252 ** 0.5 if port.std() > 0 else 0
        mdd = (cum / cum.cummax() - 1).min()
        yearly = {y: (1 + g).prod() - 1 for y, g in port.groupby(port.index.year)}
        return annual, sharpe, mdd, yearly

    print(f'\n=== 对照矩阵（万5, 10日调仓, gate -3%）===')
    configs = [
        ('v1 基线', w_v1, False),
        ('A 自适应权重', w_ad, False),
        ('B v1+波动率目标', w_v1, True),
        ('C 自适应+波动率目标', w_ad, True),
    ]
    for label, w, vt in configs:
        annual, sharpe, mdd, yearly = run_honest(w, use_vol_target=vt)
        yr = ' '.join(f'{y}:{v:+.1%}' for y, v in yearly.items())
        allpos = all(v > 0 for v in yearly.values())
        print(f'{label:>18s}: 年化 {annual:+.2%}, 夏普 {sharpe:.2f}, 回撤 {mdd:.2%}')
        print(f'                     {yr} | 全正 {"✓" if allpos else "✗"}')

    # 自适应权重下 2026 年的响应性检查（holdout 因子问题不复存在——这池是 7 因子）
    print(f'\n2026 权重响应检查（v1 vs 自适应）：')
    for name in ['turnover_10', 'low_vol', 'neg_atr']:
        w1_26 = w_v1[name].loc['2026'].mean()
        wa_26 = w_ad[name].loc['2026'].mean()
        print(f'  {name:>14s}: v1 {w1_26:+.4f} → 自适应 {wa_26:+.4f}')


if __name__ == '__main__':
    main()

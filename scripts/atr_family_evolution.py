"""ATR 族定向变异扩族（引擎修复后）。

背景：轴向 bug 修复后 ATR/close 取反跃升最强族（IC -0.064，ICIR -0.24）。
本脚本系统化生成 ATR 变体并做正交评估，找扩族因子。

变异维度（4 轴交叉）：
  1. 窗口：5/10/14/20/28/40/60
  2. 归一化：/close, /ts_mean(close,20), /ts_atr的zscore, ts_std 归一
  3. 截面包裹：cs_rank / cs_zscore / cs_scale / 裸值
  4. 交叉：ATR × turnover（低波+低换手共振）、ATR × 换手zscore
正交基准：5 个 v2 通过门槛的精英（fitness_v2_post_fix）+ ATR 原版。

评估口径：CSI300 h=5, 2022-2026 全区间，分年度 IC + 与基准链的增量 IC。
"""
import itertools
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.WARNING)

import numpy as np
import pandas as pd

from alphalab.data.index_weight import apply_pool_mask, build_index_membership_matrix
from alphalab.lab.factors.analysis import FactorAnalyzer, load_all_field_matrices
from alphalab.lab.factors.expression import ExpressionEngine

# ---------------------------------------------------------------------------
# 变体生成（结构变异，不调 LLM —— 快速扩族）
# ---------------------------------------------------------------------------

WINDOWS = [5, 10, 14, 20, 28, 40, 60]
NORMS = {
    'raw': '',                                    # /close 由基数承担
    'ma20': ' / ts_mean(close, 20)',
    'zscore': '',                                 # 由 ts_zscore 包裹承担
}
WRAPS = ['cs_rank', 'cs_zscore', 'cs_scale', '']


def gen_variants():
    variants = {}
    # 维度 1-3：窗口 × 归一 × 包裹
    for w, (nname, nsuffix), wrap in itertools.product(WINDOWS, NORMS.items(), WRAPS):
        base = f'ts_atr(high, low, close, {w}) / close{nsuffix}'
        if nname == 'zscore':
            base = f'ts_zscore(ts_atr(high, low, close, {w}) / close, 60)'
        expr = f'-({base})' if wrap == '' else f'-{wrap}({base})'
        key = f'atr_w{w}_{nname}_{wrap or "raw"}'
        variants[key] = expr

    # 维度 4：交叉（ATR 取反 × 换手率族 —— 低波+低换手共振）
    for w in [10, 14, 20, 28]:
        variants[f'atr_x_to_w{w}'] = (
            f'cs_rank(-ts_atr(high, low, close, {w}) / close * ts_mean(turnover_rate, {w}))'
        )
        variants[f'atr_x_tz_w{w}'] = (
            f'cs_rank(-ts_atr(high, low, close, {w}) / close * ts_zscore(turnover_rate, {w}))'
        )
        # ATR 变化率（波动率结构变化，非水平）
        variants[f'atr_chg_w{w}'] = (
            f'cs_rank(-ts_delta(ts_atr(high, low, close, {w}) / close, {w}))'
        )
        # ATR 与长期 ATR 之比（短期波动相对长期位置）
        variants[f'atr_ratio_{w}'] = (
            f'cs_rank(-(ts_atr(high, low, close, {w}) / ts_atr(high, low, close, {2*w})))'
        )
    return variants


# 精英基准（fitness_v2_post_fix 的 5 个通过因子 + ATR 原版）
ELITE_BASE = [
    'cs_rank(-ts_mean(turnover_rate, 10))',
    'cs_rank(-ts_std(ts_return(close, 1), 20))',
    'cs_rank(-ts_atr(high, low, close, 14) / close)',
    'cs_rank(-ts_argmax(high, 40) / 28.0 + ts_argmin(low, 40) / 28.0)',
    'cs_scale(-ts_skew(ts_return(close, 5), 20))',
]


def main():
    variants = gen_variants()
    print(f'生成 ATR 变体: {len(variants)} 个')

    fields = load_all_field_matrices(list(range(2021, 2027)))
    close = fields['close'].loc['20220101': '20261113']
    mask = build_index_membership_matrix(
        '000300.SH', list(range(2021, 2027)), close.index, sorted(close.columns))
    pool_cols = [c for c in mask.columns if mask[c].any()]
    close_pool = apply_pool_mask(close, mask)[pool_cols]
    fwd5 = close_pool.shift(-5) / close_pool - 1.0

    engine = ExpressionEngine()
    analyzer = FactorAnalyzer(quantiles=5, min_obs=30)

    # 基准矩阵缓存（正交链用）
    base_mats = {}
    base_names = ['e1', 'e2', 'atr0', 'e3', 'e4']
    for name, expr in zip(base_names, ELITE_BASE):
        mat = apply_pool_mask(
            engine.eval(expr, fields).loc['20220101':'20261113'], mask)[pool_cols]
        base_mats[name] = mat

    # 向量化截面剥离（fitness.py 同款逻辑）
    def strip(f, e):
        f_c = f.sub(f.mean(axis=1), axis=0)
        e_c = e.sub(e.mean(axis=1), axis=0)
        denom = (e_c ** 2).sum(axis=1).replace(0, np.nan)
        beta = (f_c * e_c).sum(axis=1) / denom
        return f - beta.values[:, None] * e.values

    results = []
    n_eval = 0
    for key, expr in variants.items():
        try:
            mat = apply_pool_mask(
                engine.eval(expr, fields).loc['20220101':'20261113'], mask)[pool_cols]
        except Exception as ex:
            print(f'[FAIL] {key}: {ex}')
            continue
        n_eval += 1
        ic = analyzer.compute_ic(mat, fwd5).set_index('date')['rank_ic']
        by = {y: ic[ic.index.year == y].mean() for y in range(2022, 2027)}

        # 正交化：对 5 个基准剥离（跳过与自身同式的 atr0）
        residual = mat
        for bn, bm in base_mats.items():
            if key == 'atr_w14_raw_raw' and bn == 'atr0':
                continue  # 自身
            if expr.strip() == ELITE_BASE[2].strip():
                continue
            residual = strip(residual, bm)
        resid_ic = analyzer.compute_ic(residual, fwd5).set_index('date')['rank_ic']

        results.append({
            'key': key, 'expression': expr,
            'ic': float(ic.mean()), 'icir': float(ic.mean() / ic.std() if ic.std() > 0 else 0),
            'ortho_ic': float(resid_ic.mean()),
            'by_year': {str(y): float(by[y]) for y in range(2022, 2027)},
        })

    df = pd.DataFrame(results)
    df['abs_ortho'] = df['ortho_ic'].abs()
    df = df.sort_values('abs_ortho', ascending=False)

    print(f'\n评估完成: {n_eval}/{len(variants)}')
    print(f'\n=== 按正交化后独立 IC 排序 Top 20 ===')
    print(f'{"#":>3s} | {"原始IC":>7s} | {"独立IC":>7s} | {"22":>6s} | {"23":>6s} | {"24":>6s} | {"25":>6s} | {"26":>6s} | 变体')
    print('-' * 118)
    for i, row in enumerate(df.head(20).itertuples(), 1):
        yr = [row.by_year[str(y)] for y in range(2022, 2027)]
        print(f'{i:>3d} | {row.ic:>+7.4f} | {row.ortho_ic:>+7.4f} | '
              f'{yr[0]:>+6.3f} | {yr[1]:>+6.3f} | {yr[2]:>+6.3f} | {yr[3]:>+6.3f} | {yr[4]:>+6.3f} | {row.key}')

    out = Path.home() / '.agilab' / 'alphaminer' / 'atr_family_variants.json'
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n已保存 {out}')

    # 显著变体提示（独立 IC > 0.015 且 2025 年不翻负）
    print(f'\n=== 显著扩族候选（|独立IC|>0.015 且 2025 不崩）===')
    for row in df.itertuples():
        if abs(row.ortho_ic) > 0.015 and row.by_year['2025'] > -0.02 * np.sign(row.ortho_ic or 1):
            print(f'  独立IC {row.ortho_ic:+.4f} | {row.key}: {row.expression[:70]}')


if __name__ == '__main__':
    main()

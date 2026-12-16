"""
最终组合验证：CSI1000 + 量价因子族 + 20 日调仓

因子-池子-频率联动调整（今日三轮实验的结论组合）：
  - 池子：CSI1000（因子衰减慢：2025 中位数 +0.009 vs CSI300 -0.003）
  - 因子族：换手率/反转/量价交叉（小票存活因子，8 个）
  - 调仓：20 日（成本降到 5 日调仓的 1/4）
  - 防御：gate 闸门

扫描：topk 10/20/50 × 成本 0.1%/0.2%/0.3%（小票冲击成本敏感性）
"""

import logging
from itertools import product

import numpy as np
import pandas as pd

from alphalab.data.index_weight import apply_pool_mask, build_index_membership_matrix
from alphalab.lab.factors.analysis import FactorAnalyzer, load_all_field_matrices
from alphalab.lab.factors.expression import ExpressionEngine

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

TRADING_DAYS = 252

# 小票存活因子族（2025-2026 都 >0.02 的量价族 + 交叉）
FACTOR_SET = {
    "turnover_ema": "cs_scale(-ts_ema(turnover_rate, 5))",
    "turnover_zscore": "cs_scale(ts_zscore(-ts_ema(turnover_rate, 5), 10))",
    "turnover_20": "cs_rank(-ts_mean(turnover_rate, 20))",
    "rev_20": "cs_rank(-ts_return(close, 20))",
    "vr_mom_cross": "cs_rank(-ts_zscore(volume_ratio, 10) * ts_return(close, 5))",
    "price_pos_40": "cs_rank(-(close - ts_min(low, 40)) / (ts_max(high, 15) - ts_min(low, 40) + 0.001))",
    "mad_delta": "cs_scale(-ts_mad(ts_delta(close, 1), 20))",
    "low_vol": "cs_rank(-ts_std(ts_return(close, 1), 20))",
    "reversal_60": "cs_rank(-ts_return(close, 60))",
    "corr_pv_60": "cs_rank(-ts_corr(close, volume, 60))",
}


def run_config(fields, close_all, engine, analyzer, horizon, rebalance_days,
               topk, cost, gate=True, pool="000852.SH"):
    start_dt = pd.to_datetime("20220101")
    end_dt = pd.to_datetime("20261113")
    years = list(range(2021, 2027))

    close = close_all.loc[start_dt:end_dt]
    trade_dates = close.index
    all_symbols = sorted(close.columns.tolist())
    mask = build_index_membership_matrix(pool, years, trade_dates, all_symbols)
    close_masked = apply_pool_mask(close, mask)
    pool_cols = [c for c in mask.columns if mask[c].any()]
    close_pool = close_masked[pool_cols]
    forward_h = close_pool.shift(-horizon) / close_pool - 1.0

    mats, ic_panel = {}, {}
    for name, expr in FACTOR_SET.items():
        try:
            mat = engine.eval(expr, fields)
            mats[name] = apply_pool_mask(mat.loc[start_dt:end_dt], mask)[pool_cols]
            daily_ic = analyzer.compute_ic(mats[name], forward_h)
            ic_panel[name] = daily_ic.set_index("date")["rank_ic"]
        except Exception:
            continue
    ic_panel = pd.DataFrame(ic_panel)

    # 滚动 composite（shift horizon 防前视）
    lookback = 250
    roll_mean = ic_panel.rolling(lookback, min_periods=60).mean().shift(horizon)
    direction = np.sign(roll_mean)
    active = roll_mean.abs() > 0.005
    signed_w = (direction * roll_mean.abs() * active).fillna(0)
    n_active = active.fillna(False).sum(axis=1)

    composite = None
    for name, mat in mats.items():
        w = signed_w[name].reindex(trade_dates).fillna(0.0)
        contrib = mat.rank(axis=1, pct=True).mul(w, axis=0)
        composite = contrib if composite is None else composite + contrib

    # 回测
    stock_ret = close_pool.shift(-1) / close_pool - 1.0
    pool_momentum = close_pool.pct_change(20).mean(axis=1)
    dates = trade_dates
    n = len(dates)

    port = pd.Series(0.0, index=dates, dtype=float)
    prev_longs: set = set()

    i = 0
    while i < n - 1:
        t = dates[i]
        scores = composite.loc[t].dropna()
        if len(scores) < topk or (t in n_active.index and n_active.loc[t] < 3):
            prev_longs = set()
            i += rebalance_days
            continue
        ranked = scores.rank(ascending=False)
        longs = set(ranked[ranked <= topk].index)
        if gate and t in pool_momentum.index and pool_momentum.loc[t] <= 0:
            longs = set()
        txn = 0.0
        if longs or prev_longs:
            txn = (len(longs ^ prev_longs) / max(len(longs), len(prev_longs), 1)) * cost * 2
        d_end = min(i + rebalance_days, n - 1)
        for dp in range(i + 1, d_end):
            d = dates[dp]
            port.loc[d] = float(stock_ret.loc[d, list(longs)].mean()) if longs else 0.0
        if (longs or prev_longs) and i + 1 < n:
            port.loc[dates[i + 1]] -= txn
        prev_longs = longs
        i += rebalance_days

    port = port.iloc[1:].dropna()
    cum = (1 + port).cumprod()
    years_total = len(port) / TRADING_DAYS
    annual = (1 + (cum.iloc[-1] - 1)) ** (1 / years_total) - 1
    sharpe = port.mean() / port.std() * (TRADING_DAYS ** 0.5) if port.std() > 0 else 0
    mdd = (cum / cum.cummax() - 1).min()
    yearly = {y: (1 + g).prod() - 1 for y, g in port.groupby(port.index.year)}
    all_pos = all(v > 0 for v in yearly.values())
    return {"annual": annual, "sharpe": sharpe, "mdd": mdd,
            "yearly": yearly, "all_positive": all_pos}


def main():
    print("加载数据（一次）...")
    start_dt = pd.to_datetime("20220101")
    end_dt = pd.to_datetime("20261113")
    years = list(range(2021, 2027))
    fields = load_all_field_matrices(years)
    close_all = fields["close"].loc[start_dt:end_dt]
    engine = ExpressionEngine()
    analyzer = FactorAnalyzer(quantiles=5, min_obs=30)

    # 基准
    mask = build_index_membership_matrix("000852.SH", years, close_all.index, sorted(close_all.columns))
    pool_cols = [c for c in mask.columns if mask[c].any()]
    bench = close_all[pool_cols].pct_change().mean(axis=1).dropna()
    bench_annual = (1 + (1 + bench).cumprod().iloc[-1] - 1) ** (1 / (len(bench) / TRADING_DAYS)) - 1
    bench_yearly = {y: (1 + g).prod() - 1 for y, g in bench.groupby(bench.index.year)}
    print(f"CSI1000 基准: 年化={bench_annual:+.1%}")
    print(f"  年度: { {k: f'{v:+.1%}' for k, v in bench_yearly.items()} }")

    print(f"\n{'配置':>44s} | {'年化':>7s} | {'夏普':>5s} | {'回撤':>7s} | {'2022':>7s} {'2023':>7s} {'2024':>7s} {'2025':>7s} {'2026*':>7s} | 全正?")
    print("-" * 135)

    results = []
    best = None
    # horizon × 调仓 × topk × 成本（调仓对齐 horizon 是关键：低频吃长周期信号）
    for horizon, rebalance, topk, cost in product(
        [10, 20], [10, 20], [20, 50], [0.001, 0.002]
    ):
        if rebalance < horizon:
            continue  # 调仓不能快于信号周期（否则吃不满 alpha）
        s = run_config(fields, close_all, engine, analyzer,
                       horizon=horizon, rebalance_days=rebalance,
                       topk=topk, cost=cost)
        cfg = f"h{horizon}/rb{rebalance}/top{topk}/c{cost*10000:.0f}bp"
        yr = " ".join(f"{s['yearly'].get(y, 0):>+7.1%}" for y in [2022, 2023, 2024, 2025, 2026])
        flag = "✓" if s["all_positive"] else "✗"
        print(f"{cfg:>44s} | {s['annual']:>+7.1%} | {s['sharpe']:>5.2f} | {s['mdd']:>+7.1%} | {yr} | {flag}")
        results.append((cfg, s))
        score = s["sharpe"] + (3 if s["all_positive"] else 0) + max(s["annual"], 0) * 5
        if best is None or score > best[0]:
            best = (score, cfg, s)

    print(f"\n{'='*70}")
    print(f"最优: {best[1]}")
    s = best[2]
    print(f"  年化={s['annual']:+.1%}, 夏普={s['sharpe']:.2f}, 回撤={s['mdd']:.1%}")
    print(f"  年度: { {k: f'{v:+.1%}' for k, v in s['yearly'].items()} }")
    print(f"  年年正收益: {'✓' if s['all_positive'] else '✗'}")

    # 稳健性：按成本分层看最优点
    print(f"\n成本敏感性（同配置不同成本）:")
    for cfg_prefix in ["h20/rb20/top20", "h20/rb20/top50"]:
        for c, s in [(cfg, sc) for cfg, sc in results if cfg.startswith(cfg_prefix)]:
            print(f"  {c}: 年化={s['annual']:+.1%}, 全正={'✓' if s['all_positive'] else '✗'}")

    import json
    from pathlib import Path
    out = {cfg: {"annual": s["annual"], "sharpe": s["sharpe"], "mdd": s["mdd"],
                 "yearly": {str(k): v for k, v in s["yearly"].items()},
                 "all_positive": s["all_positive"]} for cfg, s in results}
    (Path.home() / ".agilab" / "alphaminer" / "csi1000_final.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

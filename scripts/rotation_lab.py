"""
风格轮动切换层：防御组 / 进攻组双池 + 翻转检测

核心设计：
  - 防御组（DEFENSIVE）：低波动/低换手/低估值/价格位置，2022-2024 的主力
  - 进攻组（OFFENSIVE）：高估值成长/动量/量价齐升，2025 的主力
  - 切换信号：两组各自滚动 120 日 IC（shift horizon 防前视），
    当日选滚动 IC 更强的一组（带 2 周确认延迟防抖动）
  - gate 闸门保留（市场层防御）

切换逻辑全部只用 T 及以前数据。
"""

import logging

import numpy as np
import pandas as pd

from alphalab.data.index_weight import apply_pool_mask, build_index_membership_matrix
from alphalab.lab.factors.analysis import FactorAnalyzer, load_all_field_matrices
from alphalab.lab.factors.expression import ExpressionEngine

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

TRADING_DAYS = 252

DEFENSIVE = {
    "turnover_ema": "cs_scale(-ts_ema(turnover_rate, 5))",
    "price_pos_40": "cs_rank(-(close - ts_min(low, 40)) / (ts_max(high, 15) - ts_min(low, 40) + 0.001))",
    "mad_delta": "cs_scale(-ts_mad(ts_delta(close, 1), 20))",
    "low_vol": "cs_rank(-ts_std(ts_return(close, 1), 20))",
    "low_pe": "cs_rank(-pe_ttm)",
    "pb_level": "cs_rank(-pb)",
    "turnover_20": "cs_rank(-ts_mean(turnover_rate, 20))",
}

OFFENSIVE = {
    "growth_np": "cs_rank(netprofit_yoy)",
    "mom_20": "cs_rank(ts_return(close, 20))",
    "corr_pv": "cs_rank(ts_corr(close, volume, 20))",
    "price_high_60": "cs_rank(close / ts_max(high, 60))",
}

ALL_FACTORS = {**DEFENSIVE, **OFFENSIVE}


def build_all():
    start_dt = pd.to_datetime("20220101")
    end_dt = pd.to_datetime("20261113")
    years = list(range(2021, 2027))
    horizon = 5

    fields = load_all_field_matrices(years)
    close = fields["close"].loc[start_dt:end_dt]
    trade_dates = close.index
    all_symbols = sorted(close.columns.tolist())
    mask = build_index_membership_matrix("000300.SH", years, trade_dates, all_symbols)
    close_masked = apply_pool_mask(close, mask)
    pool_cols = [c for c in mask.columns if mask[c].any()]
    forward_h = close_masked[pool_cols].shift(-horizon) / close_masked[pool_cols] - 1.0

    engine = ExpressionEngine()
    analyzer = FactorAnalyzer(quantiles=5, min_obs=30)

    mats, ic_panel = {}, {}
    for name, expr in ALL_FACTORS.items():
        try:
            mat = engine.eval(expr, fields)
            mats[name] = apply_pool_mask(mat.loc[start_dt:end_dt], mask)[pool_cols]
            daily_ic = analyzer.compute_ic(mats[name], forward_h)
            ic_panel[name] = daily_ic.set_index("date")["rank_ic"]
        except Exception:
            continue
    ic_panel = pd.DataFrame(ic_panel)

    def group_composite(factor_names, lookback=120, shift=5):
        """一组因子的滚动 composite（组内滚动 IC 均值加权，方向并入）"""
        sub_ic = ic_panel[factor_names]
        roll_mean = sub_ic.rolling(lookback, min_periods=40).mean().shift(shift)
        direction = np.sign(roll_mean)
        active = roll_mean.abs() > 0.004
        signed_w = (direction * roll_mean.abs() * active).fillna(0)

        comp = None
        for name in factor_names:
            if name not in mats:
                continue
            w = signed_w[name].reindex(trade_dates).fillna(0.0)
            contrib = mats[name].rank(axis=1, pct=True).mul(w, axis=0)
            comp = contrib if comp is None else comp + contrib
        return comp, roll_mean

    def_comp, def_roll = group_composite(list(DEFENSIVE.keys()))
    off_comp, off_roll = group_composite(list(OFFENSIVE.keys()))

    # 组强度：用组内最强因子（max），而非平均——
    # 进攻组只有 1-2 个强因子时，均值会稀释掉切换信号
    def_strength = def_roll.max(axis=1)   # 防御组最强因子滚动IC
    off_strength = off_roll.max(axis=1)   # 进攻组最强因子滚动IC

    return {
        "mats": mats, "trade_dates": trade_dates,
        "def_comp": def_comp, "off_comp": off_comp,
        "def_strength": def_strength, "off_strength": off_strength,
        "close_pool": close_masked[pool_cols],
        "close_all_pool": close[pool_cols],
    }


def vector_backtest(data, topk=20, gate=True, cost=0.001,
                    rebalance_days=5, confirm_days=10):
    """
    双组切换回测：
    - 信号日 T：比较两组滚动 IC 强度（T-h 已知信息）
    - 确认机制：切换信号需持续 confirm_days 天才执行（防抖动）
    - 执行 T+1 收盘，持有 rebalance_days 日
    """
    dates = data["trade_dates"]
    n = len(dates)
    close_pool = data["close_pool"]
    close_all_pool = data["close_all_pool"]
    stock_ret = close_pool.shift(-1) / close_pool - 1.0
    pool_momentum = close_all_pool.pct_change(20).mean(axis=1)

    def_s = data["def_strength"]
    off_s = data["off_strength"]

    # 原始切换信号：进攻组最强因子 IC > 防御组最强因子 IC
    raw_switch = (off_s > def_s)
    # 确认机制：信号需连续 confirm_days 天一致（rolling min = 窗口全真）
    confirmed = raw_switch.rolling(confirm_days, min_periods=confirm_days).min().fillna(0).astype(bool)
    # 信号滞后 1 天执行
    use_offensive = confirmed.shift(1).fillna(False)

    # 每日 composite：进攻日用进攻组，防御日用防御组
    port = pd.Series(0.0, index=dates, dtype=float)
    prev_longs: set = set()

    i = 0
    while i < n - 1:
        t = dates[i]
        is_off = bool(use_offensive.loc[t]) if t in use_offensive.index else False
        comp = data["off_comp"] if is_off else data["def_comp"]

        scores = comp.loc[t].dropna() if comp is not None else pd.Series(dtype=float)
        if len(scores) < topk:
            prev_longs = set()
            i += rebalance_days
            continue

        ranked = scores.rank(ascending=False)
        longs = set(ranked[ranked <= topk].index)

        # gate 闸门（市场层防御，与组切换独立）
        if gate and t in pool_momentum.index and pool_momentum.loc[t] <= 0:
            longs = set()

        txn = 0.0
        if longs or prev_longs:
            n_long = max(len(longs), len(prev_longs), 1)
            txn = (len(longs ^ prev_longs) / n_long) * cost * 2

        d_end = min(i + rebalance_days, n - 1)
        for dp in range(i + 1, d_end):
            d = dates[dp]
            r = float(stock_ret.loc[d, list(longs)].mean()) if longs else 0.0
            port.loc[d] = r
        if (longs or prev_longs) and i + 1 < n:
            port.loc[dates[i + 1]] -= txn

        prev_longs = longs
        i += rebalance_days

    return port.iloc[1:], use_offensive


def stats(port_ret):
    port_ret = port_ret.dropna()
    cum = (1 + port_ret).cumprod()
    years_total = len(port_ret) / TRADING_DAYS
    total = cum.iloc[-1] - 1
    annual = (1 + total) ** (1 / years_total) - 1
    sharpe = port_ret.mean() / port_ret.std() * (TRADING_DAYS ** 0.5) if port_ret.std() > 0 else 0
    mdd = (cum / cum.cummax() - 1).min()
    yearly = {y: (1 + g).prod() - 1 for y, g in port_ret.groupby(port_ret.index.year)}
    all_pos = all(v > 0 for v in yearly.values())
    return {"annual": annual, "sharpe": sharpe, "mdd": mdd,
            "yearly": yearly, "all_positive": all_pos}


def main():
    print("构建双组因子...")
    data = build_all()
    print(f"数据就绪: {len(data['trade_dates'])} 交易日")

    # 诊断：切换信号时间线
    def_s, off_s = data["def_strength"], data["off_strength"]
    print("\n两组滚动120日IC强度（分年，已 shift5 防前视）:")
    for year in range(2022, 2027):
        d = def_s[def_s.index.year == year].mean()
        o = off_s[off_s.index.year == year].mean()
        print(f"  {year}: 防御组 {d:+.4f} vs 进攻组 {o:+.4f} → {'进攻' if o > d else '防御'}占优")

    # 扫描配置
    print(f"\n{'配置':>46s} | {'年化':>7s} | {'夏普':>5s} | {'回撤':>7s} | {'2022':>7s} {'2023':>7s} {'2024':>7s} {'2025':>7s} {'2026*':>7s} | 全正?")
    print("-" * 135)

    best = None
    for gate, confirm, topk in [(True, 10, 20), (True, 10, 10), (True, 5, 20),
                                 (True, 15, 20), (False, 10, 20)]:
        ret, use_off = vector_backtest(
            data, topk=topk, gate=gate, cost=0.001,
            rebalance_days=5, confirm_days=confirm,
        )
        s = stats(ret)
        cfg = f"top{topk}{'/gate' if gate else ''}/confirm{confirm}d"
        yr = " ".join(f"{s['yearly'].get(y, 0):>+7.1%}" for y in [2022, 2023, 2024, 2025, 2026])
        flag = "✓" if s["all_positive"] else "✗"
        print(f"{cfg:>46s} | {s['annual']:>+7.1%} | {s['sharpe']:>5.2f} | {s['mdd']:>+7.1%} | {yr} | {flag}")
        score = s["sharpe"] + (3 if s["all_positive"] else 0) + max(s["annual"], 0) * 5
        if best is None or score > best[0]:
            best = (score, cfg, s, ret, use_off)

    print(f"\n{'='*70}")
    print(f"最优: {best[1]}")
    s = best[2]
    print(f"  年化={s['annual']:+.1%}, 夏普={s['sharpe']:.2f}, 回撤={s['mdd']:.1%}")
    print(f"  年度: { {k: f'{v:+.1%}' for k, v in s['yearly'].items()} }")
    print(f"  年年正收益: {'✓' if s['all_positive'] else '✗'}")

    # 进攻期占比诊断
    use_off = best[4]
    print(f"\n进攻组启用时间占比（分年）:")
    print(use_off.groupby(use_off.index.year).mean().round(2).to_string())

    # 保存净值曲线
    from pathlib import Path
    cum = (1 + best[3]).cumprod()
    cum.to_frame("equity").to_csv(Path.home() / ".agilab" / "alphaminer" / "rotation_equity.csv")


if __name__ == "__main__":
    main()

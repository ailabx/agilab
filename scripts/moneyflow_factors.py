"""
资金流因子验证：大单/超大单资金流的 alpha 检验

因子（基于 moneyflow 金额字段，单位万元）：
  lg_net_inflow    大单净流入率 = (buy_lg - sell_lg) / 成交额
  elg_net_inflow   超大单净流入率
  sm_net_inflow    小单净流入率（反向：散户接盘）
  smart_money      聪明钱 = (elg+lg净流入 - sm净流入) / 成交额
  lg_net_ma20      大单净流入 20 日均值（平滑）
  lg_net_zscore20  大单净流入 20 日 zscore（标准化异动）

验证：CSI300 / CSI1000 两池，分年度 IC + 诚实回测 + 与价量池相关性
"""

import logging

import numpy as np
import pandas as pd

from alphalab.data.index_weight import apply_pool_mask, build_index_membership_matrix
from alphalab.data.moneyflow import MoneyflowDownloader
from alphalab.lab.factors.analysis import FactorAnalyzer, load_all_field_matrices
from alphalab.lab.factors.expression import ExpressionEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

TRADING_DAYS = 252


def build_moneyflow_fields(start="20220101", end="20261113"):
    """把 moneyflow 长表转成 date×symbol 矩阵字段，供 ExpressionEngine 使用"""
    dl = MoneyflowDownloader()
    mf = dl.load_range(start, end)
    if mf.empty:
        raise ValueError("moneyflow 数据为空，请先下载")

    logger.info(f"moneyflow 数据: {len(mf)} 条, {mf['trade_date'].min()} ~ {mf['trade_date'].max()}")
    mf["trade_date"] = pd.to_datetime(mf["trade_date"], format="%Y%m%d")

    def to_matrix(col):
        d = mf[["symbol", "trade_date", col]].dropna()
        return d.pivot(index="trade_date", columns="symbol", values=col)

    fields = {col: to_matrix(col) for col in
              ["buy_lg_amount", "sell_lg_amount", "buy_elg_amount", "sell_elg_amount",
               "buy_sm_amount", "sell_sm_amount", "net_mf_amount"]}
    return fields


def main():
    print("加载数据...")
    start, end = "20220101", "20261113"
    start_dt, end_dt = pd.to_datetime(start), pd.to_datetime(end)

    # 行情字段（close/amount 用于成交额和收益）
    price_fields = load_all_field_matrices(list(range(2021, 2027)))
    close_all = price_fields["close"].loc[start_dt:end_dt]
    amount_all = price_fields["amount"].loc[start_dt:end_dt]

    # 资金流字段
    mf_fields = build_moneyflow_fields(start, end)
    # 对齐日期
    for k in mf_fields:
        mf_fields[k] = mf_fields[k].reindex(close_all.index).reindex(columns=close_all.columns)

    # 构造资金流因子矩阵
    buy_lg = mf_fields["buy_lg_amount"]
    sell_lg = mf_fields["sell_lg_amount"]
    buy_elg = mf_fields["buy_elg_amount"]
    sell_elg = mf_fields["sell_elg_amount"]
    buy_sm = mf_fields["buy_sm_amount"]
    sell_sm = mf_fields["sell_sm_amount"]
    amount = amount_all  # 万元单位与 moneyflow 一致（tushare daily amount 单位千元，需校验）

    # 因子矩阵（单位万元/万元 = 无量纲比率）
    mf_factors = {
        # 大单净流入率
        "lg_net_inflow": (buy_lg - sell_lg) / amount.replace(0, np.nan),
        # 超大单净流入率
        "elg_net_inflow": (buy_elg - sell_elg) / amount.replace(0, np.nan),
        # 小单净流入率（预期反向）
        "sm_net_inflow": (buy_sm - sell_sm) / amount.replace(0, np.nan),
        # 聪明钱（大+超大单净流入，减去小单净流入）
        "smart_money": (buy_lg - sell_lg + buy_elg - sell_elg - (buy_sm - sell_sm)) / amount.replace(0, np.nan),
        # 大单净流入 20 日均值
        "lg_net_ma20": ((buy_lg - sell_lg) / amount.replace(0, np.nan)).rolling(20, min_periods=5).mean(),
        # 大单净流入 20 日 zscore
        "lg_net_z20": None,  # 下面算
    }

    # zscore 因子手动算
    ratio = (buy_lg - sell_lg) / amount.replace(0, np.nan)
    r_mean = ratio.rolling(20, min_periods=5).mean()
    r_std = ratio.rolling(20, min_periods=5).std()
    mf_factors["lg_net_z20"] = (ratio - r_mean) / r_std.replace(0, np.nan)

    engine = ExpressionEngine()
    analyzer = FactorAnalyzer(quantiles=5, min_obs=30)

    # 价量池相关性基准（现有最强因子）
    price_pool_expr = {
        "turnover_ema": "cs_scale(-ts_ema(turnover_rate, 5))",
        "rev_20": "cs_rank(-ts_return(close, 20))",
        "low_pe": "cs_rank(-pe_ttm)",
    }

    years = list(range(2021, 2027))
    all_symbols = sorted(close_all.columns.tolist())

    for pool_code, pool_name in [("000300.SH", "CSI300"), ("000852.SH", "CSI1000")]:
        print(f"\n{'='*70}")
        print(f"POOL = {pool_name}")
        print(f"{'='*70}")

        mask = build_index_membership_matrix(pool_code, years, close_all.index, all_symbols)
        pool_cols = [c for c in mask.columns if mask[c].any()]
        close_pool = apply_pool_mask(close_all, mask)[pool_cols]
        fwd5 = close_pool.shift(-5) / close_pool - 1.0

        # 价量池基准矩阵（算相关性）
        price_mats = {}
        for name, expr in price_pool_expr.items():
            m = engine.eval(expr, price_fields)
            price_mats[name] = apply_pool_mask(m.loc[start_dt:end_dt], mask)[pool_cols]

        print(f"\n{'因子':>16s} | {'2022':>7s} {'2023':>7s} {'2024':>7s} {'2025':>7s} {'2026':>7s} | {'与价量相关':>9s} | 5年IC")
        print("-" * 90)

        for name, mat in mf_factors.items():
            mat = apply_pool_mask(mat, mask)[pool_cols]
            if mat.notna().sum().sum() < 1000:
                print(f"{name:>16s} | 数据不足")
                continue

            daily_ic = analyzer.compute_ic(mat, fwd5)
            ic_series = daily_ic.set_index("date")["rank_ic"]
            by_year = {y: ic_series[ic_series.index.year == y].mean() for y in range(2022, 2027)}
            ic_all = ic_series.mean()

            # 与价量池最大相关性（采样 200 日截面 Spearman）
            max_corr = 0.0
            n_dates = len(mat.index)
            sample_idx = np.linspace(0, n_dates - 1, min(200, n_dates)).astype(int)
            mat_s = mat.iloc[sample_idx]
            for pname, pmat in price_mats.items():
                pm_s = pmat.iloc[sample_idx]
                common = mat_s.index.intersection(pm_s.index)
                cols = mat_s.columns.intersection(pm_s.columns)
                if len(common) < 50:
                    continue
                a = mat_s.loc[common, cols].rank(axis=1, pct=True)
                b = pm_s.loc[common, cols].rank(axis=1, pct=True)
                a_c = a.sub(a.mean(axis=1), axis=0)
                b_c = b.sub(b.mean(axis=1), axis=0)
                cov = (a_c * b_c).sum(axis=1)
                as_ = (a_c ** 2).sum(axis=1).pow(0.5)
                bs_ = (b_c ** 2).sum(axis=1).pow(0.5)
                corr = (cov / (as_ * bs_).replace(0, np.nan)).mean()
                if not np.isnan(corr) and abs(corr) > abs(max_corr):
                    max_corr = abs(float(corr))

            yr = " ".join(f"{by_year[y]:>+7.4f}" for y in range(2022, 2027))
            print(f"{name:>16s} | {yr} | {max_corr:>9.3f} | {ic_all:+.4f}")

    # 诚实回测：最优资金流因子单独跑（CSI300 top20/gate）
    print(f"\n{'='*70}")
    print("诚实回测：资金流因子（滚动IC权重 + 动态方向 + top20 + gate）")
    print(f"{'='*70}")

    for pool_code, pool_name in [("000300.SH", "CSI300"), ("000852.SH", "CSI1000")]:
        mask = build_index_membership_matrix(pool_code, years, close_all.index, all_symbols)
        pool_cols = [c for c in mask.columns if mask[c].any()]
        close_pool = apply_pool_mask(close_all, mask)[pool_cols]
        fwd5 = close_pool.shift(-5) / close_pool - 1.0

        # 资金流因子的滚动 composite
        ic_panel = {}
        mf_mats = {}
        for name, mat in mf_factors.items():
            m = apply_pool_mask(mat, mask)[pool_cols]
            if m.notna().sum().sum() < 1000:
                continue
            mf_mats[name] = m
            daily_ic = analyzer.compute_ic(m, fwd5)
            ic_panel[name] = daily_ic.set_index("date")["rank_ic"]
        ic_panel = pd.DataFrame(ic_panel)

        roll_mean = ic_panel.rolling(250, min_periods=60).mean().shift(5)
        direction = np.sign(roll_mean)
        active = roll_mean.abs() > 0.005
        signed_w = (direction * roll_mean.abs() * active).fillna(0)
        n_active = active.fillna(False).sum(axis=1)

        composite = None
        for name, mat in mf_mats.items():
            w = signed_w[name].reindex(close_all.index).fillna(0.0)
            contrib = mat.rank(axis=1, pct=True).mul(w, axis=0)
            composite = contrib if composite is None else composite + contrib

        # 回测
        stock_ret = close_pool.shift(-1) / close_pool - 1.0
        pool_mom = close_pool.pct_change(20).mean(axis=1)
        dates = close_pool.index
        n = len(dates)
        port = pd.Series(0.0, index=dates)
        prev = set()
        i = 0
        while i < n - 1:
            t = dates[i]
            scores = composite.loc[t].dropna()
            if len(scores) < 20 or (t in n_active.index and n_active.loc[t] < 2):
                prev = set()
                i += 5
                continue
            ranked = scores.rank(ascending=False)
            longs = set(ranked[ranked <= 20].index)
            if t in pool_mom.index and pool_mom.loc[t] <= 0:
                longs = set()
            txn = (len(longs ^ prev) / max(len(longs), len(prev), 1)) * 0.001 * 2 if (longs or prev) else 0
            d_end = min(i + 5, n - 1)
            for dp in range(i + 1, d_end):
                d = dates[dp]
                port.loc[d] = float(stock_ret.loc[d, list(longs)].mean()) if longs else 0.0
            if (longs or prev) and i + 1 < n:
                port.loc[dates[i + 1]] -= txn
            prev = longs
            i += 5

        port = port.iloc[1:].dropna()
        cum = (1 + port).cumprod()
        annual = cum.iloc[-1] ** (252 / len(port)) - 1
        sharpe = port.mean() / port.std() * 252 ** 0.5 if port.std() > 0 else 0
        mdd = (cum / cum.cummax() - 1).min()
        yearly = {y: (1 + g).prod() - 1 for y, g in port.groupby(port.index.year)}
        yr = " ".join(f"{yearly.get(y, 0):>+7.1%}" for y in range(2022, 2027))
        allpos = all(v > 0 for v in yearly.values())
        print(f"\n{pool_name}: 年化={annual:+.1%}, 夏普={sharpe:.2f}, 回撤={mdd:.1%}")
        print(f"  年度: {yr} | 全正: {'✓' if allpos else '✗'}")


if __name__ == "__main__":
    main()

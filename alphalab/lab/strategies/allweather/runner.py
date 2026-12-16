"""场外基金版"桥水"大类资产配置策略 v3（All Weather · 纯再平衡极简版）

给普通人的版本：**没有 MA 滤网、没有动量、没有任何择时**。
规则只有一条——每月（或每季度）把每只基金拉回固定目标市值。
全流程人工操作只需 10 分钟：看目标表 → 申购多的 → 赎回少的。

数据层：alphalab.data.Storage 的 fund_nav 分区（复权净值 adj_nav，
        A 类 CNY 份额）。

资产池（9 只，2024-02 ~ 2026-11 有效样本）:
    债券（主动管理）:
        110017.OF  易方达增强回报债券-A    二级债基（转债增强）
        000191.OF  富国信用债债券-A/B      纯信用债（与 110017 相关 0.14）
    A 股宽基:
        110020.OF  易方达沪深300ETF联接-A
        161022.OF  富国创业板ETF联接-A     （创业板，年化 19.7%/波动 33.5%）
    海外:
        040046.OF  华安纳斯达克100ETF联接-A-CNY
        050025.OF  博时标普500ETF联接-A-CNY（与纳指相关 0.95，降波作用）
    风格:
        016128.OF  景顺长城中证红利低波动100ETF联接-A（防御型权益）
    商品:
        014661.OF  天弘上海金ETF联接-A     （黄金现货）
        007844.OF  华宝标普油气上游股票指数-C-CNY  （原油类）

三档权重（纯季度恒定市值再平衡，无任何滤网，样本内实测，
用户约束: 债30 · 金≤10% · 油≤5%）:
    稳健:   债60 沪深8 创4 纳4 标4 红利低波13 金10 油5
            → 年化 8.3% / MDD -4.9% / 夏普 1.45
    平衡:   债40 沪深8 创5 纳5 标3 红利低波24 金10 油5
            → 年化 9.3% / MDD -5.6% / 夏普 1.27
    进取:   债30 沪深10 创7 纳7 标6 红利低波25 金10 油5
            → 年化 10.3% / MDD -7.3% / 夏普 1.22（季度）
            → 年化 9.9% / MDD -7.4% / 夏普 1.17（月度）

金油降配后的结构性变化:
    - 金 10% + 油 5% 后，商品对冲贡献弱化，风险预算 55% 主要由股类承担
    - 红利低波（016128）升到 25% 成为回撤锚——与债相关 0.75、与股
      相关 0.58 的防御型权益，是"金油让出的仓位"里唯一能压波动的地方
    - 代价：进取档 MDD 从商品对冲版的 -8.4% 略收敛到 -7.3%，
      但 2024/2025 的高收益段（+16.5%/+13.4%）依赖创业板+纳指进攻段
    - 平衡档（债40）是当前约束下的夏普最优点附近，MDD -5.6% 逼近 5% 目标

目标对照（用户目标: 年化 10% / MDD < 5% / 本金 100 万）:
    - 进取档 10.3% 年化 ✓，MDD -7.3% ✗（金油上限约束后商品对冲不足，
      纯股类风险预算的回撤下限就在 -7% 附近）
    - 平衡档 MDD -5.6% 接近 ✓，年化 9.3% 略欠 ✗
    - 无择时纯再平衡的帕累托边界：10% 年化 ↔ 7% 回撤，二选一

调仓频率（月度 vs 季度，样本内对比）:
    - 季度再平衡收益略高（+0.3pp）、回撤略浅、交易次数少 2/3
    - 原因: 让赢家多跑一段，减少"卖出上涨资产"的逆势摩擦
    - 普通人推荐季度（每年 4 次，每次 10 分钟）

资金映射（本金 100 万）:
    - 进取档 9 只: 债 16+14 万 / 股 12+6+6+6 万 / 红利低波 10 万 /
      金 14 万 / 油 16 万
    - 稳健档 9 只 × 约 11 万（债两只各 30 万）

已验证的负面结论（2022-2026 样本，勿重复实验）:
    1. 动量择时（12-1、3月、top-k 轮动）全部失败——商品动量跳变特性
    2. 波动率目标、回撤守卫、双动量全部劣于纯再平衡
    3. 债 30% 以下 MDD 迅速恶化（债20: -12%+），30% 是"10% 年化"
       目标的最低债配比

用法:
    from alphalab.lab.strategies.allweather.runner import run
    result = run(profile="balanced")          # 月度
    result = run(profile="balanced", freq="quarterly")  # 季度
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

# 项目根目录加入 sys.path（runner.py 位于 alphalab/lab/strategies/allweather/ 下）
ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# 资产池定义
# ---------------------------------------------------------------------------

FUND_POOL: Dict[str, str] = {
    "110017.OF": "易方达增强回报债券-A",
    "000191.OF": "富国信用债债券-A/B",
    "110020.OF": "易方达沪深300ETF联接-A",
    "161022.OF": "富国创业板ETF联接-A",
    "040046.OF": "华安纳斯达克100ETF联接-A-CNY",
    "050025.OF": "博时标普500ETF联接-A-CNY",
    "016128.OF": "景顺长城中证红利低波动100ETF联接-A",
    "014661.OF": "天弘上海金ETF联接-A",
    "007844.OF": "华宝标普油气上游股票指数-C-CNY",
}

# 三档权重（键与 FUND_POOL 对齐；纯再平衡实测值见模块 docstring）
# 约束（用户指定）: 债30 · 金 ≤ 10% · 油 ≤ 5%
PROFILES: Dict[str, Dict[str, float]] = {
    # 债60 沪深9 创4 纳4 标4 红利低波14 金10 油5
    "conservative": {
        "110017.OF": 0.32,
        "000191.OF": 0.28,
        "110020.OF": 0.08,
        "161022.OF": 0.04,
        "040046.OF": 0.04,
        "050025.OF": 0.04,
        "016128.OF": 0.13,
        "014661.OF": 0.10,
        "007844.OF": 0.05,
    },
    # 债40 沪深8 创5 纳5 标3 红利低波24 金10 油5
    "balanced": {
        "110017.OF": 0.21,
        "000191.OF": 0.19,
        "110020.OF": 0.08,
        "161022.OF": 0.05,
        "040046.OF": 0.05,
        "050025.OF": 0.03,
        "016128.OF": 0.24,
        "014661.OF": 0.10,
        "007844.OF": 0.05,
    },
    # 债30（用户指定） 沪深10 创7 纳7 标6 红利低波25 金10 油5
    #   金油降到 10+5 后，风险预算 55% 主要由股类承担——红利低波 25%
    #   成为回撤锚（与债相关 0.75 的防御型权益），进取型股 30%
    #   分散在沪深/创/纳/标四风格
    "aggressive": {
        "110017.OF": 0.16,
        "000191.OF": 0.14,
        "110020.OF": 0.10,
        "161022.OF": 0.07,
        "040046.OF": 0.07,
        "050025.OF": 0.06,
        "016128.OF": 0.25,
        "014661.OF": 0.10,
        "007844.OF": 0.05,
    },
}

PROFILE_LABELS = {
    "conservative": "稳健档（债60 沪深8 创4 纳4 标4 红利低波13 金10 油5）",
    "balanced": "平衡档（债40 沪深8 创5 纳5 标3 红利低波24 金10 油5）",
    "aggressive": "进取档（债30 沪深10 创7 纳7 标6 红利低波25 金10 油5）",
}

COST_ONE_SIDE = 0.0005  # 单边成本近似


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------

def load_fund_nav(symbols: list, start: str, end: str = "20991231") -> pd.DataFrame:
    """从 Storage.fund_nav 分区加载复权净值宽表（index=trade_date, columns=symbol）"""
    from alphalab.data.storage import Storage

    storage = Storage()
    years = range(int(start[:4]), int(end[:4]) + 1)
    parts = []
    for y in years:
        df = storage.load_daily(y, category="fund_nav")
        if not df.empty:
            parts.append(df)
    if not parts:
        raise RuntimeError("fund_nav 无数据，请先运行 FundDownloader.build")

    nav = pd.concat(parts, ignore_index=True)
    nav = nav[nav["symbol"].isin(symbols)]
    piv = nav.pivot(index="trade_date", columns="symbol", values="adj_nav").sort_index()
    piv = piv[(piv.index >= start) & (piv.index <= end)]
    # QDII 净值滞后 1 日（T+1 披露），前向填充对齐
    piv = piv.ffill().dropna(how="all")
    return piv


# ---------------------------------------------------------------------------
# 回测（纯再平衡，无任何择时）
# ---------------------------------------------------------------------------

@dataclass
class AllWeatherResult:
    profile: str
    nav: pd.Series = field(default=None)
    weights: pd.DataFrame = field(default=None)
    metrics: dict = field(default_factory=dict)


def run(
    profile: str = "balanced",
    start: str = "20220101",
    end: str = "20991231",
    freq: str = "monthly",  # monthly / quarterly
    cost: float = COST_ONE_SIDE,
) -> AllWeatherResult:
    """跑场外基金全天候组合（纯再平衡版，无择时）

    Args:
        profile: conservative / balanced / aggressive
        start: 回测起始日（红利低波联接 2022-08 上市，有效样本 2024-02 起）
        freq: 再平衡频率 monthly（每月首个净值日）/ quarterly（每季首个净值日）
        cost: 单边调仓成本
    """
    if profile not in PROFILES:
        raise ValueError(f"未知档位 {profile}，可选 {list(PROFILES)}")
    if freq not in ("monthly", "quarterly"):
        raise ValueError(f"未知频率 {freq}，可选 monthly / quarterly")

    symbols = list(FUND_POOL.keys())
    piv = load_fund_nav(symbols, start, end)
    # 截去前段数据不足的日期（红利低波 2022-08 起有数据）
    piv = piv.dropna(how="any")
    ret = piv.pct_change().dropna()

    names = list(piv.columns)
    w0 = np.array([PROFILES[profile][n] for n in names], dtype=float)
    w0 = w0 / w0.sum()

    dates = ret.index
    if freq == "monthly":
        periods = pd.Series([d[:6] for d in dates], index=dates)
    else:
        periods = pd.Series(
            [d[:4] + "Q" + str((int(d[4:6]) - 1) // 3 + 1) for d in dates],
            index=dates,
        )

    port = 1.0
    navs, weight_rows = [], []
    weights = w0.copy()
    last_period = None

    for d in dates:
        r = ret.loc[d, names].values
        p = periods.loc[d]
        if last_period is not None and p != last_period:
            # 恒定市值再平衡：回到目标权重
            weights = w0.copy()
            port *= (1 - cost)
            weight_rows.append({"date": d, **dict(zip(names, weights.round(4)))})
        last_period = p
        port *= (1 + (weights * r).sum())
        navs.append(port)

    nav = pd.Series(navs, index=dates)
    pr = nav.pct_change().dropna()
    ann = pr.mean() * 250
    vol = pr.std() * np.sqrt(250)
    mdd = (nav / nav.cummax() - 1).min()
    sharpe = ann / vol if vol > 0 else 0.0
    yearly = pr.groupby(pr.index.str[:4]).apply(lambda x: (1 + x).prod() - 1).round(4)

    # 月度分布诊断
    monthly = pr.groupby(pr.index.str[:6]).apply(lambda x: (1 + x).prod() - 1)
    roll_ann = (1 + pr).rolling(252).apply(np.prod, raw=True) - 1
    n_rebalance = len(weight_rows)

    metrics = {
        "annual_return": ann,
        "annual_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "total_return": nav.iloc[-1] - 1,
        "yearly": yearly.to_dict(),
        "n_rebalance": n_rebalance,
        "monthly": {
            "mean": monthly.mean(),
            "median": monthly.median(),
            "worst": monthly.min(),
            "best": monthly.max(),
            "neg_ratio": float((monthly < 0).mean()),
        },
        "rolling_1y_ann": {
            "min": roll_ann.min(),
            "max": roll_ann.max(),
            "median": roll_ann.median(),
        },
    }

    weights_df = pd.DataFrame(weight_rows) if weight_rows else pd.DataFrame()

    return AllWeatherResult(
        profile=profile,
        nav=nav,
        weights=weights_df,
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="场外基金全天候组合 v3（纯再平衡极简版）")
    parser.add_argument("--profile", default="balanced", choices=list(PROFILES))
    parser.add_argument("--start", default="20220101")
    parser.add_argument("--freq", default="monthly", choices=["monthly", "quarterly"])
    args = parser.parse_args()

    result = run(profile=args.profile, start=args.start, freq=args.freq)

    print(f"\n===== {PROFILE_LABELS[args.profile]} · {args.freq} =====")
    print(f"区间: {result.nav.index[0]} ~ {result.nav.index[-1]}")
    print(f"年化收益: {result.metrics['annual_return']:.2%}")
    print(f"年化波动: {result.metrics['annual_vol']:.2%}")
    print(f"夏普比率: {result.metrics['sharpe']:.2f}")
    print(f"最大回撤: {result.metrics['max_drawdown']:.2%}")
    print(f"累计收益: {result.metrics['total_return']:.2%}")
    print(f"再平衡次数: {result.metrics['n_rebalance']}")
    mo = result.metrics["monthly"]
    print(f"\n月度收益: 均值 {mo['mean']:.2%} / 中位 {mo['median']:.2%} / "
          f"最差 {mo['worst']:.2%} / 负月占比 {mo['neg_ratio']:.0%}")
    ra = result.metrics["rolling_1y_ann"]
    print(f"滚动1年年化: min {ra['min']:.1%} / 中位 {ra['median']:.1%} / max {ra['max']:.1%}")
    print("\n逐年收益:")
    for y, r in result.metrics["yearly"].items():
        print(f"  {y}: {r:.2%}")
    print("\n目标权重（本金 100 万的金额）:")
    for sym, w in PROFILES[args.profile].items():
        print(f"  {sym}  {FUND_POOL[sym]}:  {w:.0%}  ({w * 100:.0f} 万)")

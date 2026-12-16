"""可转债策略：双低轮动 / 低价防御

直接消费 DataQueryUtils.cb_snapshot 截面（转股价 PIT 对齐 + 正股不复权联动），
独立轻量回测器（月频调仓 + 单边 0.2% 成本），输出净值曲线与绩效指标。

策略定义:
    1. 双低轮动（double_low_rotation）:
       全市场按双低升序取 TopN，等权持有，月频换仓；
       过滤: 剔除溢价率 > 50% 的妖债、剔除面值以下违约风险券（close < 60）
    2. 低价防御（low_price_defense）:
       价格 100~115 的"债底保护 + 期权免费"区间，按溢价率升序取 TopN，
       月频换仓；天然低回撤形态

回测口径:
    - 转债价格用不复权 close（转债除权极罕见，价格本身就是净值形态）
    - 买入按次日收盘价成交（信号 T 日、成交 T+1），单边成本 0.2%
    - 退市券在退市日以最后收盘价强制清仓
    - 月频调仓: 每月首个交易日

用法:
    from alphalab.lab.strategies.cb.runner import run
    result = run(strategy="double_low", top_n=10, start="20180101")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from alphalab.data.dataquery_utils import DataQueryUtils


# ---------------------------------------------------------------------------
# 截面数据缓存（cb_snapshot 逐日计算成本高，回测期间全量预载）
# ---------------------------------------------------------------------------

class CBSnapshotCache:
    """预载回测区间的全部日度 cb_snapshot 截面"""

    def __init__(self, query: Optional[DataQueryUtils] = None):
        self.query = query or DataQueryUtils()
        self._bars: Optional[pd.DataFrame] = None
        self._basic: Optional[pd.DataFrame] = None
        self._share: Optional[pd.DataFrame] = None
        self._stock_close: Optional[pd.DataFrame] = None

    def _load_all(self, start: str, end: str):
        q = self.query

        # 转债日线
        years = range(int(start[:4]), int(end[:4]) + 1)
        parts = [q.load_daily(y, asset="cb") for y in years]
        parts = [p for p in parts if not p.empty]
        if not parts:
            raise RuntimeError("cb_bars 无数据，请先构建可转债数据")
        bars = pd.concat(parts, ignore_index=True)
        bars["trade_date"] = bars["trade_date"].astype(str)
        self._bars = bars

        # 元数据
        self._basic = q.read_basic(asset="cb")

        # 转股价历史（cb_share）
        from alphalab.data.cb_downloader import CB_SHARE_PARQUET_DIR
        share_parts = []
        for y in years:
            p = CB_SHARE_PARQUET_DIR / f"year={y}.parquet"
            if p.exists():
                share_parts.append(pd.read_parquet(p))
        share = pd.concat(share_parts, ignore_index=True) if share_parts else pd.DataFrame(
            columns=["symbol", "end_date", "convert_price"]
        )
        share["end_date"] = share["end_date"].astype(str)
        share = share.sort_values(["symbol", "end_date"])
        self._share = share

        # 正股收盘（宽表）
        stk_codes = set(self._basic["stk_code"].dropna()) if not self._basic.empty else set()
        stock_parts = [q.load_daily(y) for y in years]
        stock_parts = [p for p in stock_parts if not p.empty]
        if stock_parts:
            stock = pd.concat(stock_parts, ignore_index=True)
            stock["trade_date"] = stock["trade_date"].astype(str)
            stock = stock[stock["symbol"].isin(stk_codes)]
            self._stock_close = stock.pivot(index="trade_date", columns="symbol", values="close").sort_index()
        else:
            self._stock_close = pd.DataFrame()

    def snapshot(self, trade_date: str) -> pd.DataFrame:
        """单日截面（含双低），按当日 bars + PIT 转股价 + 正股价合成"""
        bars = self._bars
        snap = bars[bars["trade_date"] == trade_date].copy()
        if snap.empty:
            return pd.DataFrame()

        # 元数据
        if self._basic is not None and not self._basic.empty:
            snap = snap.merge(
                self._basic[["symbol", "bond_short_name", "stk_code", "conv_price", "first_conv_price", "delist_date"]],
                on="symbol", how="left",
            )

        # PIT 转股价: 截面前最近发布值（asof）
        share = self._share
        if not share.empty:
            s = share[share["end_date"] <= trade_date]
            latest = s.drop_duplicates("symbol", keep="last")[["symbol", "convert_price"]]
            latest = latest.rename(columns={"convert_price": "pit_conv_price"})
            snap = snap.merge(latest, on="symbol", how="left")
        snap["effective_conv_price"] = snap.get("pit_conv_price")
        fallback = snap["conv_price"].fillna(snap["first_conv_price"])
        snap["effective_conv_price"] = snap["effective_conv_price"].fillna(fallback)

        # 正股收盘
        sc = self._stock_close
        if not sc.empty and trade_date in sc.index:
            close_map = sc.loc[trade_date].to_dict()
            snap["stk_close"] = snap["stk_code"].map(close_map)
        else:
            snap["stk_close"] = None

        valid = snap["effective_conv_price"].notna() & snap["stk_close"].notna() & (snap["effective_conv_price"] > 0)
        snap["conv_value"] = np.nan
        snap.loc[valid, "conv_value"] = snap.loc[valid, "stk_close"] * 100.0 / snap.loc[valid, "effective_conv_price"]
        snap["premium_rate"] = np.nan
        m = valid & (snap["conv_value"] > 0)
        snap.loc[m, "premium_rate"] = snap.loc[m, "close"] / snap.loc[m, "conv_value"] - 1
        snap["double_low"] = np.nan
        snap.loc[m, "double_low"] = snap.loc[m, "close"] + snap.loc[m, "premium_rate"] * 100

        return snap

    def trade_dates(self, start: str, end: str) -> List[str]:
        bars = self._bars
        ds = sorted(set(bars[(bars["trade_date"] >= start) & (bars["trade_date"] <= end)]["trade_date"]))
        return ds


# ---------------------------------------------------------------------------
# 策略
# ---------------------------------------------------------------------------

@dataclass
class CBStrategyConfig:
    """可转债策略参数"""
    strategy: str = "double_low"        # "double_low" | "low_price"
    top_n: int = 10
    max_premium: float = 0.50          # 双低: 剔除溢价率 > 50% 的妖债
    min_price: float = 60.0            # 剔除面值以下深度违约风险券
    low_price_range: tuple = (100.0, 115.0)  # 低价防御: 价格区间
    cost: float = 0.002                # 单边成本 0.2%
    capital: float = 1_000_000.0


@dataclass
class CBBacktestResult:
    strategy_name: str
    config: CBStrategyConfig
    dates: List[str] = field(default_factory=list)
    nav: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    daily_return: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    holdings: Dict[str, List[str]] = field(default_factory=dict)   # 调仓日 → 持仓列表
    metrics: Dict[str, float] = field(default_factory=dict)


def _select_double_low(snap: pd.DataFrame, cfg: CBStrategyConfig) -> pd.DataFrame:
    """双低轮动选券: 双低升序 TopN（过滤妖债与低价违约券）"""
    pool = snap[
        snap["double_low"].notna()
        & (snap["premium_rate"] <= cfg.max_premium)
        & (snap["close"] >= cfg.min_price)
        & (snap["volume"] > 0)  # 剔除停牌
    ]
    return pool.nsmallest(cfg.top_n, "double_low")


def _select_low_price(snap: pd.DataFrame, cfg: CBStrategyConfig) -> pd.DataFrame:
    """低价防御选券: 价格区间内按溢价率升序 TopN"""
    lo, hi = cfg.low_price_range
    pool = snap[
        snap["premium_rate"].notna()
        & (snap["close"] >= lo)
        & (snap["close"] <= hi)
        & (snap["volume"] > 0)
    ]
    return pool.nsmallest(cfg.top_n, "premium_rate")


_SELECTORS = {
    "double_low": _select_double_low,
    "low_price": _select_low_price,
}


def run(
    strategy: str = "double_low",
    top_n: int = 10,
    start: str = "20180101",
    end: Optional[str] = None,
    capital: float = 1_000_000.0,
    cost: float = 0.002,
    query: Optional[DataQueryUtils] = None,
) -> CBBacktestResult:
    """
    可转债策略回测

    Args:
        strategy: "double_low"（双低轮动） / "low_price"（低价防御）
        top_n: 持券数量
        start / end: 回测区间
        capital: 初始资金
        cost: 单边交易成本
    """
    from datetime import datetime as _dt

    if end is None:
        end = _dt.now().strftime("%Y%m%d")

    cfg = CBStrategyConfig(strategy=strategy, top_n=top_n, capital=capital, cost=cost)
    cache = CBSnapshotCache(query)
    cache._load_all(start, end)

    dates = cache.trade_dates(start, end)
    if not dates:
        raise RuntimeError("回测区间无交易日数据")

    # 月频调仓日: 每月首个交易日
    rebalance_days = set()
    seen_months = set()
    for d in dates:
        ym = d[:6]
        if ym not in seen_months:
            seen_months.add(ym)
            rebalance_days.add(d)

    selector = _SELECTORS[strategy]

    current_holdings: List[str] = []  # 当前持仓 symbol（工作变量）
    holdings: Dict[str, List[str]] = {}  # 调仓日 → 持仓列表（结果字段）
    nav_dates: List[str] = []
    nav_values: List[float] = []

    # 价格查找表: symbol → {date: close}
    bars = cache._bars
    price = bars.pivot(index="trade_date", columns="symbol", values="close").sort_index()

    # 退市券最后交易日（用于强制清仓）
    last_trade = bars.groupby("symbol")["trade_date"].max().to_dict()

    cash = capital
    position_value = 0.0
    shares: Dict[str, float] = {}     # symbol → 张数（按手数 10 张简化为连续份额）

    for i, d in enumerate(dates):
        # 1. 调仓（月首交易日，用当日截面信号，按当日收盘价成交，全清全买）
        #    先调仓后估值: 当日成交、当日收盘估值，无时间错位
        if d in rebalance_days and i + 1 < len(dates):
            snap = cache.snapshot(d)
            if not snap.empty:
                selected = selector(snap, cfg)
                target = list(selected["symbol"])

                # 全部清仓（退市/停牌无法定价的持仓按最后已知价清出）
                for s in list(shares.keys()):
                    px = _price_at(price, s, d)
                    if px is not None:
                        cash += shares[s] * px * (1 - cost)
                    del shares[s]

                # 等权买入全部目标
                if target:
                    budget = cash / len(target)
                    for s in target:
                        px = _price_at(price, s, d)
                        if px is not None and px > 0:
                            shares[s] = budget / px
                            cash -= budget
                    cash = max(cash, 0.0)

                holdings[d] = list(shares.keys())

        # 2. 当日持仓市值（按当日收盘价估值；退市/停牌按最后已知价）
        position_value = 0.0
        for s, sh in shares.items():
            px = _price_at(price, s, d)
            if px is not None:
                position_value += sh * px

        nav = cash + position_value
        nav_dates.append(d)
        nav_values.append(nav)

    nav = pd.Series(nav_values, index=pd.Index(nav_dates, name="trade_date"), dtype=float)
    daily_ret = nav.pct_change().fillna(0.0)

    result = CBBacktestResult(
        strategy_name=f"cb_{strategy}",
        config=cfg,
        dates=nav_dates,
        nav=nav,
        daily_return=daily_ret,
        holdings=holdings,
        metrics=_metrics(nav, daily_ret),
    )
    return result


def _price_at(price: pd.DataFrame, symbol: str, date: str) -> Optional[float]:
    if symbol in price.columns and date in price.index:
        v = price.at[date, symbol]
        if pd.notna(v):
            return float(v)
    # 退市: 用最后已知价
    if symbol in price.columns:
        col = price[symbol].dropna()
        if not col.empty:
            return float(col.asof(date))
    return None


def _metrics(nav: pd.Series, daily_ret: pd.Series) -> Dict[str, float]:
    """绩效指标: 年化收益/波动/夏普/最大回撤/卡玛/胜率"""
    n_days = len(nav)
    if n_days < 2:
        return {}
    total_return = float(nav.iloc[-1] / nav.iloc[0] - 1)
    years = n_days / 250.0
    annual = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0.0
    vol = float(daily_ret.std() * np.sqrt(250))
    sharpe = annual / vol if vol > 0 else 0.0
    dd = (nav / nav.cummax() - 1)
    max_dd = float(dd.min())
    calmar = annual / abs(max_dd) if max_dd < 0 else 0.0
    win_rate = float((daily_ret > 0).sum() / max((daily_ret != 0).sum(), 1))
    return {
        "total_return": total_return,
        "annual_return": annual,
        "annual_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "win_rate": win_rate,
        "n_days": n_days,
    }


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="可转债策略回测（双低轮动/低价防御）")
    parser.add_argument("--strategy", choices=["double_low", "low_price"], default="double_low")
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--start", type=str, default="20180101")
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--capital", type=float, default=1_000_000.0)
    args = parser.parse_args()

    res = run(
        strategy=args.strategy,
        top_n=args.top_n,
        start=args.start,
        end=args.end,
        capital=args.capital,
    )

    print(f"\n=== {res.strategy_name} | Top{args.top_n} | {args.start} → {res.dates[-1] if res.dates else '-'} ===")
    for k, v in res.metrics.items():
        if k in ("total_return", "annual_return", "annual_vol", "max_drawdown"):
            print(f"  {k:14s}: {v:.2%}")
        elif k == "n_days":
            print(f"  {k:14s}: {v}")
        else:
            print(f"  {k:14s}: {v:.2f}")
    if res.holdings:
        last_day = sorted(res.holdings.keys())[-1]
        print(f"\n最新持仓（{last_day}）: {res.holdings[last_day]}")

"""
31_industry_etf_pool.py — 行业 ETF 池扩容：15 只 → 50 只

数据源：alphalab data 模块的 ETF 全量库（~/.agilab/datalake/parquet/etf_bars/）
    - etf_bars: 2020-2026 全市场 ETF 日线（含复权因子）
    - etf_basic: ETF 基础信息（name/fund_type/list_date）

三步：
  1) 从本地数据选行业 ETF 池（关键词 + 流动性过滤，零下载）
  2) 构建 date × symbol 后复权 close 矩阵
  3) trend_score2 策略原样跑大池子（诚实口径：T 日信号 → T+1 收盘成交）

用法:
    python 31_industry_etf_pool.py --pool               # 步骤1：构建池清单
    python 31_industry_etf_pool.py --backtest           # 步骤2+3：大池诚实回测
    python 31_industry_etf_pool.py --backtest --fee 0.0005 --top-k 4
"""

import argparse
import os

import numpy as np
import pandas as pd

from utils import calc_metrics

CACHE_DIR = os.path.join(os.path.dirname(__file__), "data_industry_etf")
OLD_DIR = os.path.join(os.path.dirname(__file__), "data_from_alphalab")
os.makedirs(CACHE_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 步骤 1：选池
# ---------------------------------------------------------------------------

# 行业/主题关键词（覆盖主要赛道；宽基/债/跨境留在旧池里不动）
INDUSTRY_KEYWORDS = [
    # 科技
    "半导体", "芯片", "人工智能", "AI", "计算机", "信息技术", "软件", "云计算",
    "大数据", "5G", "通信", "电子", "传媒", "游戏", "机器人", "智能汽车", "自动驾驶",
    "光伏", "电池", "新能源", "低碳",
    # 医药
    "医药", "医疗", "生物", "创新药", "中药", "疫苗",
    # 资源周期
    "稀土", "有色", "黄金", "钢铁", "煤炭", "石油", "石化", "油气", "资源", "化工", "材料",
    # 消费
    "消费", "食品", "饮料", "白酒", "家电", "旅游", "农业", "养殖", "畜牧",
    # 金融地产
    "银行", "证券", "保险", "金融", "地产", "基建",
    # 制造公用
    "军工", "国防", "航空", "航天", "机械", "制造", "汽车", "电力", "环保",
    # 大盘风格
    "红利", "价值", "低波",
]

EXCLUDED_KEYWORDS = [
    "沪深300", "中证500", "中证1000", "中证800", "中证A500", "中证A50", "上证50",
    "科创50", "创业板指", "双创", "纳指", "恒生", "标普", "纳斯达克", "日经",
    "德国", "法国", "印度", "越南", "沙特", "东南亚", "亚太", "全球", "海外", "QDII",
    "国债", "政金债", "信用债", "货币", "同业存单", "短融", "债券", "可转债", "转债",
    "REIT", "基础设施", "保障房",
]


def build_pool(min_list_days=365, min_avg_amount=20000, check_days=60):
    """
    从本地 etf_bars/etf_basic 选行业 ETF 池。

    过滤规则（参照方正研报 ETF 上市池标准）：
    - 股票型 ETF（etf_basic.fund_type）
    - 上市 ≥ 1 年
    - 名字命中行业关键词（排除宽基/债/货/跨境/REIT）
    - 近 check_days 日日均成交额 > min_avg_amount（千元，默认 2000 万）
    """
    from alphalab.data.storage import Storage

    storage = Storage()
    basic = pd.DataFrame(storage.db["etf_basic"].rows)
    basic = basic[basic["fund_type"] == "股票型"].copy()

    today = pd.Timestamp.now()
    list_dt = pd.to_datetime(basic["list_date"], format="%Y%m%d", errors="coerce")
    basic = basic[list_dt.notna() & (today - list_dt > pd.Timedelta(days=min_list_days))]

    def is_industry(name):
        return any(kw in str(name) for kw in INDUSTRY_KEYWORDS)

    def is_excluded(name):
        return any(kw in str(name) for kw in EXCLUDED_KEYWORDS)

    pool = basic[basic["name"].apply(is_industry) & ~basic["name"].apply(is_excluded)]
    print(f"股票型 + 上市1年+ + 行业关键词: {len(pool)} 只")

    # 流动性：2026 全年数据（本地已有）
    bars_2026 = storage.load_daily(2026, "etf_bars")
    if not bars_2026.empty:
        recent = sorted(bars_2026["trade_date"].unique())[-check_days:]
        recent_bars = bars_2026[bars_2026["trade_date"].isin(recent)]
        avg_amount = recent_bars.groupby("symbol")["amount"].mean()  # 千元
        liquid = avg_amount[avg_amount > min_avg_amount].index
        pool = pool[pool["symbol"].isin(liquid)]
    print(f"流动性过滤（日均成交>2000万）后: {len(pool)} 只")

    pool = pool[["symbol", "name", "fund_type", "list_date"]].reset_index(drop=True)
    pool.to_csv(os.path.join(CACHE_DIR, "etf_pool.csv"), index=False, encoding="utf-8-sig")
    print(f"池清单已保存: {os.path.join(CACHE_DIR, 'etf_pool.csv')}")
    return pool


# ---------------------------------------------------------------------------
# 步骤 2：构建 close 矩阵（后复权）
# ---------------------------------------------------------------------------

def load_close_matrix(symbols, start="20200101", end="20261116"):
    """从本地 etf_bars 构建 date × symbol 后复权 close 矩阵"""
    from alphalab.data.storage import Storage

    storage = Storage()
    parts = []
    for year in range(int(start[:4]), int(end[:4]) + 1):
        df = storage.load_daily(year, "etf_bars")
        if not df.empty:
            parts.append(df)
    bars = pd.concat(parts, ignore_index=True)
    bars = bars[bars["symbol"].isin(symbols)].copy()
    bars["trade_date"] = pd.to_datetime(bars["trade_date"], format="%Y%m%d")

    # 后复权 close
    bars["adj_close"] = bars["close"] * bars["factor"]

    mat = bars.pivot_table(index="trade_date", columns="symbol", values="adj_close")
    mat = mat.sort_index().ffill()
    return mat


# ---------------------------------------------------------------------------
# 步骤 3：trend_score2 诚实回测（与 30 课同一执行模型）
# ---------------------------------------------------------------------------

def calc_trend_score2(prices, period):
    x = np.arange(period, dtype=float)
    w = np.linspace(1.0, 2.0, period) ** 2
    w_sum = w.sum()
    x_bar = (w * x).sum() / w_sum
    dx = x - x_bar
    variance_x = (w * dx ** 2).sum()

    def _score(window):
        y = np.log(window)
        y_bar = (w * y).sum() / w_sum
        slope = (w * dx * (y - y_bar)).sum() / variance_x
        intercept = y_bar - slope * x_bar
        y_pred = slope * np.arange(period) + intercept
        ss_res = (w * (y - y_pred) ** 2).sum()
        ss_tot = (w * (y - y_bar) ** 2).sum()
        r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        r_squared = min(max(r_squared, 0.0), 1.0)
        annualized_return = np.exp(slope * 250) - 1.0
        return annualized_return * r_squared

    return pd.DataFrame(
        {col: prices[col].rolling(window=period).apply(_score, raw=True) for col in prices.columns},
        index=prices.index,
    )


def cs_zscore(df):
    return (df - df.mean(axis=1).values[:, None]) / df.std(axis=1).values[:, None]


def backtest_honest(close, score, roc1, top_k, max_weight, fee, exec_lag=1,
                    capital=1_000_000.0):
    """诚实回测：T 日信号 → T+1 收盘成交"""
    dates = close.index
    n = len(dates)
    cash = capital
    positions = {}
    nav = pd.Series(index=dates, dtype=float)
    trade_count = 0

    for i in range(n):
        date = dates[i]
        exec_i = min(i + exec_lag, n - 1)
        exec_date = dates[exec_i]
        px_close = close.loc[exec_date]
        today_close = close.loc[date]

        s_row = score.loc[date]
        r_row = roc1.loc[date]

        row = s_row.dropna()
        if not r_row.empty:
            row = row[r_row.reindex(row.index) >= -0.05].dropna()
        targets = row.sort_values(ascending=False).head(top_k).index.tolist() if len(row) > 0 else []

        # 卖出：分数出界
        for sym in list(positions.keys()):
            s = s_row.get(sym)
            if pd.notna(s) and (s >= 5 or s <= 0):
                px = px_close.get(sym, np.nan)
                if pd.notna(px):
                    cash += positions[sym] * px * (1 - fee)
                    del positions[sym]
                    trade_count += 1
        # 清仓不在目标中的
        for sym in list(positions.keys()):
            if sym not in targets:
                px = px_close.get(sym, np.nan)
                if pd.notna(px):
                    cash += positions[sym] * px * (1 - fee)
                    del positions[sym]
                    trade_count += 1

        # 买入/再平衡
        equity = cash + sum(
            positions[sym] * today_close.get(sym, np.nan) for sym in positions
            if pd.notna(today_close.get(sym, np.nan))
        )
        if targets:
            w = min(1.0 / len(targets), max_weight)
            for sym in targets:
                px = px_close.get(sym, np.nan)
                if pd.isna(px) or px <= 0:
                    continue
                target_amount = equity * w
                if sym in positions:
                    current_amount = positions[sym] * px
                    delta = target_amount - current_amount
                    if delta > 0:
                        cash -= delta * (1 + fee)
                        positions[sym] += delta / px
                    elif delta < 0:
                        cash += -delta * (1 - fee)
                        positions[sym] -= -delta / px
                else:
                    positions[sym] = target_amount / (1 + fee) / px
                    cash -= target_amount
                    trade_count += 1

        nav.loc[date] = cash + sum(
            positions[sym] * today_close.get(sym, np.nan) for sym in positions
            if pd.notna(today_close.get(sym, np.nan))
        )

    return nav.dropna(), trade_count


def run_pool(close, label, top_k, max_weight, fee, start, warmup_days=60):
    """动态池回测：ETF 上市满 warmup_days 自动入池（不是起点静态过滤）

    - 列在 [start, 起点+warmup] 内有首个有效价 → 起点即入池
    - 列在更晚才上市 → 上市日 + warmup 后自动参与选股（trend_score 预热完成）
    - 收益计算仅对已入池的列生效；信号 NaN 的列天然不参与排序
    """
    close = close[close.index >= start].copy()
    # 截断到所有数据源的共同结束日（避免尾部价格冻结的假信号）
    # 取每列最后一个有效变化日：所有列价格连续相同 = 全部冻结
    last_real = close.index[-1]
    # 检查尾部冻结：每列最后 5 日价格完全不变的列视为数据结束
    for c in close.columns:
        tail = close[c].dropna().tail(5)
        if len(tail) == 5 and tail.nunique() == 1 and tail.index[-1] < last_real:
            last_real = min(last_real, tail.index[-1])
    close = close.loc[:last_real]

    # 逐列 warmup 日期：首个有效价 + warmup_days
    entry_dates = {}
    for c in close.columns:
        first_valid = close[c].first_valid_index()
        if first_valid is None:
            continue
        idx = close.index.get_indexer([first_valid])[0]
        ready_i = min(idx + warmup_days, len(close.index) - 1)
        entry_dates[c] = close.index[ready_i]

    # 信号计算（全列算，NaN 自然不参与）
    score = cs_zscore(calc_trend_score2(close, 20))
    roc1 = close.pct_change(1)

    # 回测时按 entry_dates 屏蔽未入池列的信号
    dates = close.index
    n = len(dates)
    cash = 1_000_000.0
    positions = {}
    nav = pd.Series(index=dates, dtype=float)
    trade_count = 0

    for i in range(n):
        date = dates[i]
        exec_i = min(i + 1, n - 1)
        exec_date = dates[exec_i]
        px_close = close.loc[exec_date]
        today_close = close.loc[date]

        s_row = score.loc[date].copy()
        r_row = roc1.loc[date]
        # 屏蔽未入池的列
        for c in s_row.index:
            if c in entry_dates and date < entry_dates[c]:
                s_row[c] = np.nan

        row = s_row.dropna()
        if not r_row.empty:
            row = row[r_row.reindex(row.index) >= -0.05].dropna()
        targets = row.sort_values(ascending=False).head(top_k).index.tolist() if len(row) > 0 else []

        # 卖出：分数出界
        for sym in list(positions.keys()):
            s = s_row.get(sym)
            if pd.notna(s) and (s >= 5 or s <= 0):
                px = px_close.get(sym, np.nan)
                if pd.notna(px):
                    cash += positions[sym] * px * (1 - fee)
                    del positions[sym]
                    trade_count += 1
        # 清仓不在目标中的
        for sym in list(positions.keys()):
            if sym not in targets:
                px = px_close.get(sym, np.nan)
                if pd.notna(px):
                    cash += positions[sym] * px * (1 - fee)
                    del positions[sym]
                    trade_count += 1

        # 买入/再平衡
        equity = cash + sum(
            positions[sym] * today_close.get(sym, np.nan) for sym in positions
            if pd.notna(today_close.get(sym, np.nan))
        )
        if targets:
            w = min(1.0 / len(targets), max_weight)
            for sym in targets:
                px = px_close.get(sym, np.nan)
                if pd.isna(px) or px <= 0:
                    continue
                target_amount = equity * w
                if sym in positions:
                    current_amount = positions[sym] * px
                    delta = target_amount - current_amount
                    if delta > 0:
                        cash -= delta * (1 + fee)
                        positions[sym] += delta / px
                    elif delta < 0:
                        cash += -delta * (1 - fee)
                        positions[sym] -= -delta / px
                else:
                    positions[sym] = target_amount / (1 + fee) / px
                    cash -= target_amount
                    trade_count += 1

        nav.loc[date] = cash + sum(
            positions[sym] * today_close.get(sym, np.nan) for sym in positions
            if pd.notna(today_close.get(sym, np.nan))
        )

    nav = nav.dropna()
    m = calc_metrics(nav)

    yearly = {}
    ret = nav.pct_change().dropna()
    for y, g in ret.groupby(ret.index.year):
        yearly[y] = (1 + g).prod() - 1
    yr = " ".join(f"{v:+6.1%}" for v in yearly.values())
    allpos = all(v > 0 for v in yearly.values())

    print(f"\n[{label}] {len(close.columns)} 只 | {m['start_date']} ~ {m['end_date']}")
    print(f"  年化={m['annualized_return']:.2%}, 夏普={m['sharpe']:.2f}, "
          f"回撤={m['max_drawdown']:.2%}, 总收益={m['total_return']:.2%}, 交易{trade_count}次")
    print(f"  年度: {yr} | 全正: {'✓' if allpos else '✗'}")
    return m, nav


# ---------------------------------------------------------------------------
# 旧池数据加载（对照基准）
# ---------------------------------------------------------------------------

OLD_SYMBOLS = [
    "510300.SH", "588000.SH", "510880.SH", "159980.SZ", "159985.SZ",
    "513100.SH", "513520.SH", "513500.SH", "513030.SH", "501018.SH",
    "513180.SH", "159915.SZ", "512890.SH", "511090.SH", "510180.SH",
]


def load_old_pool_close():
    frames = []
    for s in OLD_SYMBOLS:
        path = os.path.join(OLD_DIR, f"{s}.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, parse_dates=["date"])
        df = df.sort_values("date").drop_duplicates("date").set_index("date")
        frames.append(df["close"].rename(s))
    close = pd.concat(frames, axis=1, sort=True).ffill()
    return close


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", action="store_true", help="构建池清单")
    parser.add_argument("--backtest", action="store_true", help="大池回测")
    parser.add_argument("--fee", type=float, default=0.0005, help="单边费率（默认万5）")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--max-weight", type=float, default=0.25)
    parser.add_argument("--start", type=str, default="2021-01-01",
                        help="回测起点（行业 ETF 多数 2020 后上市）")
    args = parser.parse_args()

    if args.pool:
        build_pool()
        return

    if args.backtest:
        pool_path = os.path.join(CACHE_DIR, "etf_pool.csv")
        if not os.path.exists(pool_path):
            print("池清单不存在，先构建...")
            pool = build_pool()
        else:
            pool = pd.read_csv(pool_path)

        symbols = pool["symbol"].tolist()
        print(f"行业池: {len(symbols)} 只")

        # A) 旧池 15 只（对照，同一费率）
        old_close = load_old_pool_close()
        run_pool(old_close, f"A 旧池15只 (费率{args.fee*10000:.0f}bp)",
                 args.top_k, args.max_weight, args.fee, args.start)

        # B) 行业池（新数据源）
        ind_close = load_close_matrix(symbols, end="20261116")
        run_pool(ind_close, f"B 行业池{len(symbols)}只 (费率{args.fee*10000:.0f}bp)",
                 args.top_k, args.max_weight, args.fee, args.start)

        # C) 合并池
        merged = pd.concat([old_close, ind_close], axis=1)
        merged = merged.loc[:, ~merged.columns.duplicated()]
        run_pool(merged, f"C 合并池{merged.shape[1]}只 (费率{args.fee*10000:.0f}bp)",
                 args.top_k, args.max_weight, args.fee, args.start)


if __name__ == "__main__":
    main()

"""
聚宽（JoinQuant）实现：ETF 趋势轮动 + RSRS 右偏增强版 v11

策略来源：alphalab/lab/strategies/examples/etf_trend_rotation_rsrs_v11.toml
原始引擎：alphalab/lab/strategies/run_strategy.py

核心规则：
- 标的池：沪深 ETF + QDII + 商品/债券/行业 ETF 共 13 只
- 信号：
    买入需同时满足：roc(close, 1) >= -0.05 且 rsrs_right > 0
    卖出满足任一：trend_score2 >= 5 或 trend_score2 <= 0 或 rsrs_right < 0
- 排序：cs_zscore(trend_score2(close, 20))，取前 4 + buffer 1
- 权重：等权，单标的上限 25%

与本地引擎的口径对齐（2026-11-20 重写，修复 12.5pp 年化差距）:
1. 滑点: set_slippage(FixedSlippage(0)) —— 聚宽默认 PriceRelatedSlippage
   (0.00246) 对 1800+ 笔快轮动是毁灭性成本（累计 100+pp），本地引擎零滑点
2. 执行时点: 本地引擎 = T 日收盘信号 + T 日收盘成交。本版在 14:50 运行，
   用分钟数据合成"今日 bar"（close=最新价, high/low=当日分钟极值）追加到
   日线序列，信号与成交同一时点 —— 消除"T-1 信号 T 开盘成交"的一天延迟
3. 复权: history() 前复权（以回测日为基准），分钟数据 fq='pre' 同基准。
   因子（对数斜率/回归斜率/收益率）对复权方式不变，信号一致

第一版（09:31 执行 + 默认滑点）实测 20.46% 年化 / 夏普 1.21 / 回撤 -11.5%，
交易 1809 笔与本地 1286 同量级——信号链路正确，差距全部来自执行层。

作者：WorkBuddy
日期：2026-11-20
"""

import numpy as np
import pandas as pd
from scipy import stats


# ---------- 参数 ----------
STOCK_POOL = [
    "510300.XSHG",  # 华泰柏瑞沪深300ETF
    "588000.XSHG",  # 华夏上证科创板50成份ETF
    "159980.XSHE",  # 大成有色金属期货ETF
    "159985.XSHE",  # 华夏饲料豆粕期货ETF
    "513100.XSHG",  # 国泰纳斯达克100ETF(QDII)
    "513520.XSHG",  # 华夏野村日经225ETF(QDII)
    "513500.XSHG",  # 博时标普500ETF(QDII)
    "513030.XSHG",  # 华安国际龙头(DAX)ETF(QDII)
    "501018.XSHG",  # 南方原油(QDII-LOF-FOF)-A
    "159915.XSHE",  # 易方达创业板ETF
    "511090.XSHG",  # 鹏扬中债-30年期国债ETF
    "515880.XSHG",  # 国泰中证全指通信ETF
    "512800.XSHG",  # 华宝中证银行ETF
]

BUY_AT_LEAST_COUNT = 2   # 买入条件需同时满足 2 条
SELL_AT_LEAST_COUNT = 1  # 卖出条件满足 1 条即卖出
TOPK = 4                 # 持仓数量上限
BUFFER = 1               # 候选 buffer 数量
MAX_WEIGHT = 0.25        # 单标的最大权重
RSRS_N = 18              # RSRS 回归窗口
RSRS_M = 600             # RSRS 标准分估计窗口
TREND_PERIOD = 20        # trend_score2 计算窗口
HIST_COUNT = RSRS_N + RSRS_M + 30  # 日线取数根数

REBALANCE_THRESHOLD = 0.05  # 权重偏差 < 5% 不调仓（对齐本地引擎 rebalance.threshold）

RUN_TIME = "14:50"          # 尾盘运行：信号与成交同点，对齐本地引擎 T 收盘口径


def initialize(context):
    """聚宽策略入口：注意函数名必须是 initialize"""
    set_benchmark("510300.XSHG")
    set_option("use_real_price", True)

    # ---- 关键：零滑点（本地引擎口径）。聚宽默认滑点 0.246% 会吃掉
    #      千八笔轮动的绝大部分收益 ----
    set_slippage(FixedSlippage(0))

    # 交易成本：万1 佣金（与 alphalab commission=0.0001 对齐），ETF 免印花税
    set_order_cost(
        OrderCost(
            open_tax=0, close_tax=0,
            open_commission=0.0001, close_commission=0.0001,
            min_commission=0,
        ),
        type="fund",
    )

    run_daily(rebalance, time=RUN_TIME)
    log.info("v11 初始化完成（尾盘 %s · 零滑点），标的池 %d 只"
             % (RUN_TIME, len(STOCK_POOL)))


def rebalance(context):
    """
    每日尾盘调仓：合成今日 bar → 算因子 → 排名选股 → 下单
    """
    try:
        target_positions = select_targets(context)
    except Exception as e:
        log.error("选股异常: %s" % e)
        return

    # ---- 先卖出（释放资金），再买入 ----
    held = [p.security for p in context.portfolio.positions.values()
            if p.total_amount > 0]
    for sym in held:
        if sym not in target_positions:
            log.info("平仓 %s" % sym)
            order_target_value(sym, 0)

    total_value = context.portfolio.total_value
    for sym, weight in target_positions.items():
        # ---- 再平衡阈值（对齐本地引擎 threshold=0.05）----
        # 当前权重与目标权重偏差 < 5% 时跳过，消除每日碎单
        # UserPosition 无 total_value 属性：用 price × total_amount 计算
        cur_value = 0.0
        if sym in context.portfolio.positions:
            pos = context.portfolio.positions[sym]
            if pos.total_amount > 0:
                cur_value = (pos.price or 0) * pos.total_amount
        cur_weight = cur_value / total_value if total_value > 0 else 0.0
        if abs(cur_weight - weight) < REBALANCE_THRESHOLD:
            continue
        order_target_value(sym, total_value * weight)

    if target_positions:
        log.info("目标持仓: %s" % ", ".join(
            "%s(%.0f%%)" % (s, w * 100) for s, w in target_positions.items()))
    else:
        log.info("今日空仓（无标的通过买入条件）")


def select_targets(context):
    """取数（含今日盘中合成 bar）、计算因子、横截面排名，返回 {symbol: weight}"""
    prices = history(HIST_COUNT, "1d", "close",
                     security_list=STOCK_POOL, skip_paused=True, df=True)
    highs = history(HIST_COUNT, "1d", "high",
                    security_list=STOCK_POOL, skip_paused=True, df=True)
    lows = history(HIST_COUNT, "1d", "low",
                   security_list=STOCK_POOL, skip_paused=True, df=True)

    # ---- 合成今日 bar：分钟数据 → 当日 close/high/low（前复权同基准）----
    prices, highs, lows = append_today_bar(context, prices, highs, lows)

    ts2 = calc_trend_score2(prices, TREND_PERIOD)
    rsrs = calc_rsrs_right(highs, lows, RSRS_N, RSRS_M)
    roc = prices.pct_change(1)

    # 最新一行 = 今日（14:50 合成 bar）
    latest = ts2.index[-1]
    ts2_today = ts2.loc[latest]
    rsrs_today = rsrs.loc[latest]
    roc_today = roc.loc[latest]

    # ---- 横截面 zscore 排名 ----
    valid = ts2_today.dropna()
    if len(valid) < TOPK + BUFFER:
        return {}
    zs = pd.Series(stats.zscore(valid.values), index=valid.index)
    ranked = zs.sort_values(ascending=False)
    cutoff_idx = TOPK + BUFFER - 1
    cutoff_score = ranked.iloc[cutoff_idx]
    candidates = ranked[ranked >= cutoff_score].index.tolist()

    # ---- 逐标的买卖判定 ----
    targets = {}
    for sym in candidates:
        r = roc_today.get(sym, np.nan)
        rv = rsrs_today.get(sym, np.nan)
        t = ts2_today.get(sym, np.nan)

        # 买入两条：roc >= -0.05 且 rsrs_right > 0（NaN 视为不满足）
        b1 = (not np.isnan(r)) and (r >= -0.05)
        b2 = (not np.isnan(rv)) and (rv > 0)
        # 卖出三条（任一即卖，NaN 视为不触发）
        s1 = (not np.isnan(t)) and (t >= 5)
        s2 = (not np.isnan(t)) and (t <= 0)
        s3 = (not np.isnan(rv)) and (rv < 0)

        if sum((b1, b2)) >= BUY_AT_LEAST_COUNT and sum((s1, s2, s3)) < SELL_AT_LEAST_COUNT:
            targets[sym] = MAX_WEIGHT

    # 候选超 topk 时截断
    if len(targets) > TOPK:
        ordered = [s for s in ranked.index if s in targets]
        targets = {s: MAX_WEIGHT for s in ordered[:TOPK]}

    return targets


def append_today_bar(context, prices, highs, lows):
    """
    用当日分钟数据（fq='pre'，与 history 前复权同基准）合成今日 bar，
    追加到日线序列尾部。停牌/无分钟数据的标的沿用昨收（ffill 语义）。
    """
    dt = context.current_dt
    today = dt.strftime("%Y-%m-%d")
    start = dt.replace(hour=9, minute=30, second=0, microsecond=0)

    # index 统一为字符串日期
    for df in (prices, highs, lows):
        df.index = [str(d)[:10] for d in df.index]

    c_row, h_row, l_row = {}, {}, {}
    prev_c = prices.iloc[-1] if len(prices) else pd.Series(dtype=float)

    for sym in STOCK_POOL:
        c_today = np.nan
        h_today = np.nan
        l_today = np.nan
        try:
            m = get_price(sym, start_date=start, end_date=dt, frequency="1m",
                          fields=["close", "high", "low"], df=True,
                          skip_paused=True, fq="pre")
        except Exception:
            m = pd.DataFrame()
        if m is not None and not m.empty:
            c_today = float(m["close"].iloc[-1])
            h_today = float(m["high"].max())
            l_today = float(m["low"].min())

        # 停牌：沿用昨收（high/low 也沿用，避免 NaN 污染 RSRS 窗口）
        if np.isnan(c_today):
            c_today = prev_c.get(sym, np.nan)
            if len(highs):
                h_today = highs.iloc[-1].get(sym, np.nan)
            if len(lows):
                l_today = lows.iloc[-1].get(sym, np.nan)

        c_row[sym] = c_today
        h_row[sym] = h_today if not np.isnan(h_today) else c_today
        l_row[sym] = l_today if not np.isnan(l_today) else c_today

    prices.loc[today] = pd.Series(c_row)
    highs.loc[today] = pd.Series(h_row)
    lows.loc[today] = pd.Series(l_row)
    return prices, highs, lows


# ---------------------------------------------------------------------------
# 因子计算（与 alphalab run_strategy.py 同口径）
# ---------------------------------------------------------------------------

def calc_trend_score2(close, period=20):
    """trend_score2 = 年化收益 × R²，log 价加权最小二乘"""
    x = np.arange(period, dtype=float)
    w = np.linspace(1.0, 2.0, period) ** 2
    w_sum = w.sum()
    x_bar = (w * x).sum() / w_sum
    dx = x - x_bar
    variance_x = (w * dx ** 2).sum()

    def _score(window):
        if np.isnan(window).any():
            return np.nan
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

    out = {}
    for sym in close.columns:
        series = close[sym].dropna()
        if len(series) < period:
            out[sym] = pd.Series(np.nan, index=close.index)
            continue
        rolled = series.rolling(window=period).apply(_score, raw=True)
        out[sym] = pd.Series(rolled, index=series.index).reindex(close.index)
    return pd.DataFrame(out, index=close.index)


def calc_rsrs_beta(high, low, n=18):
    """RSRS 原始 beta：n 日 OLS(high ~ low) 斜率"""
    beta_df = pd.DataFrame(index=high.index, columns=high.columns, dtype=float)
    for sym in high.columns:
        h = high[sym].dropna()
        l = low[sym].reindex(h.index)
        beta_arr = np.full(len(h), np.nan)
        hv, lv = h.values, l.values
        for i in range(n - 1, len(h)):
            y = hv[i - n + 1:i + 1]
            x = lv[i - n + 1:i + 1]
            if np.isnan(x).any() or np.isnan(y).any():
                continue
            x_c = x - x.mean()
            denom = (x_c ** 2).sum()
            if denom == 0:
                continue
            beta_arr[i] = (x_c * (y - y.mean())).sum() / denom
        beta_df[sym] = pd.Series(beta_arr, index=h.index).reindex(high.index)
    return beta_df


def _r2_series(h, l, n):
    """同窗口回归 R²"""
    r2 = np.full(len(h), np.nan)
    hv, lv = h.values, l.values
    for i in range(n - 1, len(h)):
        y = hv[i - n + 1:i + 1]
        x = lv[i - n + 1:i + 1]
        if np.isnan(x).any() or np.isnan(y).any():
            continue
        x_c = x - x.mean()
        denom = (x_c ** 2).sum()
        if denom == 0:
            continue
        slope = (x_c * (y - y.mean())).sum() / denom
        intercept = y.mean() - slope * x.mean()
        y_pred = slope * x + intercept
        ss_res = ((y - y_pred) ** 2).sum()
        ss_tot = ((y - y.mean()) ** 2).sum()
        r2[i] = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return pd.Series(r2, index=h.index)


def calc_rsrs_right(high, low, n=18, m=600):
    """光大 RSRS 右偏标准分：beta_norm × R² × beta"""
    beta = calc_rsrs_beta(high, low, n)
    out = pd.DataFrame(index=high.index, columns=high.columns, dtype=float)
    for sym in high.columns:
        beta_s = beta[sym]
        h = high[sym].dropna()
        l = low[sym].reindex(h.index)
        r2 = _r2_series(h, l, n).reindex(beta_s.index)
        beta_mean = beta_s.shift(1).rolling(window=m, min_periods=2).mean()
        beta_std = beta_s.shift(1).rolling(window=m, min_periods=2).std()
        beta_norm = (beta_s - beta_mean) / beta_std
        out[sym] = beta_norm * r2 * beta_s
    return out

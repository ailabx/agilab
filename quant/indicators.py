"""统一指标计算模块（唯一出处，全项目复用）

分层：
1. 因子（宽表 date × symbol 输入输出）：
   calc_trend_score2 / calc_rsrs_beta / calc_rsrs_right / cs_zscore /
   roc / ma / ts_zscore / ts_rank / calc_rs_ratio / calc_rs_mom /
   overnight_ret / intraday_ret / mom_decay / flow_state / concentration /
   load_share_chg
2. 表达式求值器 FactorEvaluator：把 TOML 字符串表达式（如
   "cs_zscore(trend_score2(close,20))"、"rsrs_right < 0"）求值为宽表，
   支持 roc/ts_return/ma/trend_score2/rsrs_right/rsrs_beta/cs_zscore/ts_zscore/
   ts_rank/overnight_ret/intraday_ret/mom_decay/flow_state/concentration
   函数、比较、四则与 and/or
3. 组合绩效（CAGR 口径，与 labx/聚宽版可比）：calc_metrics /
   calc_dd_period / stateful_signal

口径约定：
- CAGR = (终值/初值)^(252/交易日数)；夏普 = CAGR / 年化波动
- 涨红跌绿（.positive 红 / .negative 绿由 report 层处理）
- 因子只用历史窗口，无未来函数
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"


# ===========================================================================
# 一、基础因子（宽表）
# ===========================================================================

def roc(x: pd.DataFrame, n: int = 1) -> pd.DataFrame:
    """n 日收益率（rate of change）"""
    return x / x.shift(int(n)) - 1.0


def ma(x: pd.DataFrame, n: int) -> pd.DataFrame:
    """n 日简单移动平均"""
    return x.rolling(int(n)).mean()


def ts_zscore(x: pd.DataFrame, n: int) -> pd.DataFrame:
    """n 日滚动 zscore（半窗起算）"""
    n = int(n)
    mean = x.rolling(n, min_periods=n // 2).mean()
    std = x.rolling(n, min_periods=n // 2).std()
    return (x - mean) / std


def ts_rank(x: pd.DataFrame, n: int) -> pd.DataFrame:
    """n 日滚动分位数（含当日，0~1；华泰拥挤度口径的基石）

    值 = 当前值在含自身的过去 n 日窗口中的分位。无未来函数。
    """
    n = int(n)
    return x.rolling(n, min_periods=n // 2).apply(
        lambda w: (w <= w.iloc[-1]).mean() if not np.isnan(w.iloc[-1]) else np.nan,
        raw=False,
    )


def overnight_ret(open_: pd.DataFrame, close: pd.DataFrame, n: int = 1) -> pd.DataFrame:
    """隔夜收益 C2O（中信建投口径）：昨收 → 今开

    overnight_ret(open, close, 5) = 过去 5 日隔夜收益累计。
    A 股 T+1 制度下隔夜收益长期显著为负（隔夜负收益之谜）。
    """
    ret = open_ / close.shift(1) - 1.0
    return (1.0 + ret).rolling(int(n)).apply(np.prod, raw=True) - 1.0


def intraday_ret(open_: pd.DataFrame, close: pd.DataFrame, n: int = 1) -> pd.DataFrame:
    """日内收益 O2C（中信建投口径）：今开 → 今收

    intraday_ret(open, close, 5) = 过去 5 日日内收益累计。
    A 股日内正向风险溢价（与隔夜负收益互补，C2C 口径把两者平均掉了）。
    """
    ret = close / open_ - 1.0
    return (1.0 + ret).rolling(int(n)).apply(np.prod, raw=True) - 1.0


def mom_decay(close: pd.DataFrame, n: int = 250, jump_w: int = 60) -> pd.DataFrame:
    """动量延续性因子（方正金工口径）

    趋势质量 = 过去 n 日日收益的 均值/标准差（缓慢累积式上涨更可延续）
    跳涨惩罚 = 过去 jump_w 日最大单日涨幅（短期暴涨延续性弱）
    得分 = 趋势质量 - 跳涨幅度（未标准化原始分，横截面排序用）
    """
    r = close.pct_change()
    quality = r.rolling(int(n), min_periods=int(n) // 2).mean() / r.rolling(
        int(n), min_periods=int(n) // 2).std()
    jump = r.rolling(int(jump_w), min_periods=1).max()
    return quality - jump


def flow_state(share_chg: pd.DataFrame, n: int = 5, z: float = 3.0) -> pd.DataFrame:
    """申赎资金面事件状态（国泰君安 CTA 框架「四状态」简化版）

    share_chg = ETF 份额日变动率（正 = 净申购、负 = 净赎回）。
    近 n 日内出现 |变动| >= z 的大额申赎事件（流动规模口径）时：
      - 只有净申购事件 → +1（纯购：机构增量入场）
      - 只有净赎回事件 → -1（纯赎：机构撤退）
      - 两者都有 → NaN（分歧：多空对峙，无方向 → 表达式比较自然为 False）
      - 无大额事件 → 0（静默）
    """
    big_buy = (share_chg >= z).rolling(int(n)).max()
    big_sell = (share_chg <= -z).rolling(int(n)).max()
    state = pd.DataFrame(
        np.select(
            [(big_buy > 0) & (big_sell == 0), (big_sell > 0) & (big_buy == 0)],
            [1.0, -1.0],
            default=np.nan,
        ),
        index=share_chg.index, columns=share_chg.columns,
    )
    # 两者都触发（分歧）或都没触发（静默）→ NaN；静默改 0
    both = (big_buy > 0) & (big_sell > 0)
    neither = (big_buy == 0) & (big_sell == 0)
    state = state.mask(both, np.nan).mask(neither, 0.0)
    return state


def concentration(volume: pd.DataFrame, k: int = 3, n: int = 60) -> pd.DataFrame:
    """横截面集中度（中金三象限口径：Top-k 成交额占比的滚动分位）

    对每个交易日：行业（ETF）横截面上 Top-k 成交额占比 →
    过去 n 日滚动分位。>0.8 表示市场高度集中于少数行业（高集中象限）。
    注意：这是「全市场单值」因子，广播到所有列（宽表形状保持，便于表达式复用）。
    """
    total = volume.sum(axis=1)
    topk_sum = volume.apply(
        lambda row: row.nlargest(int(k)).sum(), axis=1
    )
    share = (topk_sum / total).where(total > 0)
    # 广播成宽表（每列同值）
    broad = pd.DataFrame(
        np.repeat(share.values.reshape(-1, 1), volume.shape[1], axis=1),
        index=volume.index, columns=volume.columns,
    )
    return ts_rank(broad, int(n))


def cs_zscore(x: pd.DataFrame) -> pd.DataFrame:
    """横截面 zscore（按日，ddof=1，与 alphalab ExpressionEngine.cs_zscore 同口径）"""
    mean = x.mean(axis=1)
    std = x.std(axis=1)
    return x.sub(mean, axis=0).div(std, axis=0)


def rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    """n 日 RSI（经典相对强弱指标）"""
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(n, min_periods=n).mean()
    avg_loss = loss.rolling(n, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def bbands_zscore(close: pd.DataFrame, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    """布林带 zscore = (close - MA) / (k * std)

    价格偏离中轨的标准化度量，>0 表示价格上轨附近，<0 表示下轨附近。
    """
    mean = close.rolling(n, min_periods=n // 2).mean()
    std = close.rolling(n, min_periods=n // 2).std()
    return (close - mean) / (std.replace(0, np.nan) * k)


def volatility(close: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """n 日滚动收益率标准差（年化）"""
    return close.pct_change().rolling(n, min_periods=n // 2).std() * np.sqrt(252)


def atr(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    """n 日 ATR（Average True Range，矩阵口径）

    TR = max(high-low, |high-prev_close|, |low-prev_close|)，逐元素取三者的最大值。
    注意：不能用 pd.concat(..., axis=1).max(axis=1)——列方向 concat 会产生
    多级列，max(axis=1) 变成按行取单值、形状退化为 Series。
    """
    prev_close = close.shift(1)
    tr = (high - low).abs()
    tr = tr.where(tr >= (high - prev_close).abs(), (high - prev_close).abs())
    tr = tr.where(tr >= (low - prev_close).abs(), (low - prev_close).abs())
    return tr.rolling(n, min_periods=n // 2).mean()


def bias(close: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """乖离率 BIAS = close / MA(n) - 1（华龙 TS 趋势模态排序口径）

    趋势确立期偏离均线越远，动能越强（反身性），故按 BIAS 降序选最强。
    """
    return close / close.rolling(n, min_periods=n // 2).mean() - 1.0


def ma_slope(close: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """MA(n) 的 n 日斜率（归一化到「日均涨跌」口径）

    = (MA_t / MA_{t-n} - 1) / n。华龙 TS「均线二阶保护」用它确认均值线方向转正。
    用 shift(n) 而非 diff(1)，抗单日噪声；除以 n 使不同窗口可比。
    """
    m = close.rolling(n, min_periods=n // 2).mean()
    return (m / m.shift(n) - 1.0) / n


def vol_ratio(volume: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """量比 = 当日成交量 / 过去 n 日成交量均值（华龙 TS 缩量确认口径）

    < 1.0 为缩量。注意研报原文写「当日换手率低于过去 5 日均值」，
    用成交量近似（ETF 份额短期稳定，量比与换手率比同向）。
    """
    return volume / volume.rolling(n, min_periods=1).mean().replace(0, np.nan)


def calc_trend_score2(close: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """trend_score2 = 年化收益 × R²，log 价加权最小二乘

    与 alphalab / 聚宽版同口径（自研 engine_from_json.py 已验证对齐）。
    """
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
        y_pred = slope * x + intercept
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


def calc_rsrs_beta(high: pd.DataFrame, low: pd.DataFrame, n: int = 18) -> pd.DataFrame:
    """RSRS 原始 beta：n 日 OLS(high ~ low) 斜率（非标准分变体）"""
    beta_df = pd.DataFrame(index=high.index, columns=high.columns, dtype=float)
    for sym in high.columns:
        h = high[sym].dropna()
        l = low[sym].reindex(h.index)
        beta_arr = np.full(len(h), np.nan)
        hv, lv = h.values, l.values
        for i in range(n - 1, len(h)):
            y = hv[i - n + 1:i + 1]
            xv = lv[i - n + 1:i + 1]
            if np.isnan(xv).any() or np.isnan(y).any():
                continue
            x_c = xv - xv.mean()
            denom = (x_c ** 2).sum()
            if denom == 0:
                continue
            beta_arr[i] = (x_c * (y - y.mean())).sum() / denom
        beta_df[sym] = pd.Series(beta_arr, index=h.index).reindex(high.index)
    return beta_df


def _r2_series(h: pd.Series, l: pd.Series, n: int) -> pd.Series:
    """与 beta 同窗口的回归 R² 序列"""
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


def calc_rsrs_right(high: pd.DataFrame, low: pd.DataFrame, n: int = 18, m: int = 600) -> pd.DataFrame:
    """光大 RSRS 右偏标准分：beta_norm × R² × beta

    beta_norm 用 shift(1) 的 m 日滚动均值/标准差（防未来函数，
    min_periods=2 短窗口即可出值）。
    """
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


# ---------------------------------------------------------------------------
# RRG 相对强度因子（西部证券研报口径，围绕 100 波动）
# ---------------------------------------------------------------------------

def calc_rs_ratio(close: pd.DataFrame, bench: pd.Series, ratio_w: int = 220) -> pd.DataFrame:
    """RS-Ratio = 100 × RS / SMA220(RS)，>100 表示相对基准上升

    半窗起算（min_periods=ratio_w//2）提前可用。bench 为基准收盘 Series。
    """
    close = close.reindex(bench.index).ffill()
    rs = close.div(bench, axis=0)
    return 100.0 * rs / rs.rolling(ratio_w, min_periods=ratio_w // 2).mean()


def calc_rs_mom(ratio: pd.DataFrame, mom_w: int = 60) -> pd.DataFrame:
    """RS-Momentum = 100 × RS-Ratio / SMA60(RS-Ratio)，领先 Ratio 转向"""
    return 100.0 * ratio / ratio.rolling(mom_w, min_periods=mom_w // 2).mean()


# ---------------------------------------------------------------------------
# SW 行业估值分位因子（pe_pct，0~1）
# ---------------------------------------------------------------------------

# ETF → SW L1 行业指数映射（估值数据 data/sw_val_<code>.csv）
ETF_TO_SW = {
    "512880.SH": "801790.SI",  # 证券 → 非银金融
    "512800.SH": "801780.SI",  # 银行
    "512690.SH": "801120.SI",  # 白酒 → 食品饮料
    "515170.SH": "801120.SI",  # 食品饮料
    "512010.SH": "801150.SI",  # 300医药 → 医药生物
    "512170.SH": "801150.SI",  # 医疗 → 医药生物
    "512980.SH": "801760.SI",  # 传媒
    "512480.SH": "801080.SI",  # 半导体 → 电子
    "515790.SH": "801730.SI",  # 光伏 → 电力设备
    "515030.SH": "801880.SI",  # 新能源车 → 汽车
    "512400.SH": "801050.SI",  # 有色金属
    "515220.SH": "801950.SI",  # 煤炭
    "512660.SH": "801740.SI",  # 军工 → 国防军工
    "515880.SH": "801770.SI",  # 通信
    "512200.SH": "801180.SI",  # 房地产
}


def load_sw_pe_pct(lookback: int = 750) -> pd.DataFrame:
    """加载 SW 行业 PE 滚动分位矩阵（date × etf_symbol，0~1）

    本地数据 data/sw_val_<sw_code>.csv（trade_date/pe/pb），
    逐行业计算 pe 在 lookback 日窗口的历史分位（含当日，无未来函数），
    再映射回 ETF 代码。缺数据文件跳过（对应列为 NaN）。
    """
    parts: Dict[str, pd.Series] = {}
    for etf, sw in ETF_TO_SW.items():
        path = DATA_DIR / f"sw_val_{sw}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, dtype={"trade_date": str})
        pe = pd.Series(
            pd.to_numeric(df["pe"], errors="coerce").values,
            index=pd.to_datetime(df["trade_date"], format="%Y%m%d"),
        ).sort_index()
        pct = pe.rolling(lookback, min_periods=250).apply(
            lambda w: (w <= w.iloc[-1]).mean(), raw=False
        )
        parts[etf] = pct
    if not parts:
        return pd.DataFrame()
    mat = pd.DataFrame(parts)
    mat.index.name = "date"
    return mat


# ---------------------------------------------------------------------------
# ETF 份额日变动率（申赎资金流，data/share_<symbol>.csv）
# ---------------------------------------------------------------------------

def load_share_chg(symbols: List[str], threshold_pct: float = 200.0) -> pd.DataFrame:
    """加载 ETF 份额日变动率矩阵（date × symbol，单位：万分比数值）

    本地数据 data/share_<symbol>.csv（ts_code/trade_date/fd_share，万份）。
    变动率 = fd_share.pct_change()（正 = 净申购、负 = 净赎回）。
    说明：ETF 份额披露为不定期快照（tushare fund_share），非每交易日都有，
    无披露日的变动率按 0 处理（未发生大额申赎的静默近似）——
    这与国泰君安申赎事件口径（大额事件驱动）兼容：只有真实披露的大幅
    变动才构成事件信号。
    缺文件 / 上市首日的列保持 NaN。threshold_pct 未使用，保留签名兼容。
    """
    parts: Dict[str, pd.Series] = {}
    for sym in symbols:
        path = DATA_DIR / f"share_{sym}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, dtype={"trade_date": str})
        if df.empty:
            continue
        s = pd.Series(
            pd.to_numeric(df["fd_share"], errors="coerce").values,
            index=pd.to_datetime(df["trade_date"], format="%Y%m%d"),
        ).sort_index()
        # 同日多条（更新）取最后一条
        s = s[~s.index.duplicated(keep="last")]
        chg = s.pct_change()
        # 首日 NaN；重新对齐全交易日历（无披露日 = 0 静默）
        parts[sym] = chg
    if not parts:
        return pd.DataFrame()
    mat = pd.DataFrame(parts)
    mat.index.name = "date"
    # 重采样到日频：披露日的变动保留，非披露日填 0（静默）
    mat = mat.resample("B").last().fillna(0.0)
    return mat


# ===========================================================================
# 二、表达式求值器
# ===========================================================================

class FactorEvaluator:
    """把 TOML 因子表达式求值为宽表矩阵（date × symbol）

    支持：
    - 字段：close / open / high / low / volume（+ 预注册因子 rsrs_right / rsrs_beta）
    - 函数：roc(x,n) / ts_return(x,n) / ma(x,n) / ts_zscore(x,n) /
            trend_score2(x,n) / rsrs_right([n[,m]]) / rsrs_beta([n]) / cs_zscore(x) /
            rsi(x,n) / bbands_zscore(x,n,k) / volatility(x,n) / atr(x,n)
    - 比较：> >= < <= == !=（NaN 比较结果为 False）
    - 四则：+ - * /；逻辑：and / or
    - 结果缓存（同表达式只算一次）；rsrs 高低价因子按 (n, m) 缓存

    用法：
        ev = FactorEvaluator(close, high, low, rsrs_n=18, rsrs_m=600)
        sig_buy = ev.eval("roc(close,1) >= -0.05")      # bool 宽表
        ranked  = ev.eval("cs_zscore(trend_score2(close,20))")  # float 宽表
    """

    def __init__(self, close, high=None, low=None, open_=None, volume=None,
                 rsrs_n: int = 18, rsrs_m: int = 600,
                 benchmark: Optional[pd.Series] = None,
                 sw_pe_pct: Optional[pd.DataFrame] = None,
                 share_chg: Optional[pd.DataFrame] = None):
        self.fields: Dict[str, pd.DataFrame] = {"close": close}
        for name, mat in (("high", high), ("low", low), ("open", open_), ("volume", volume)):
            if mat is not None:
                self.fields[name] = mat
        self.rsrs_n, self.rsrs_m = int(rsrs_n), int(rsrs_m)
        self.benchmark = benchmark          # RRG 基准（rs_ratio 需要）
        self.sw_pe_pct = sw_pe_pct          # SW 估值分位矩阵（pe_pct 需要）
        self.share_chg = share_chg          # ETF 份额日变动率矩阵（flow_state 需要）
        self._cache: Dict[str, pd.DataFrame] = {}
        self._rsrs_cache: Dict[tuple, pd.DataFrame] = {}
        self._beta_cache: Dict[int, pd.DataFrame] = {}
        self._rs_ratio_cache: Dict[tuple, pd.DataFrame] = {}
        self._rs_mom_cache: Dict[tuple, pd.DataFrame] = {}
        self._flow_cache: Dict[tuple, pd.DataFrame] = {}

    # ---- 对外接口 ----
    def eval(self, expr: str) -> pd.DataFrame:
        expr = expr.strip()
        if expr in self._cache:
            return self._cache[expr]
        tree = ast.parse(expr, mode="eval")
        result = self._eval(tree.body)
        if not isinstance(result, pd.DataFrame):
            # 标量常数等广播为 NaN 矩阵无意义，直接报错更安全
            raise ValueError(f"表达式 {expr!r} 结果不是矩阵（得到 {type(result).__name__}）")
        self._cache[expr] = result
        return result

    # ---- 内部递归 ----
    def _eval(self, node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self._eval(node.operand)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return self._eval(node.operand)
        if isinstance(node, ast.Name):
            return self._resolve_name(node.id)
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise ValueError(f"只支持单一比较: {ast.dump(node)}")
            left = self._eval(node.left)
            right = self._eval(node.comparators[0])
            op = type(node.ops[0]).__name__
            ops = {
                "Gt": lambda a, b: a > b, "GtE": lambda a, b: a >= b,
                "Lt": lambda a, b: a < b, "LtE": lambda a, b: a <= b,
                "Eq": lambda a, b: a == b, "NotEq": lambda a, b: a != b,
            }
            if op not in ops:
                raise ValueError(f"不支持的比较运算: {op}")
            return ops[op](left, right)
        if isinstance(node, ast.BinOp):
            left = self._eval(node.left)
            right = self._eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            raise ValueError(f"不支持的运算符: {type(node.op).__name__}")
        if isinstance(node, ast.BoolOp):
            values = [self._eval(v) for v in node.values]
            result = values[0]
            if isinstance(node.op, ast.And):
                for v in values[1:]:
                    result = result & v
            else:
                for v in values[1:]:
                    result = result | v
            return result
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError(f"只支持简单函数调用: {ast.dump(node)}")
            name = node.func.id
            args = [self._eval(a) for a in node.args]
            return self._call(name, args)
        raise ValueError(f"不支持的表达式节点: {ast.dump(node)}")

    def _resolve_name(self, name: str) -> pd.DataFrame:
        if name in self.fields:
            return self.fields[name]
        # 无参数因子名直接引用：rsrs_right / rsrs_beta / pe_pct（用默认参数）
        if name in ("rsrs_right", "rsrs_beta", "pe_pct", "rs_ratio", "rs_mom",
                    "share_chg"):
            return self._call(name, [])
        raise ValueError(f"未知字段或因子: {name}")

    def _call(self, name: str, args: list):
        # ---- RRG 相对强度因子（需要 benchmark）----
        if name == "rs_ratio":
            w = int(args[0]) if args else 220
            key = ("rs_ratio", w)
            if key not in self._rs_ratio_cache:
                if self.benchmark is None:
                    raise ValueError("rs_ratio 需要 benchmark（FactorEvaluator 构造时传入基准收盘 Series）")
                self._rs_ratio_cache[key] = calc_rs_ratio(self.fields["close"], self.benchmark, w)
            return self._rs_ratio_cache[key]
        if name == "rs_mom":
            w = int(args[0]) if args else 60
            key = ("rs_mom", w)
            if key not in self._rs_mom_cache:
                # rs_mom 依赖 rs_ratio（默认 220 窗口）
                ratio = self._call("rs_ratio", [])
                self._rs_mom_cache[key] = calc_rs_mom(ratio, w)
            return self._rs_mom_cache[key]

        # ---- SW 估值分位（pe_pct）----
        if name == "pe_pct":
            lookback = int(args[0]) if args else 750
            key = ("pe_pct", lookback)
            if key not in self._cache:
                if self.sw_pe_pct is None or self.sw_pe_pct.empty:
                    raise ValueError("pe_pct 需要 sw_pe_pct（构造 FactorEvaluator 时传入 load_sw_pe_pct() 结果）")
                self._cache[key] = self.sw_pe_pct.reindex(
                    self.fields["close"].index).ffill().reindex(columns=self.fields["close"].columns)
            return self._cache[key]

        # ---- 高低价因子（按参数缓存） ----
        if name in ("rsrs_right", "rsrs_beta"):
            # 参数必须是常数（int），把字段/表达式当参数是常见笔误
            for i, a in enumerate(args):
                if isinstance(a, pd.DataFrame):
                    raise ValueError(
                        f"{name}() 的参数必须是常数（如 rsrs_right(18, 600)），"
                        f"第 {i + 1} 个参数传入了字段/表达式。"
                        f"提示：{name} 直接使用 high/low 字段，无需传价格字段。"
                    )
            high, low = self.fields.get("high"), self.fields.get("low")
            if high is None or low is None:
                raise ValueError(
                    f"{name} 需要 high/low 字段：标的池含场外基金（.OF 净值，"
                    "无高低价）时不可用，请改用趋势类因子（trend_score2/ma/roc）"
                )
            # high==low（场外净值误当 high/low 填充）→ beta 恒 NaN，静默无信号
            common = high.index.intersection(low.index)
            if len(common) > 0:
                hh = high.loc[common].to_numpy(dtype=float)
                ll = low.loc[common].to_numpy(dtype=float)
                mask = ~(np.isnan(hh) | np.isnan(ll))
                if mask.any() and np.allclose(hh[mask], ll[mask]):
                    import warnings
                    warnings.warn(
                        f"{name} 检测到 high == low（场外净值数据？），"
                        "回归斜率将全为 NaN、信号恒不触发；"
                        "场外基金池请改用趋势类因子", stacklevel=3
                    )

        if name == "rsrs_right":
            n = int(args[0]) if len(args) >= 1 else self.rsrs_n
            m = int(args[1]) if len(args) >= 2 else self.rsrs_m
            key = ("rsrs_right", n, m)
            if key not in self._rsrs_cache:
                self._rsrs_cache[key] = calc_rsrs_right(high, low, n, m)
            return self._rsrs_cache[key]
        if name == "rsrs_beta":
            n = int(args[0]) if len(args) >= 1 else self.rsrs_n
            if n not in self._beta_cache:
                self._beta_cache[n] = calc_rsrs_beta(high, low, n)
            return self._beta_cache[n]

        # ---- 申赎资金流状态（需要 share_chg 数据）----
        if name == "flow_state":
            n = int(args[0]) if len(args) >= 1 else 5
            z = float(args[1]) if len(args) >= 2 else 3.0
            key = ("flow_state", n, z)
            if key not in self._flow_cache:
                if self.share_chg is None:
                    raise ValueError(
                        "flow_state 需要 share_chg（data/share_<symbol>.csv；"
                        "构造 FactorEvaluator 时传入 load_share_chg() 结果）"
                    )
                fs = flow_state(self.share_chg, n, z)
                # 对齐 close 的交易日历与列（share_chg 是 B 日历超集）
                close = self.fields["close"]
                fs = fs.reindex(close.index).reindex(columns=close.columns)
                self._flow_cache[key] = fs
            return self._flow_cache[key]
        if name == "share_chg":
            if self.share_chg is None:
                raise ValueError("share_chg 因子需要本地 data/share_<symbol>.csv（份额数据）")
            if "share_chg" not in self._cache:
                close = self.fields["close"]
                sc = self.share_chg.reindex(close.index).reindex(columns=close.columns)
                self._cache["share_chg"] = sc
            return self._cache["share_chg"]

        # ---- 一般因子 ----
        if name in ("roc", "ts_return"):
            x, n = args
            return roc(x, int(n))
        if name == "ma":
            x, n = args
            return ma(x, int(n))
        if name == "ts_zscore":
            x, n = args
            return ts_zscore(x, int(n))
        if name == "ts_rank":
            x, n = args
            return ts_rank(x, int(n))
        if name == "overnight_ret":
            x, n = args
            return overnight_ret(self.fields["open"], x, int(n))
        if name == "intraday_ret":
            x, n = args
            return intraday_ret(self.fields["open"], x, int(n))
        if name == "mom_decay":
            x = args[0]
            n = int(args[1]) if len(args) >= 2 else 250
            jump_w = int(args[2]) if len(args) >= 3 else 60
            return mom_decay(x, n, jump_w)
        if name == "concentration":
            w = int(args[0]) if args else 3
            n = int(args[1]) if len(args) >= 2 else 60
            return concentration(self.fields["volume"], w, n)
        if name == "trend_score2":
            x, n = args
            return calc_trend_score2(x, int(n))
        if name == "cs_zscore":
            (x,) = args
            return cs_zscore(x)
        if name == "rsi":
            x = args[0]
            n = int(args[1]) if len(args) >= 2 else 14
            return rsi(x, n)
        if name == "bbands_zscore":
            x = args[0]
            n = int(args[1]) if len(args) >= 2 else 20
            k = float(args[2]) if len(args) >= 3 else 2.0
            return bbands_zscore(x, n, k)
        if name == "volatility":
            x = args[0]
            n = int(args[1]) if len(args) >= 2 else 20
            return volatility(x, n)
        if name == "bias":
            x = args[0]
            n = int(args[1]) if len(args) >= 2 else 20
            return bias(x, n)
        if name == "ma_slope":
            x = args[0]
            n = int(args[1]) if len(args) >= 2 else 20
            return ma_slope(x, n)
        if name == "vol_ratio":
            n = int(args[0]) if len(args) >= 1 else 5
            volume = self.fields.get("volume")
            if volume is None:
                raise ValueError("vol_ratio 需要 volume 字段")
            return vol_ratio(volume, n)
        if name == "atr":
            x = args[0]
            n = int(args[1]) if len(args) >= 2 else 14
            high = self.fields.get("high")
            low = self.fields.get("low")
            close = self.fields.get("close")
            if high is None or low is None or close is None:
                raise ValueError("atr 需要 high/low/close 字段")
            return atr(high, low, close, n)
        raise ValueError(f"未知函数: {name}")


# ===========================================================================
# 三、组合绩效与信号（CAGR 口径）
# ===========================================================================

def stateful_signal(buy_ok: pd.DataFrame, sell_ok: pd.DataFrame) -> pd.DataFrame:
    """有状态信号（对齐 labx engine.py L120-126 语义）：
    当日 buy 触发→1，当日 sell 触发→0，其余 ffill 保持前状态"""
    sig = pd.DataFrame(np.where(buy_ok, 1.0, np.nan), index=buy_ok.index, columns=buy_ok.columns)
    sig = pd.DataFrame(np.where(sell_ok, 0.0, sig), index=buy_ok.index, columns=buy_ok.columns)
    return sig.ffill().fillna(0.0)


def calc_metrics(nav: pd.Series, n_trades: int) -> Dict[str, Any]:
    """组合绩效指标（CAGR 口径，与 labx/聚宽版可比）"""
    pr = nav.pct_change().dropna()
    n_days = len(pr)
    if n_days > 0 and nav.iloc[0] > 0:
        cagr = (nav.iloc[-1] / nav.iloc[0]) ** (252.0 / n_days) - 1.0
    else:
        cagr = 0.0
    vol = pr.std() * np.sqrt(250)
    mdd = (nav / nav.cummax() - 1).min()
    sharpe = cagr / vol if vol > 0 else 0.0
    total = nav.iloc[-1] - 1
    yearly = pr.groupby(pr.index.year).apply(lambda x: (1 + x).prod() - 1).round(4)
    monthly = pr.groupby([pr.index.year, pr.index.month]).apply(lambda x: (1 + x).prod() - 1)
    roll_ann = (1 + pr).rolling(252).apply(np.prod, raw=True) - 1
    return {
        "annual_return": cagr,
        "annual_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "total_return": total,
        "yearly": yearly.to_dict(),
        "n_rebalance": n_trades,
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


def calc_dd_period(nav: pd.Series) -> Dict[str, Any]:
    """最大回撤区间的起止日期与持续时间"""
    cummax = nav.cummax()
    dd = nav / cummax - 1
    trough_idx = dd.idxmin()
    peak_idx = dd.loc[:trough_idx][dd.loc[:trough_idx] >= 0].index[-1]
    recover = dd.loc[trough_idx:]
    recovered_idx = recover[recover >= 0].index[0] if (recover >= 0).any() else None
    fall_days = (trough_idx - peak_idx).days
    if recovered_idx is not None:
        total_days = (recovered_idx - peak_idx).days
        recover_str = recovered_idx.strftime("%Y-%m-%d")
    else:
        total_days = (nav.index[-1] - peak_idx).days
        recover_str = "未恢复"
    return {
        "peak": peak_idx.strftime("%Y-%m-%d"),
        "trough": trough_idx.strftime("%Y-%m-%d"),
        "recover": recover_str,
        "fall_days": fall_days,
        "total_days": total_days,
    }

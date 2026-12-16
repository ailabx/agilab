"""
因子表达式引擎（参考 tualpha 的矩阵式实现）

数据形态：每个字段是一个 DataFrame，索引为 trade_date，列为 symbol。
这样时序计算沿 axis=0，截面计算沿 axis=1，完全向量化，避免 groupby。
"""

import ast
from typing import Callable, Dict, Mapping

import numpy as np
import pandas as pd

# 模块级回归缓存，跨 ExpressionEngine 实例共享
_REGRESSION_CACHE: Dict[tuple, Dict[str, pd.DataFrame]] = {}


class ExpressionEngine:
    """表达式计算引擎"""

    def __init__(self):
        self.funcs: Dict[str, Callable] = self._build_funcs()

    # ============================================================
    # 1. 算子注册表
    # ============================================================
    def _build_funcs(self) -> Dict[str, Callable]:
        return {
            # ---------- 时序算子 ----------
            "ts_mean": self.ts_mean,
            "ts_std": self.ts_std,
            "ts_var": self.ts_var,
            "ts_max": self.ts_max,
            "ts_min": self.ts_min,
            "ts_sum": self.ts_sum,
            "ts_prod": self.ts_prod,
            "ts_product": self.ts_prod,
            "ts_return": self.ts_return,
            "ts_delay": self.ts_delay,
            "ts_delta": self.ts_delta,
            "ts_corr": self.ts_corr,
            "ts_cov": self.ts_cov,
            "ts_rank": self.ts_rank,
            "ts_zscore": self.ts_zscore,
            "ts_rsi": self.ts_rsi,
            "ts_atr": self.ts_atr,
            "ts_argmax": self.ts_argmax,
            "ts_argmin": self.ts_argmin,
            "ts_skew": self.ts_skew,
            "ts_kurt": self.ts_kurt,
            "ts_median": self.ts_median,
            "ts_quantile": self.ts_quantile,
            "ts_count": self.ts_count,
            "ts_ema": self.ts_ema,
            "ts_wma": self.ts_wma,
            "ts_max_drawdown": self.ts_max_drawdown,
            "ts_decay_linear": self.ts_decay_linear,
            "ts_slope": self.ts_slope,
            "ts_intercept": self.ts_intercept,
            "ts_rsquare": self.ts_rsquare,
            "ts_resi": self.ts_resi,
            "ts_mad": self.ts_mad,
            "ts_middle": self.ts_middle,
            "ts_reg": self.ts_reg,
            "ts_argmax_bar": self.ts_argmax_bar,
            "ts_argmin_bar": self.ts_argmin_bar,

            # ---------- 截面算子 ----------
            "cs_rank": self.cs_rank,
            "cs_zscore": self.cs_zscore,
            "cs_demean": self.cs_demean,
            "cs_scale": self.cs_scale,
            "cs_max": self.cs_max,
            "cs_min": self.cs_min,
            "cs_mean": self.cs_mean,
            "cs_median": self.cs_median,

            # ---------- 数学函数 ----------
            "abs": np.abs,
            "log": self._safe_log,
            "logabs": self._safe_logabs,
            "sign": np.sign,
            "sqrt": self._safe_sqrt,
            "power": self._safe_power,
            "signedpower": self._safe_signedpower,
            "clip": self._safe_clip,
            "round": self._safe_round,
            "const": self._const,
            "max": self.cs_max_bin,
            "min": self.cs_min_bin,
            "mean": self.cs_mean_bin,

            # ---------- 条件/逻辑 ----------
            "if": self._if,
            "where": self._if,
            "equal": self._equal,
            "valuewhen": self._valuewhen,
            "cross": self._cross,
            "longcross": self._longcross,

            # ---------- 技术指标 ----------
            "macd": self.macd,
            "macd_dif": self.macd_dif,
            "macd_dea": self.macd_dea,
            "kdj_k": self.kdj_k,
            "kdj_d": self.kdj_d,
            "kdj_j": self.kdj_j,
            "boll_upper": self.boll_upper,
            "boll_mid": self.boll_mid,
            "boll_lower": self.boll_lower,
            "boll_width": self.boll_width,
            "wr": self.wr,
            "bias": self.bias,
            "psy": self.psy,
            "psyma": self.psyma,
            "cci": self.cci,
            "cmo": self.cmo,
            "dmi_pdi": self.dmi_pdi,
            "dmi_mdi": self.dmi_mdi,
            "dmi_adx": self.dmi_adx,
            "dmi_adxr": self.dmi_adxr,
            "obv": self.obv,
            "vr": self.vr,
            "mfi": self.mfi,
            "emv": self.emv,
            "emvma": self.emvma,
            "trix": self.trix,
            "trima": self.trima,
            "dpo": self.dpo,
            "dpoma": self.dpoma,
            "brar": self.brar,
            "arbr": self.arbr,
            "mtm": self.mtm,
            "mtmma": self.mtmma,
            "rocma": self.rocma,
            "expma": self.expma,
            "expma2": self.expma2,
            "asi": self.asi,
            "asit": self.asit,
            "dif": self.dif,
            "dfma": self.dfma,
            "bollingerdiff": self.bollingerdiff,
            "dema": self.dema,
            "tema": self.tema,
            "kama": self.kama,
            "t3": self.t3,
            "ppo": self.ppo,
            "aroonosc": self.aroonosc,
            "adxr": self.adxr,
            "mass": self.mass,
            "massma": self.massma,
            "dma": self.dma,
            "sma": self.sma,
            "ema": self.ts_ema,
            "wma": self.ts_wma,
            "stochastic": self.stochastic,
            "roc": self.ts_return,
            "pct_change": self.ts_return,
            "returns": self.ts_return,
        }

    # ============================================================
    # 2. 数学/工具函数
    # ============================================================
    @staticmethod
    def _safe_log(x: pd.DataFrame) -> pd.DataFrame:
        return np.log(x.where(x > 0))

    @staticmethod
    def _safe_logabs(x: pd.DataFrame) -> pd.DataFrame:
        return np.log(x.abs().where(x.abs() > 0))

    @staticmethod
    def _safe_sqrt(x: pd.DataFrame) -> pd.DataFrame:
        return np.sqrt(x.where(x >= 0))

    @staticmethod
    def _safe_power(x: pd.DataFrame, n: float) -> pd.DataFrame:
        return np.power(x, n)

    @staticmethod
    def _safe_signedpower(x: pd.DataFrame, n: float) -> pd.DataFrame:
        return np.sign(x) * np.power(x.abs(), n)

    @staticmethod
    def _safe_clip(x: pd.DataFrame, lower: float, upper: float) -> pd.DataFrame:
        return x.clip(lower, upper)

    @staticmethod
    def _safe_round(x: pd.DataFrame, n: int = 2) -> pd.DataFrame:
        return x.round(n)

    @staticmethod
    def _const(x: pd.DataFrame) -> pd.DataFrame:
        last = x.iloc[-1]
        return pd.DataFrame(np.broadcast_to(last.to_numpy(), x.shape), index=x.index, columns=x.columns)

    @staticmethod
    def _if(condition, x, y) -> pd.DataFrame:
        # 确定参考 DataFrame
        ref = None
        for obj in (condition, x, y):
            if isinstance(obj, pd.DataFrame):
                ref = obj
                break
        if ref is None:
            raise ValueError("_if 至少需要一个 DataFrame 参数")
        if not isinstance(condition, pd.DataFrame):
            condition = pd.DataFrame(condition, index=ref.index, columns=ref.columns)
        if not isinstance(x, pd.DataFrame):
            x = pd.DataFrame(x, index=ref.index, columns=ref.columns)
        if not isinstance(y, pd.DataFrame):
            y = pd.DataFrame(y, index=ref.index, columns=ref.columns)
        return x.where(condition.astype(bool), y)

    @staticmethod
    def _equal(x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
        return x == y

    @staticmethod
    def _valuewhen(condition: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
        return y.where(condition.astype(bool))

    @staticmethod
    def _cross(x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
        return (x > y) & (x.shift(1) <= y.shift(1))

    @staticmethod
    def _longcross(x: pd.DataFrame, y: pd.DataFrame, n: int) -> pd.DataFrame:
        return (x > y) & (x.shift(1) <= y.shift(1)) & (x.shift(1) < y.shift(1)).rolling(n, min_periods=1).min().astype(bool)

    # 3. 时序函数
    # ============================================================
    @staticmethod
    def _rolling(x: pd.DataFrame, window: int, method: str) -> pd.DataFrame:
        rolling = x.rolling(window=window, min_periods=1)
        if method == "mean":
            return rolling.mean()
        if method == "std":
            return rolling.std()
        if method == "var":
            return rolling.var()
        if method == "max":
            return rolling.max()
        if method == "min":
            return rolling.min()
        if method == "sum":
            return rolling.sum()
        raise ValueError(f"未知滚动方法: {method}")

    def ts_mean(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return self._rolling(x, window, "mean")

    def ts_std(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return self._rolling(x, window, "std")

    def ts_var(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return self._rolling(x, window, "var")

    def ts_max(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return self._rolling(x, window, "max")

    def ts_min(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return self._rolling(x, window, "min")

    def ts_sum(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return self._rolling(x, window, "sum")

    def ts_prod(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return x.rolling(window=window, min_periods=1).apply(np.prod, raw=True)

    @staticmethod
    def ts_return(x: pd.DataFrame, window: int) -> pd.DataFrame:
        return x / x.shift(window) - 1.0

    @staticmethod
    def ts_delay(x: pd.DataFrame, window: int) -> pd.DataFrame:
        return x.shift(window)

    @staticmethod
    def ts_delta(x: pd.DataFrame, window: int) -> pd.DataFrame:
        return x.diff(window)

    def ts_corr(self, x: pd.DataFrame, y: pd.DataFrame, window: int) -> pd.DataFrame:
        return x.rolling(window=window, min_periods=1).corr(y)

    def ts_cov(self, x: pd.DataFrame, y: pd.DataFrame, window: int) -> pd.DataFrame:
        return x.rolling(window=window, min_periods=1).cov(y)

    def ts_rank(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        # 滚动窗口内，每天收盘价在窗口内的 percentile rank
        # rank = (count(<) + 0.5 * count(==)) / count
        arr = x.values
        n_dates, n_symbols = arr.shape
        ranked = np.empty_like(arr, dtype=float)
        ranked.fill(np.nan)
        for i in range(n_dates):
            start = max(0, i - window + 1)
            w = i - start + 1
            vals = arr[start:i + 1]
            last = arr[i]
            less = (vals < last).sum(axis=0)
            eq = (vals == last).sum(axis=0)
            ranked[i] = (less + 0.5 * eq) / w
        return pd.DataFrame(ranked, index=x.index, columns=x.columns)

    def ts_zscore(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        mean = self._rolling(x, window, "mean")
        std = self._rolling(x, window, "std")
        return (x - mean) / std

    def ts_rsi(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        delta = x.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        avg_gain = self._rolling(gain, window, "mean")
        avg_loss = self._rolling(loss, window, "mean")
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        return 100 - 100 / (1 + rs)

    def ts_atr(self, high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, window: int) -> pd.DataFrame:
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3]).groupby(level=0).max()
        return self._rolling(tr, window, "mean")

    def _rolling_agg(self, x: pd.DataFrame, window: int, method: str) -> pd.DataFrame:
        rolling = x.rolling(window=window, min_periods=1)
        if method == "skew":
            return rolling.skew()
        if method == "kurt":
            return rolling.kurt()
        if method == "median":
            return rolling.median()
        if method == "quantile":
            return rolling.quantile(0.5)
        raise ValueError(f"未知聚合方法: {method}")

    def ts_argmax(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        def _argmax_last(arr):
            return float(np.argmax(arr) - len(arr) + 1)
        return x.rolling(window=window, min_periods=1).apply(_argmax_last, raw=True, engine="cython")

    def ts_argmin(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        def _argmin_last(arr):
            return float(np.argmin(arr) - len(arr) + 1)
        return x.rolling(window=window, min_periods=1).apply(_argmin_last, raw=True, engine="cython")

    def ts_argmax_bar(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        def _argmax_bar(arr):
            return float(np.argmax(arr))
        return x.rolling(window=window, min_periods=1).apply(_argmax_bar, raw=True, engine="cython")

    def ts_argmin_bar(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        def _argmin_bar(arr):
            return float(np.argmin(arr))
        return x.rolling(window=window, min_periods=1).apply(_argmin_bar, raw=True, engine="cython")

    def ts_skew(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return self._rolling_agg(x, window, "skew")

    def ts_kurt(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return self._rolling_agg(x, window, "kurt")

    def ts_median(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return self._rolling_agg(x, window, "median")

    def ts_quantile(self, x: pd.DataFrame, window: int, q: float) -> pd.DataFrame:
        return x.rolling(window=window, min_periods=1).quantile(q)

    def ts_count(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return x.rolling(window=window, min_periods=1).count()

    def ts_ema(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return x.ewm(span=window, min_periods=1).mean()

    def ts_wma(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        weights = np.arange(1, window + 1)
        def _wma(arr):
            w = weights[-len(arr):]
            return np.dot(arr, w) / w.sum()
        return x.rolling(window=window, min_periods=1).apply(_wma, raw=True, engine="cython")

    def ts_max_drawdown(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        def _mdd(arr):
            cummax = np.maximum.accumulate(arr)
            return (arr[-1] - cummax[-1]) / cummax[-1]
        return x.rolling(window=window, min_periods=1).apply(_mdd, raw=True, engine="cython")

    def ts_decay_linear(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return self.ts_wma(x, window)

    def _compute_regression(self, x: pd.DataFrame, window: int):
        """计算滚动线性回归，缓存并返回 slope, intercept, r2, resi 四个 DataFrame（numpy 向量化）"""
        cache_key = (id(x), window)
        if cache_key not in _REGRESSION_CACHE:
            from numpy.lib.stride_tricks import sliding_window_view

            values = x.values  # shape: (dates, symbols)
            n_dates, n_symbols = values.shape

            # 每个窗口内做线性回归：y = slope * t + intercept, t = 0,..,window-1
            t = np.arange(window, dtype=float)
            t_mean = t.mean()
            t_centered = t - t_mean
            t_var = (t_centered ** 2).sum()

            # 对前面补 nan 使输出长度与 x 一致
            padded = np.vstack([np.full((window - 1, n_symbols), np.nan), values])
            # 构造滚动窗口 (dates, symbols, window)
            windows = sliding_window_view(padded, window, axis=0)  # shape: (n_dates, n_symbols, window)

            # 标记有效窗口：前 window-1 行无效，其余需要完整 window 个非 nan 点
            valid_count = np.sum(~np.isnan(windows), axis=2)
            valid = (np.arange(n_dates)[:, None] >= window - 1) & (valid_count >= window)

            # 避免 np.nanmean 在全 nan 窗口上触发警告：只在有效窗口上计算
            mean_y = np.full((n_dates, n_symbols), np.nan, dtype=float)
            mean_y[valid] = np.nanmean(windows[valid], axis=1)
            # cov = sum((y - mean_y[:,:,None]) * t_centered) = sum(y * t_centered) - mean_y * sum(t_centered)
            # sum(t_centered) = 0
            cov = np.full((n_dates, n_symbols), np.nan, dtype=float)
            cov[valid] = np.nansum(windows[valid] * t_centered, axis=1)
            slope = np.where(valid, cov / t_var, np.nan)

            intercept = np.where(valid, mean_y - slope * t_mean, np.nan)
            y_pred = np.where(valid, slope * (window - 1) + intercept, np.nan)

            # r2
            pred_all = slope[:, :, None] * t + intercept[:, :, None]
            ss_res = np.full((n_dates, n_symbols), np.nan, dtype=float)
            ss_tot = np.full((n_dates, n_symbols), np.nan, dtype=float)
            ss_res[valid] = np.nansum((windows[valid] - pred_all[valid]) ** 2, axis=1)
            ss_tot[valid] = np.nansum((windows[valid] - mean_y[valid][:, None]) ** 2, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                r2 = np.where(ss_tot != 0, 1 - ss_res / ss_tot, 0.0)
            r2 = np.where(valid, r2, np.nan)

            _REGRESSION_CACHE[cache_key] = {
                "slope": pd.DataFrame(slope, index=x.index, columns=x.columns),
                "intercept": pd.DataFrame(intercept, index=x.index, columns=x.columns),
                "r2": pd.DataFrame(r2, index=x.index, columns=x.columns),
                "resi": x - pd.DataFrame(y_pred, index=x.index, columns=x.columns),
            }
        return _REGRESSION_CACHE[cache_key]

    def ts_slope(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return self._compute_regression(x, window)["slope"]

    def ts_intercept(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return self._compute_regression(x, window)["intercept"]

    def ts_rsquare(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return self._compute_regression(x, window)["r2"]

    def ts_resi(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return self._compute_regression(x, window)["resi"]

    def ts_mad(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        def _mad(arr):
            mean = np.mean(arr)
            return np.mean(np.abs(arr - mean))
        return x.rolling(window=window, min_periods=1).apply(_mad, raw=True, engine="cython")

    def ts_middle(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return (self.ts_max(x, window) + self.ts_min(x, window)) / 2.0

    def ts_reg(self, x: pd.DataFrame, y: pd.DataFrame, window: int) -> pd.DataFrame:
        return self.ts_cov(x, y, window) / self.ts_var(y, window).replace(0.0, np.nan)

    # ============================================================
    # 4. 截面函数
    # ============================================================
    @staticmethod
    def cs_rank(x: pd.DataFrame) -> pd.DataFrame:
        return x.rank(axis=1, pct=True, na_option="keep")

    @staticmethod
    def cs_zscore(x: pd.DataFrame) -> pd.DataFrame:
        mean = x.mean(axis=1)
        std = x.std(axis=1)
        return x.sub(mean, axis=0).div(std, axis=0)

    @staticmethod
    def cs_demean(x: pd.DataFrame) -> pd.DataFrame:
        return x.sub(x.mean(axis=1), axis=0)

    @staticmethod
    def cs_scale(x: pd.DataFrame) -> pd.DataFrame:
        minimum = x.min(axis=1)
        maximum = x.max(axis=1)
        spread = (maximum - minimum).replace(0.0, np.nan)
        return x.sub(minimum, axis=0).div(spread, axis=0).mul(2.0).sub(1.0).fillna(0.0).where(x.notna())

    @staticmethod
    def cs_max(x: pd.DataFrame) -> pd.DataFrame:
        return x.max(axis=1)

    @staticmethod
    def cs_min(x: pd.DataFrame) -> pd.DataFrame:
        return x.min(axis=1)

    @staticmethod
    def cs_mean(x: pd.DataFrame) -> pd.DataFrame:
        return x.mean(axis=1)

    @staticmethod
    def cs_median(x: pd.DataFrame) -> pd.DataFrame:
        return x.median(axis=1)

    @staticmethod
    def cs_max_bin(x, y) -> pd.DataFrame:
        ref = x if isinstance(x, pd.DataFrame) else y
        return ref.where(x >= y, y)

    @staticmethod
    def cs_min_bin(x, y) -> pd.DataFrame:
        ref = x if isinstance(x, pd.DataFrame) else y
        return ref.where(x <= y, y)

    @staticmethod
    def cs_mean_bin(x, y) -> pd.DataFrame:
        return (pd.DataFrame(x) + pd.DataFrame(y)) / 2.0

    # ============================================================
    # 5. 技术指标
    # ============================================================
    def macd_dif(self, x: pd.DataFrame, short: int, long: int) -> pd.DataFrame:
        return x.ewm(span=short, adjust=False, min_periods=short).mean() - \
               x.ewm(span=long, adjust=False, min_periods=long).mean()

    def macd_dea(self, x: pd.DataFrame, short: int, long: int, signal: int) -> pd.DataFrame:
        dif = self.macd_dif(x, short, long)
        return dif.ewm(span=signal, adjust=False, min_periods=signal).mean()

    def macd(self, x: pd.DataFrame, short: int, long: int, signal: int) -> pd.DataFrame:
        dif = self.macd_dif(x, short, long)
        dea = dif.ewm(span=signal, adjust=False, min_periods=signal).mean()
        return (dif - dea) * 2.0

    def kdj_k(self, x: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, n: int, m1: int, m2: int) -> pd.DataFrame:
        lowest = low.rolling(n, min_periods=n).min()
        highest = high.rolling(n, min_periods=n).max()
        rsv = (x - lowest) / (highest - lowest).replace(0.0, np.nan) * 100
        return rsv.ewm(alpha=1/m1, adjust=False, min_periods=m1).mean()

    def kdj_d(self, x: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, n: int, m1: int, m2: int) -> pd.DataFrame:
        k = self.kdj_k(x, high, low, n, m1, m2)
        return k.ewm(alpha=1/m2, adjust=False, min_periods=m2).mean()

    def kdj_j(self, x: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, n: int, m1: int, m2: int) -> pd.DataFrame:
        k = self.kdj_k(x, high, low, n, m1, m2)
        d = self.kdj_d(x, high, low, n, m1, m2)
        return 3 * k - 2 * d

    def boll_mid(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return self.ts_mean(x, window)

    def boll_upper(self, x: pd.DataFrame, window: int, width: float) -> pd.DataFrame:
        return self.ts_mean(x, window) + width * self.ts_std(x, window)

    def boll_lower(self, x: pd.DataFrame, window: int, width: float) -> pd.DataFrame:
        return self.ts_mean(x, window) - width * self.ts_std(x, window)

    def boll_width(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return 4.0 * self.ts_std(x, window)

    def bollingerdiff(self, x: pd.DataFrame, mid: pd.DataFrame) -> pd.DataFrame:
        return 2.0 * (x - mid)

    def wr(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        high = self.ts_max(x, window)
        low = self.ts_min(x, window)
        return (high - x) / (high - low).replace(0.0, np.nan) * 100

    def bias(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        avg = self.ts_mean(x, window)
        return (x - avg) / avg.replace(0.0, np.nan) * 100

    def psy(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return (x.diff() > 0).astype(float).rolling(window, min_periods=1).mean() * 100

    def psyma(self, x: pd.DataFrame, window: int, m: int) -> pd.DataFrame:
        p = self.psy(x, window)
        return self.ts_mean(p, m)

    def cci(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        avg = self.ts_mean(x, window)
        deviation = self.ts_mad(x, window)
        return (x - avg) / (0.015 * deviation).replace(0.0, np.nan)

    def cmo(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        change = x.diff()
        gains = change.clip(lower=0).rolling(window, min_periods=1).sum()
        losses = (-change.clip(upper=0)).rolling(window, min_periods=1).sum()
        return (gains - losses) / (gains + losses).replace(0.0, np.nan) * 100

    def _dmi_core(self, x: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, window: int, smoothing: int):
        up, down = high.diff(), -low.diff()
        plus_dm = up.where((up > down) & (up > 0), 0.0)
        minus_dm = down.where((down > up) & (down > 0), 0.0)
        tr1 = high - low
        tr2 = (high - x.shift(1)).abs()
        tr3 = (low - x.shift(1)).abs()
        true_range = pd.DataFrame(np.maximum.reduce([tr1.to_numpy(), tr2.to_numpy(), tr3.to_numpy()]),
                                  index=x.index, columns=x.columns)
        atr = true_range.rolling(window, min_periods=1).sum()
        pdi = plus_dm.rolling(window, min_periods=1).sum() / atr.replace(0.0, np.nan) * 100
        mdi = minus_dm.rolling(window, min_periods=1).sum() / atr.replace(0.0, np.nan) * 100
        dx = (pdi - mdi).abs() / (pdi + mdi).replace(0.0, np.nan) * 100
        adx = dx.rolling(smoothing, min_periods=1).mean()
        adxr = (adx + adx.shift(smoothing)) / 2.0
        return pdi, mdi, adx, adxr

    def dmi_pdi(self, x: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, window: int, smoothing: int) -> pd.DataFrame:
        return self._dmi_core(x, high, low, window, smoothing)[0]

    def dmi_mdi(self, x: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, window: int, smoothing: int) -> pd.DataFrame:
        return self._dmi_core(x, high, low, window, smoothing)[1]

    def dmi_adx(self, x: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, window: int, smoothing: int) -> pd.DataFrame:
        return self._dmi_core(x, high, low, window, smoothing)[2]

    def dmi_adxr(self, x: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, window: int, smoothing: int) -> pd.DataFrame:
        return self._dmi_core(x, high, low, window, smoothing)[3]

    def obv(self, x: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
        return (np.sign(x.diff()).fillna(0.0) * volume).cumsum()

    def vr(self, x: pd.DataFrame, volume: pd.DataFrame, window: int) -> pd.DataFrame:
        change = x.diff()
        up = volume.where(change > 0, 0.0).rolling(window, min_periods=1).sum()
        down = volume.where(change < 0, 0.0).rolling(window, min_periods=1).sum()
        flat = volume.where(change == 0, 0.0).rolling(window, min_periods=1).sum()
        return (up + flat / 2) / (down + flat / 2).replace(0.0, np.nan) * 100

    def mfi(self, x: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, volume: pd.DataFrame, window: int) -> pd.DataFrame:
        typical = (x + high + low) / 3.0
        flow = typical * volume
        positive = flow.where(typical.diff() > 0, 0.0).rolling(window, min_periods=1).sum()
        negative = flow.where(typical.diff() < 0, 0.0).rolling(window, min_periods=1).sum()
        ratio = positive / negative.replace(0.0, np.nan)
        return 100 - 100 / (1 + ratio)

    def emv(self, x: pd.DataFrame, low: pd.DataFrame, volume: pd.DataFrame, window: int) -> pd.DataFrame:
        midpoint = (x + low) / 2.0
        box_ratio = volume / (x - low).replace(0.0, np.nan)
        emv = (midpoint - midpoint.shift(1)) / box_ratio.replace(0.0, np.nan)
        return emv.rolling(window, min_periods=1).mean()

    def emvma(self, x: pd.DataFrame, low: pd.DataFrame, volume: pd.DataFrame, window: int, m: int) -> pd.DataFrame:
        return self.ts_mean(self.emv(x, low, volume, window), m)

    def trix(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        first = x.ewm(span=window, adjust=False, min_periods=window).mean()
        second = first.ewm(span=window, adjust=False, min_periods=window).mean()
        third = second.ewm(span=window, adjust=False, min_periods=window).mean()
        return third.pct_change(fill_method=None) * 100

    def trima(self, x: pd.DataFrame, window: int, m: int) -> pd.DataFrame:
        t = self.trix(x, window)
        return self.ts_mean(t, m)

    def dpo(self, x: pd.DataFrame, window: int, offset: int, smooth: int) -> pd.DataFrame:
        return x.shift(offset) - self.ts_mean(x, window)

    def dpoma(self, x: pd.DataFrame, window: int, offset: int, smooth: int) -> pd.DataFrame:
        return self.ts_mean(self.dpo(x, window, offset, 1), smooth)

    def brar(self, x: pd.DataFrame, close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, window: int) -> pd.DataFrame:
        numerator = (high - close.shift(1)).clip(lower=0).rolling(window, min_periods=1).sum()
        denominator = (close.shift(1) - low).clip(lower=0).rolling(window, min_periods=1).sum()
        return numerator / denominator.replace(0.0, np.nan) * 100

    def arbr(self, x: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, window: int) -> pd.DataFrame:
        numerator = (high - x).rolling(window, min_periods=1).sum()
        denominator = (x - low).rolling(window, min_periods=1).sum()
        return numerator / denominator.replace(0.0, np.nan) * 100

    def mtm(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return x - x.shift(window)

    def mtmma(self, x: pd.DataFrame, window: int, m: int) -> pd.DataFrame:
        return self.ts_mean(self.mtm(x, window), m)

    def rocma(self, x: pd.DataFrame, window: int, m: int) -> pd.DataFrame:
        return self.ts_mean(self.ts_return(x, window), m)

    def expma(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return self.ts_ema(x, window)

    def expma2(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return self.ts_ema(x, window)

    def asi(self, x: pd.DataFrame, close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, window: int) -> pd.DataFrame:
        previous = close.shift(1)
        a = (high - previous).abs()
        b = (low - previous).abs()
        c = (high - low).abs()
        r = pd.DataFrame(np.maximum.reduce([a.to_numpy(), b.to_numpy(), c.to_numpy()]), index=x.index, columns=x.columns)
        si = (close - previous + 0.5 * (close - x) + 0.25 * (previous - x.shift(1))) / r.replace(0.0, np.nan)
        return si.rolling(window, min_periods=1).sum()

    def asit(self, x: pd.DataFrame, close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, window: int, m: int) -> pd.DataFrame:
        return self.ts_mean(self.asi(x, close, high, low, window), m)

    def dif(self, x: pd.DataFrame, n1: int, n2: int) -> pd.DataFrame:
        return self.ts_mean(x, n1) - self.ts_mean(x, n2)

    def dfma(self, x: pd.DataFrame, n1: int, n2: int, m: int) -> pd.DataFrame:
        return self.ts_mean(self.dif(x, n1, n2), m)

    def dema(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        ema = x.ewm(span=window, adjust=False, min_periods=window).mean()
        ema2 = ema.ewm(span=window, adjust=False, min_periods=window).mean()
        return 2 * ema - ema2

    def tema(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        e1 = x.ewm(span=window, adjust=False, min_periods=window).mean()
        e2 = e1.ewm(span=window, adjust=False, min_periods=window).mean()
        e3 = e2.ewm(span=window, adjust=False, min_periods=window).mean()
        return 3 * e1 - 3 * e2 + e3

    def kama(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        change = (x - x.shift(window)).abs()
        volatility = x.diff().abs().rolling(window, min_periods=window).sum()
        efficiency = (change / volatility).clip(0.0, 1.0)
        smoothing = (efficiency * (2 / 3 - 2 / 31) + 2 / 31) ** 2
        values = x.to_numpy(dtype=float)
        weights = smoothing.to_numpy(dtype=float)
        output = np.full(values.shape, np.nan, dtype=float)
        if len(x):
            output[0] = values[0]
        for row in range(1, len(x)):
            prior = output[row - 1]
            prior = np.where(np.isfinite(prior), prior, values[row - 1])
            output[row] = prior + weights[row] * (values[row] - prior)
        result = pd.DataFrame(output, index=x.index, columns=x.columns)
        return result.where(efficiency.notna())

    def t3(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        e = x
        for _ in range(6):
            e = e.ewm(span=window, adjust=False, min_periods=window).mean()
        v = 0.7
        e1 = x.ewm(span=window, adjust=False, min_periods=window).mean()
        e2 = e1.ewm(span=window, adjust=False, min_periods=window).mean()
        e3 = e2.ewm(span=window, adjust=False, min_periods=window).mean()
        e4 = e3.ewm(span=window, adjust=False, min_periods=window).mean()
        e5 = e4.ewm(span=window, adjust=False, min_periods=window).mean()
        e6 = e5.ewm(span=window, adjust=False, min_periods=window).mean()
        return (-(v**3) * e6 + (3 * v**2 + 3 * v**3) * e5 +
                (-6 * v**2 - 3 * v - 3 * v**3) * e4 +
                (1 + 3 * v + v**3 + 3 * v**2) * e3)

    def ppo(self, x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
        return (x - y) / y.replace(0.0, np.nan) * 100

    def aroonosc(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        high_age = window - 1 - self.ts_argmax_bar(x, window)
        low_age = window - 1 - self.ts_argmin_bar(x, window)
        return (low_age - high_age) / window * 100

    def adxr(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        return (x + x.shift(window)) / 2.0

    def mass(self, x: pd.DataFrame, low: pd.DataFrame, n1: int, n2: int) -> pd.DataFrame:
        spread = x - low
        first = spread.ewm(span=n1, adjust=False, min_periods=n1).mean()
        ratio = first / first.ewm(span=n1, adjust=False, min_periods=n1).mean().replace(0.0, np.nan)
        return ratio.rolling(n2, min_periods=n2).sum()

    def massma(self, x: pd.DataFrame, low: pd.DataFrame, n1: int, n2: int, m: int) -> pd.DataFrame:
        return self.ts_mean(self.mass(x, low, n1, n2), m)

    def dma(self, x: pd.DataFrame, alpha: pd.DataFrame) -> pd.DataFrame:
        if np.isscalar(alpha):
            value = float(alpha)
            return x.ewm(alpha=value, adjust=False).mean()
        weights = alpha.to_numpy(dtype=float)
        values = x.to_numpy(dtype=float)
        output = np.full(values.shape, np.nan, dtype=float)
        for row in range(len(x)):
            if row == 0:
                output[row] = values[row]
            else:
                w = weights[row]
                output[row] = w * values[row] + (1 - w) * output[row - 1]
        return pd.DataFrame(output, index=x.index, columns=x.columns)

    def sma(self, x: pd.DataFrame, window: int, weight: float) -> pd.DataFrame:
        alpha = weight / window
        if not 0 < alpha <= 1:
            raise ValueError("SMA requires 0 < M/N <= 1")
        return x.ewm(alpha=alpha, adjust=False, min_periods=window).mean()

    def stochastic(self, x: pd.DataFrame, window: int) -> pd.DataFrame:
        low = self.ts_min(x, window)
        high = self.ts_max(x, window)
        return (x - low) / (high - low).replace(0.0, np.nan) * 100

    # ============================================================
    # 6. 表达式解析与执行
    # ============================================================
    def estimate_lookback(self, expr: str) -> int:
        try:
            tree = ast.parse(expr, mode="eval")
        except Exception:
            return 1

        def _lookback(node) -> int:
            if isinstance(node, ast.Call):
                is_ts = isinstance(node.func, ast.Name) and node.func.id.startswith("ts_")
                child_lb = max((_lookback(a) for a in node.args), default=0)
                if not is_ts:
                    return child_lb
                window = 0
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, int):
                        window = max(window, arg.value)
                return child_lb + window
            if isinstance(node, (ast.BinOp, ast.UnaryOp)):
                return 0
            if isinstance(node, ast.Constant):
                return 0
            if isinstance(node, ast.Name):
                return 0
            return 0

        return max(_lookback(tree.body), 1)

    def eval(self, expr: str, inputs: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        def _eval_value(node):
            if isinstance(node, ast.Constant):
                return node.value
            raise ValueError(f"字面量只支持 Constant: {ast.dump(node)}")

        def _broadcast(value):
            template = next(iter(inputs.values()))
            return pd.DataFrame(value, index=template.index, columns=template.columns)

        def _eval(node):
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.Name):
                if node.id in inputs:
                    return inputs[node.id]
                raise ValueError(f"未知字段: {node.id}")
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                return -_eval(node.operand)
            if isinstance(node, ast.BinOp):
                left = _eval(node.left)
                right = _eval(node.right)
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    return left / right
                if isinstance(node.op, ast.FloorDiv):
                    return left // right
                if isinstance(node.op, ast.Pow):
                    return left ** right
                if isinstance(node.op, ast.Mod):
                    return left % right
                raise ValueError(f"不支持的运算符: {node.op}")
            if isinstance(node, ast.Compare):
                left = _eval(node.left)
                if len(node.ops) != 1 or len(node.comparators) != 1:
                    raise ValueError("只支持单一比较运算")
                op = node.ops[0]
                right = _eval(node.comparators[0])
                if isinstance(op, ast.Gt):
                    return left > right
                if isinstance(op, ast.Lt):
                    return left < right
                if isinstance(op, ast.GtE):
                    return left >= right
                if isinstance(op, ast.LtE):
                    return left <= right
                if isinstance(op, ast.Eq):
                    return left == right
                if isinstance(op, ast.NotEq):
                    return left != right
                raise ValueError(f"不支持的比较运算符: {op}")
            if isinstance(node, ast.BoolOp):
                values = [_eval(v) for v in node.values]
                if isinstance(node.op, ast.And):
                    result = values[0]
                    for v in values[1:]:
                        result = result & v
                    return result
                if isinstance(node.op, ast.Or):
                    result = values[0]
                    for v in values[1:]:
                        result = result | v
                    return result
                raise ValueError(f"不支持的逻辑运算符: {node.op}")
            if isinstance(node, ast.Call):
                func_name = node.func.id
                if func_name not in self.funcs:
                    raise ValueError(f"未知函数: {func_name}")
                args = []
                for a in node.args:
                    if isinstance(a, ast.Constant):
                        args.append(_eval_value(a))
                    else:
                        args.append(_eval(a))
                return self.funcs[func_name](*args)
            raise ValueError(f"不支持的表达式节点: {ast.dump(node)}")

        tree = ast.parse(expr, mode="eval")
        return _eval(tree.body)


if __name__ == "__main__":
    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    symbols = ["000001.SZ", "000002.SZ"]
    np.random.seed(0)

    close = pd.DataFrame(np.random.rand(len(dates), len(symbols)) + 10, index=dates, columns=symbols)
    inputs = {"close": close}

    engine = ExpressionEngine()
    ma5 = engine.eval("ts_mean(close, 5)", inputs)
    rev5 = engine.eval("-ts_return(close, 5)", inputs)
    print(ma5.head())
    print(rev5.head())

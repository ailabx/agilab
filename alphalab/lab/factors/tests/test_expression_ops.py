"""表达式引擎算子严格单元测试。

背景：2026-11-17 发现的轴向 bug——`.T.rolling()` 在 (date×symbol) 布局下
沿 symbol 轴滚动，60 处算子全部算错（重构时丢失了第一版 ops 的测试）。
本测试套件确保每个时序算子严格沿时间轴滚动，杜绝轴向回归。

测试策略（三层）：
1. **参考实现对照**：合成数据上，算子输出逐值等于裸 pandas/手算参考
   （参考实现直接写死语义，不经过被测代码的任何路径）
2. **轴向哨兵**：构造"A 列递增、B 列递减"的相反走势数据——若算子沿
   symbol 轴滚动，A/B 会互相污染（输出值相同或出现镜像）；沿时间轴滚动
   则 A、B 各自独立。这是防轴向回归的特异性检查
3. **NaN 传播**：B 列上市晚 30 天（前 30 行 NaN），确保 NaN 不跨列传染
   （A 列结果与无 NaN 场景完全一致——横向污染的另一个哨兵）

运行：python -m pytest alphalab/lab/factors/tests/test_expression_ops.py -v
      或直接 python alphalab/lab/factors/tests/test_expression_ops.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alphalab.lab.factors.expression import ExpressionEngine


# ---------------------------------------------------------------------------
# 测试数据：确定性合成 + 轴向哨兵设计
# ---------------------------------------------------------------------------
N = 60


def make_close(seed: int = 7) -> pd.DataFrame:
    """4 列：A 单调涨 / B 单调跌（轴向哨兵）/ C 周期 / D 晚 30 天上市"""
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2021-01-04", periods=N, freq="B")
    a = np.linspace(100, 130, N)                      # 单调涨
    b = np.linspace(100, 70, N)                       # 单调跌（与 A 相反）
    c = 100 + 5 * np.sin(np.arange(N) / 5.0)          # 周期波动
    d = 100 + rng.randn(N).cumsum() * 0.5
    df = pd.DataFrame({"A": a, "B": b, "C": c, "D": d}, index=dates)
    df.iloc[:30, 3] = np.nan                          # D 前 30 天 NaN
    return df


def make_volume(close: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    return close * (1 + 0.5 * rng.rand(*close.shape)) + rng.randn(*close.shape) * 100


class TestRollingBasics(unittest.TestCase):
    """核心滚动算子：逐值对照参考实现 + 轴向哨兵。"""

    @classmethod
    def setUpClass(cls):
        cls.close = make_close()
        cls.volume = make_volume(make_close())
        cls.engine = ExpressionEngine()

    def _assert_frame_equal(self, got, exp, msg="", check_like=True):
        np.testing.assert_allclose(
            got.values, exp.values, rtol=1e-10, atol=1e-12, err_msg=msg)

    def test_ts_mean(self):
        got = self.engine.eval("ts_mean(close, 5)", {"close": self.close})
        exp = self.close.rolling(5, min_periods=1).mean()
        self._assert_frame_equal(got, exp, "ts_mean 应等于逐列滚动均值")

    def test_ts_std(self):
        got = self.engine.eval("ts_std(close, 5)", {"close": self.close})
        exp = self.close.rolling(5, min_periods=1).std()
        self._assert_frame_equal(got, exp, "ts_std 应等于逐列滚动标准差")

    def test_ts_var(self):
        got = self.engine.eval("ts_var(close, 5)", {"close": self.close})
        exp = self.close.rolling(5, min_periods=1).var()
        self._assert_frame_equal(got, exp)

    def test_ts_sum(self):
        got = self.engine.eval("ts_sum(close, 5)", {"close": self.close})
        exp = self.close.rolling(5, min_periods=1).sum()
        self._assert_frame_equal(got, exp)

    def test_ts_max(self):
        got = self.engine.eval("ts_max(close, 5)", {"close": self.close})
        exp = self.close.rolling(5, min_periods=1).max()
        self._assert_frame_equal(got, exp)

    def test_ts_min(self):
        got = self.engine.eval("ts_min(close, 5)", {"close": self.close})
        exp = self.close.rolling(5, min_periods=1).min()
        self._assert_frame_equal(got, exp)

    def test_ts_median(self):
        got = self.engine.eval("ts_median(close, 5)", {"close": self.close})
        exp = self.close.rolling(5, min_periods=1).median()
        self._assert_frame_equal(got, exp)

    def test_ts_skew(self):
        got = self.engine.eval("ts_skew(close, 10)", {"close": self.close})
        exp = self.close.rolling(10, min_periods=1).skew()
        self._assert_frame_equal(got, exp)

    def test_ts_kurt(self):
        got = self.engine.eval("ts_kurt(close, 10)", {"close": self.close})
        exp = self.close.rolling(10, min_periods=1).kurt()
        self._assert_frame_equal(got, exp)

    def test_ts_quantile(self):
        got = self.engine.eval("ts_quantile(close, 5, 0.75)", {"close": self.close})
        exp = self.close.rolling(5, min_periods=1).quantile(0.75)
        self._assert_frame_equal(got, exp)

    def test_ts_ema(self):
        got = self.engine.eval("ts_ema(close, 5)", {"close": self.close})
        exp = self.close.ewm(span=5, min_periods=1).mean()
        self._assert_frame_equal(got, exp)

    def test_ts_count(self):
        got = self.engine.eval("ts_count(close, 40)", {"close": self.close})
        exp = self.close.rolling(40, min_periods=1).count()
        self._assert_frame_equal(got, exp)
        # D 列前 30 天 NaN：第 40 行计数应为 10（40-30）
        self.assertEqual(got["D"].iloc[39], 10.0)
        # A 列无 NaN：第 39 行计数应为 40
        self.assertEqual(got["A"].iloc[39], 40.0)

    def test_ts_wma(self):
        got = self.engine.eval("ts_wma(close, 5)", {"close": self.close})
        w = np.arange(1, 6)
        exp = self.close.rolling(5, min_periods=1).apply(
            lambda arr: np.dot(arr, w[-len(arr):]) / w[-len(arr):].sum(), raw=True)
        self._assert_frame_equal(got, exp)

    def test_ts_prod(self):
        got = self.engine.eval("ts_prod(close, 3)", {"close": self.close})
        exp = self.close.rolling(3, min_periods=1).apply(np.prod, raw=True)
        self._assert_frame_equal(got, exp)

    def test_ts_mad(self):
        got = self.engine.eval("ts_mad(close, 5)", {"close": self.close})
        def _mad(arr):
            return np.mean(np.abs(arr - np.mean(arr)))
        exp = self.close.rolling(5, min_periods=1).apply(_mad, raw=True)
        self._assert_frame_equal(got, exp)

    def test_ts_zscore(self):
        got = self.engine.eval("ts_zscore(close, 10)", {"close": self.close})
        m = self.close.rolling(10, min_periods=1).mean()
        s = self.close.rolling(10, min_periods=1).std()
        exp = (self.close - m) / s
        self._assert_frame_equal(got, exp)

    def test_ts_max_drawdown(self):
        got = self.engine.eval("ts_max_drawdown(close, 20)", {"close": self.close})
        def _mdd(arr):
            cummax = np.maximum.accumulate(arr)
            return (arr[-1] - cummax[-1]) / cummax[-1]
        exp = self.close.rolling(20, min_periods=1).apply(_mdd, raw=True)
        self._assert_frame_equal(got, exp)


class TestShiftLike(unittest.TestCase):
    """shift/diff 族（天然轴向安全，确认未被破坏）。"""

    @classmethod
    def setUpClass(cls):
        cls.close = make_close()
        cls.engine = ExpressionEngine()

    def test_ts_delay(self):
        got = self.engine.eval("ts_delay(close, 5)", {"close": self.close})
        exp = self.close.shift(5)
        np.testing.assert_allclose(got.values, exp.values, equal_nan=True)

    def test_ts_delta(self):
        got = self.engine.eval("ts_delta(close, 3)", {"close": self.close})
        exp = self.close.diff(3)
        np.testing.assert_allclose(got.values, exp.values, equal_nan=True)

    def test_ts_return(self):
        got = self.engine.eval("ts_return(close, 5)", {"close": self.close})
        exp = self.close / self.close.shift(5) - 1.0
        np.testing.assert_allclose(got.values, exp.values, equal_nan=True)

    def test_roc_alias(self):
        got = self.engine.eval("roc(close, 5)", {"close": self.close})
        exp = self.close / self.close.shift(5) - 1.0
        np.testing.assert_allclose(got.values, exp.values, equal_nan=True)

    def test_ts_argmax(self):
        # A 单调涨：满窗后窗口内最大值=最后一个 → argmax_last 恒 0
        got = self.engine.eval("ts_argmax(close, 5)", {"close": self.close})
        self.assertTrue((got["A"].iloc[5:] == 0).all())
        # B 单调跌：满窗后窗口内最大值=第一个 → argmax_last = -(window-1) = -4
        # （前 4 个不满窗：0/-1/-2/-3 递进）
        self.assertTrue((got["B"].iloc[5:] == -4).all())
        # B 列前 4 个预热值应精确递进
        np.testing.assert_array_equal(got["B"].iloc[:4].values, [0, -1, -2, -3])


class TestPairOps(unittest.TestCase):
    """双输入算子（corr/cov）——轴向 bug 的重灾区。"""

    @classmethod
    def setUpClass(cls):
        cls.close = make_close()
        cls.volume = make_volume(make_close())
        cls.engine = ExpressionEngine()

    def test_ts_corr(self):
        got = self.engine.eval(
            "ts_corr(close, volume, 10)", {"close": self.close, "volume": self.volume})
        exp = pd.DataFrame(
            {c: self.close[c].rolling(10, min_periods=1).corr(self.volume[c])
             for c in self.close.columns},
            index=self.close.index)
        np.testing.assert_allclose(
            got.values, exp.values, rtol=1e-10, equal_nan=True,
            err_msg="ts_corr 应为逐列时序滚动相关")

    def test_ts_corr_identity(self):
        # 自相关恒等于 1（满窗口后）
        got = self.engine.eval(
            "ts_corr(close, close, 10)", {"close": self.close, "volume": self.volume})
        full = got.iloc[10:]
        self.assertTrue(np.allclose(full["A"].values, 1.0))
        self.assertTrue(np.allclose(full["B"].values, 1.0))

    def test_ts_corr_opposite(self):
        # 轴向哨兵：A 涨 B 跌。若沿 symbol 轴滚动，A/B 值会互相污染。
        # 逐列时序相关下：A 与反向序列的相关应与 B 与自身反向的相关
        # 有不同的具体数值（各自独立计算）
        close = self.close[["A", "B"]]
        anti = close.copy()
        anti["A"] = -close["A"]  # A 的反序列
        got = self.engine.eval(
            "ts_corr(close, anti, 10)", {"close": close, "anti": anti})
        self.assertTrue(np.allclose(got["A"].iloc[10:], -1.0), "A 与 -A 相关应恒 -1")
        self.assertTrue(np.allclose(got["B"].iloc[10:], 1.0), "B 与 -A 无关")

    def test_ts_cov(self):
        got = self.engine.eval(
            "ts_cov(close, volume, 10)", {"close": self.close, "volume": self.volume})
        exp = pd.DataFrame(
            {c: self.close[c].rolling(10, min_periods=1).cov(self.volume[c])
             for c in self.close.columns},
            index=self.close.index)
        np.testing.assert_allclose(
            got.values, exp.values, rtol=1e-10, equal_nan=True)

    def test_ts_reg(self):
        got = self.engine.eval(
            "ts_reg(close, volume, 10)", {"close": self.close, "volume": self.volume})
        cov = pd.DataFrame(
            {c: self.close[c].rolling(10, min_periods=1).cov(self.volume[c])
             for c in self.close.columns}, index=self.close.index)
        var = pd.DataFrame(
            {c: self.volume[c].rolling(10, min_periods=1).var()
             for c in self.close.columns}, index=self.close.index)
        exp = cov / var.replace(0.0, np.nan)
        np.testing.assert_allclose(
            got.values, exp.values, rtol=1e-8, equal_nan=True)


class TestTechIndicators(unittest.TestCase):
    """技术指标（修复重灾区）：对照裸 pandas 参考实现。"""

    @classmethod
    def setUpClass(cls):
        cls.close = make_close()
        cls.engine = ExpressionEngine()

    def test_macd_dif(self):
        got = self.engine.eval("macd_dif(close, 12, 26)", {"close": self.close})
        exp = (self.close.ewm(span=12, adjust=False, min_periods=12).mean()
               - self.close.ewm(span=26, adjust=False, min_periods=26).mean())
        np.testing.assert_allclose(
            got.values, exp.values, rtol=1e-10, equal_nan=True)

    def test_psy(self):
        got = self.engine.eval("psy(close, 12)", {"close": self.close})
        exp = (self.close.diff() > 0).astype(float).rolling(12, min_periods=1).mean() * 100
        np.testing.assert_allclose(got.values, exp.values, equal_nan=True)
        # A 单调涨 → psy 恒 100
        self.assertTrue(np.allclose(got["A"].iloc[12:], 100.0))
        # B 单调跌 → psy 恒 0
        self.assertTrue(np.allclose(got["B"].iloc[12:], 0.0))

    def test_cmo(self):
        got = self.engine.eval("cmo(close, 5)", {"close": self.close})
        change = self.close.diff()
        gains = change.clip(lower=0).rolling(5, min_periods=1).sum()
        losses = (-change.clip(upper=0)).rolling(5, min_periods=1).sum()
        exp = (gains - losses) / (gains + losses).replace(0.0, np.nan) * 100
        np.testing.assert_allclose(got.values, exp.values, equal_nan=True)
        # A 单调涨 → CMO 恒 100
        self.assertTrue(np.allclose(got["A"].iloc[6:], 100.0))

    def test_kdj_k_lowest(self):
        # kdj 的核心依赖 rolling min/max——验证最低价序列正确
        low = self.close * 0.98
        high = self.close * 1.02
        got = self.engine.eval(
            "kdj_k(close, high, low, 9, 3, 3)",
            {"close": self.close, "high": high, "low": low})
        # 参考实现
        lowest = low.rolling(9, min_periods=9).min()
        highest = high.rolling(9, min_periods=9).max()
        rsv = (self.close - lowest) / (highest - lowest).replace(0.0, np.nan) * 100
        exp = rsv.ewm(alpha=1/3, adjust=False, min_periods=3).mean()
        np.testing.assert_allclose(
            got.values, exp.values, rtol=1e-10, equal_nan=True)

    def test_dmi_adx(self):
        high = self.close * 1.02
        low = self.close * 0.98
        got = self.engine.eval(
            "dmi_adx(close, high, low, 14, 14)",
            {"close": self.close, "high": high, "low": low})
        # 参考实现
        up, down = high.diff(), -low.diff()
        plus_dm = up.where((up > down) & (up > 0), 0.0)
        minus_dm = down.where((down > up) & (down > 0), 0.0)
        tr1 = high - low
        tr2 = (high - self.close.shift(1)).abs()
        tr3 = (low - self.close.shift(1)).abs()
        tr = pd.DataFrame(np.maximum.reduce(
            [tr1.to_numpy(), tr2.to_numpy(), tr3.to_numpy()]),
            index=self.close.index, columns=self.close.columns)
        atr = tr.rolling(14, min_periods=1).sum()
        pdi = plus_dm.rolling(14, min_periods=1).sum() / atr.replace(0.0, np.nan) * 100
        mdi = minus_dm.rolling(14, min_periods=1).sum() / atr.replace(0.0, np.nan) * 100
        dx = (pdi - mdi).abs() / (pdi + mdi).replace(0.0, np.nan) * 100
        exp = dx.rolling(14, min_periods=1).mean()
        np.testing.assert_allclose(
            got.values, exp.values, rtol=1e-8, equal_nan=True)

    def test_trix(self):
        got = self.engine.eval("trix(close, 12)", {"close": self.close})
        first = self.close.ewm(span=12, adjust=False, min_periods=12).mean()
        second = first.ewm(span=12, adjust=False, min_periods=12).mean()
        third = second.ewm(span=12, adjust=False, min_periods=12).mean()
        exp = third.pct_change(fill_method=None) * 100
        np.testing.assert_allclose(
            got.values, exp.values, rtol=1e-10, equal_nan=True)


class TestAxisSentinel(unittest.TestCase):
    """轴向回归哨兵：专门检测"沿 symbol 轴滚动"的复发。

    设计：两列完全独立的随机游走（不同种子）。任何沿 symbol 轴滚动的
    算子都会让两列互相污染（输出不再独立）；沿时间轴滚动则两列各自
    与"单列单独计算"的结果逐值一致。
    """

    @classmethod
    def setUpClass(cls):
        n = 80
        dates = pd.date_range("2021-01-04", periods=n, freq="B")
        rng1 = np.random.RandomState(1)
        rng2 = np.random.RandomState(2)
        cls.solo_a = pd.DataFrame(
            {"A": 100 + rng1.randn(n).cumsum()}, index=dates)
        cls.solo_b = pd.DataFrame(
            {"B": 100 + rng2.randn(n).cumsum()}, index=dates)
        cls.pair = pd.concat([cls.solo_a, cls.solo_b], axis=1)
        cls.engine = ExpressionEngine()

    def _check(self, expr):
        got_pair = self.engine.eval(expr, {"close": self.pair})
        got_a = self.engine.eval(expr, {"close": self.solo_a})
        got_b = self.engine.eval(expr, {"close": self.solo_b})
        np.testing.assert_allclose(
            got_pair["A"].values, got_a["A"].values,
            rtol=1e-10, equal_nan=True,
            err_msg=f"{expr}: A 列结果受 B 列存在影响（轴向污染）")
        np.testing.assert_allclose(
            got_pair["B"].values, got_b["B"].values,
            rtol=1e-10, equal_nan=True,
            err_msg=f"{expr}: B 列结果受 A 列存在影响（轴向污染）")

    def test_mean_axis(self):
        self._check("ts_mean(close, 20)")

    def test_std_axis(self):
        self._check("ts_std(close, 20)")

    def test_ema_axis(self):
        self._check("ts_ema(close, 20)")

    def test_count_axis(self):
        self._check("ts_count(close, 30)")

    def test_skew_axis(self):
        self._check("ts_skew(close, 20)")

    def test_wma_axis(self):
        self._check("ts_wma(close, 20)")

    def test_mad_axis(self):
        self._check("ts_mad(close, 20)")

    def test_zscore_axis(self):
        self._check("ts_zscore(close, 20)")

    def test_atr_axis(self):
        close = self.pair
        high = close * 1.02
        low = close * 0.98
        inputs = {"close": close, "high": high, "low": low}
        got_pair = self.engine.eval("ts_atr(high, low, close, 14)", inputs)
        got_a = self.engine.eval(
            "ts_atr(high, low, close, 14)",
            {"close": self.solo_a, "high": self.solo_a * 1.02, "low": self.solo_a * 0.98})
        got_b = self.engine.eval(
            "ts_atr(high, low, close, 14)",
            {"close": self.solo_b, "high": self.solo_b * 1.02, "low": self.solo_b * 0.98})
        np.testing.assert_allclose(
            got_pair["A"].values, got_a["A"].values, rtol=1e-8, equal_nan=True,
            err_msg="ts_atr: A 列受 B 列污染（轴向）")
        np.testing.assert_allclose(
            got_pair["B"].values, got_b["B"].values, rtol=1e-8, equal_nan=True)


class TestCrossSection(unittest.TestCase):
    """截面算子（沿 symbol 轴——它们本来就该横向，验证没被误改）。"""

    @classmethod
    def setUpClass(cls):
        cls.close = make_close()
        cls.engine = ExpressionEngine()

    def test_cs_rank(self):
        got = self.engine.eval("cs_rank(close)", {"close": self.close})
        exp = self.close.rank(axis=1, pct=True, na_option="keep")
        np.testing.assert_allclose(got.values, exp.values, equal_nan=True)

    def test_cs_zscore(self):
        got = self.engine.eval("cs_zscore(close)", {"close": self.close})
        exp = self.close.sub(self.close.mean(axis=1), axis=0).div(
            self.close.std(axis=1), axis=0)
        np.testing.assert_allclose(got.values, exp.values, equal_nan=True)

    def test_cs_median(self):
        got = self.engine.eval("cs_median(close)", {"close": self.close})
        exp = self.close.median(axis=1)
        pd.testing.assert_series_equal(got, exp)

    def test_cs_rank_nan_keep(self):
        # D 列 NaN 不参与截面 rank（na_option=keep）
        got = self.engine.eval("cs_rank(close)", {"close": self.close})
        self.assertTrue(got["D"].iloc[:30].isna().all())
        # 截面 rank 的分母只有 3 个有效值（前 30 天）
        valid_ranks = got.iloc[:30][["A", "B", "C"]].dropna(axis=0, how="all")
        self.assertTrue(((valid_ranks >= 1/3) & (valid_ranks <= 1)).all().all())


class TestRegressionChain(unittest.TestCase):
    """复合表达式链：因子研究里实际用的表达式端到端验证。"""

    @classmethod
    def setUpClass(cls):
        cls.close = make_close()
        cls.volume = make_volume(make_close())
        cls.engine = ExpressionEngine()

    def test_量价背离因子链(self):
        # 因子：cs_rank(ts_corr(close, volume, 20))
        got = self.engine.eval(
            "cs_rank(ts_corr(close, volume, 20))",
            {"close": self.close, "volume": self.volume})
        corr = pd.DataFrame(
            {c: self.close[c].rolling(20, min_periods=1).corr(self.volume[c])
             for c in self.close.columns}, index=self.close.index)
        exp = corr.rank(axis=1, pct=True, na_option="keep")
        np.testing.assert_allclose(got.values, exp.values, equal_nan=True)

    def test_换手率平滑因子链(self):
        # 因子：cs_scale(-ts_ema(turnover, 5))
        got = self.engine.eval(
            "cs_scale(-ts_ema(turnover, 5))", {"turnover": self.close})
        ema = self.close.ewm(span=5, min_periods=1).mean()
        neg = -ema
        minimum = neg.min(axis=1)
        maximum = neg.max(axis=1)
        spread = (maximum - minimum).replace(0.0, np.nan)
        exp = neg.sub(minimum, axis=0).div(spread, axis=0).mul(2.0).sub(1.0).fillna(0.0).where(neg.notna())
        np.testing.assert_allclose(
            got.values, exp.values, rtol=1e-10, equal_nan=True)

    def test_ATR因子链(self):
        # 因子：cs_rank(-ts_atr(high, low, close, 14) / close)
        high = self.close * 1.02
        low = self.close * 0.98
        got = self.engine.eval(
            "cs_rank(-ts_atr(high, low, close, 14) / close)",
            {"close": self.close, "high": high, "low": low})
        tr1 = high - low
        tr2 = (high - self.close.shift(1)).abs()
        tr3 = (low - self.close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3]).groupby(level=0).max()
        atr = tr.rolling(14, min_periods=1).mean()
        raw = -(atr / self.close)
        exp = raw.rank(axis=1, pct=True, na_option="keep")
        np.testing.assert_allclose(got.values, exp.values, equal_nan=True)

    def test_nested_zscore_chain(self):
        # 因子：ts_zscore(-ts_ema(turnover, 5), 10)
        got = self.engine.eval(
            "ts_zscore(-ts_ema(turnover, 5), 10)", {"turnover": self.close})
        ema = -self.close.ewm(span=5, min_periods=1).mean()
        m = ema.rolling(10, min_periods=1).mean()
        s = ema.rolling(10, min_periods=1).std()
        exp = (ema - m) / s
        np.testing.assert_allclose(
            got.values, exp.values, rtol=1e-10, equal_nan=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

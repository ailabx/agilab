"""
ExpressionEngine 单元测试
覆盖时序、截面、技术指标、数学函数
"""
import sys
sys.path.insert(0, "E:/agilab")

import numpy as np
import pandas as pd
import pytest

from alphalab.lab.factors.expression import ExpressionEngine


@pytest.fixture
def inputs():
    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    symbols = ["000001.SZ", "000002.SZ", "000003.SZ"]
    np.random.seed(0)
    close = pd.DataFrame(np.random.rand(len(dates), len(symbols)) + 10, index=dates, columns=symbols)
    high = close + 0.5
    low = close - 0.5
    volume = pd.DataFrame(np.random.rand(len(dates), len(symbols)) * 10000, index=dates, columns=symbols)
    return {"close": close, "high": high, "low": low, "volume": volume}


@pytest.fixture
def engine():
    return ExpressionEngine()


def test_ts_mean(inputs, engine):
    result = engine.eval("ts_mean(close, 5)", inputs)
    assert result.shape == inputs["close"].shape
    assert not result.isna().all().all()


def test_ts_std(inputs, engine):
    result = engine.eval("ts_std(close, 5)", inputs)
    valid = result.dropna()
    assert (valid >= 0).all().all()


def test_ts_return(inputs, engine):
    result = engine.eval("ts_return(close, 5)", inputs)
    expected = inputs["close"] / inputs["close"].shift(5) - 1.0
    pd.testing.assert_frame_equal(result, expected)


def test_cs_rank(inputs, engine):
    result = engine.eval("cs_rank(close)", inputs)
    assert result.min(axis=1).between(0, 1).all()
    assert result.max(axis=1).between(0, 1).all()


def test_cs_zscore(inputs, engine):
    result = engine.eval("cs_zscore(close)", inputs)
    assert not result.isna().all().all()


def test_macd(inputs, engine):
    result = engine.eval("macd(close, 12, 26, 9)", inputs)
    assert result.shape == inputs["close"].shape


def test_boll_upper_lower(inputs, engine):
    upper = engine.eval("boll_upper(close, 20, 2)", inputs)
    lower = engine.eval("boll_lower(close, 20, 2)", inputs)
    both = upper.dropna() * lower.dropna()
    assert (upper.dropna() >= lower.dropna()).all().all()


def test_rsi(inputs, engine):
    result = engine.eval("ts_rsi(close, 14)", inputs)
    assert result.min().min() >= 0
    assert result.max().max() <= 100


def test_kdj(inputs, engine):
    result = engine.eval("kdj_k(close, high, low, 9, 3, 3)", inputs)
    assert result.shape == inputs["close"].shape


def test_dmi(inputs, engine):
    pdi = engine.eval("dmi_pdi(close, high, low, 14, 6)", inputs)
    mdi = engine.eval("dmi_mdi(close, high, low, 14, 6)", inputs)
    assert pdi.shape == inputs["close"].shape
    assert mdi.shape == inputs["close"].shape


def test_obv(inputs, engine):
    result = engine.eval("obv(close, volume)", inputs)
    assert result.shape == inputs["close"].shape


def test_stochastic(inputs, engine):
    result = engine.eval("stochastic(close, 14)", inputs)
    assert result.min().min() >= 0
    assert result.max().max() <= 100


def test_complex_expression(inputs, engine):
    expr = "cs_rank(ts_mean(close, 5)) - cs_rank(ts_mean(close, 20))"
    result = engine.eval(expr, inputs)
    assert result.shape == inputs["close"].shape


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

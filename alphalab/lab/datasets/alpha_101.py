"""
WorldQuant 101-factor dataset（pandas 实现）

参考 vnpy/alpha/dataset/datasets/alpha_101.py，但复用 alphalab.lab.AlphaDataset。
注意：原 vnpy 表达式依赖 polars DataProxy 与部分辅助函数（quesval、pow1、ts_greater、ts_less 等），
这里使用 alphalab.factors.expression.ExpressionEngine 支持的等价写法。
"""

from alphalab.lab.dataset import AlphaDataset


class Alpha101(AlphaDataset):
    """101 个经典 Alpha 因子"""

    def __init__(
        self,
        df,
        train_period,
        valid_period,
        test_period,
        label: str = "ts_delay(close, -3) / ts_delay(close, -1) - 1",
    ) -> None:
        super().__init__(
            df=df,
            train_period=train_period,
            valid_period=valid_period,
            test_period=test_period,
        )

        returns_expr = "(close / ts_delay(close, 1) - 1)"

        self.add_feature("alpha1", f"(cs_rank(ts_argmax(power(where(0, {returns_expr}, close) * ts_std({returns_expr}, 20), 2.0), 5)) - 0.5)")
        self.add_feature("alpha2", "(-1) * ts_corr(cs_rank(ts_delta(log(volume), 2)), cs_rank((close - open) / open), 6)")
        self.add_feature("alpha3", "ts_corr(cs_rank(open), cs_rank(volume), 10) * -1")
        self.add_feature("alpha4", "-1 * ts_rank(cs_rank(low), 9)")
        self.add_feature("alpha5", "cs_rank((open - (ts_sum(vwap, 10) / 10))) * (-1 * abs(cs_rank((close - vwap))))")
        self.add_feature("alpha6", "(-1) * ts_corr(open, volume, 10)")
        self.add_feature("alpha7", "where(ts_mean(volume, 20) > volume, (-1 * ts_rank(abs(close - ts_delay(close, 7)), 60)) * sign(ts_delta(close, 7)), -1)")
        self.add_feature("alpha8", f"-1 * cs_rank(((ts_sum(open, 5) * ts_sum({returns_expr}, 5)) - ts_delay((ts_sum(open, 5) * ts_sum({returns_expr}, 5)), 10)))")
        self.add_feature("alpha9", "where(0 > ts_min(ts_delta(close, 1), 5), ts_delta(close, 1), where(0 > ts_max(ts_delta(close, 1), 5), (-1 * ts_delta(close, 1)), ts_delta(close, 1)))")
        self.add_feature("alpha10", "cs_rank(where(0 > ts_min(ts_delta(close, 1), 4), ts_delta(close, 1), where(0 > ts_max(ts_delta(close, 1), 4), (-1 * ts_delta(close, 1)), ts_delta(close, 1))))")
        self.add_feature("alpha11", "(cs_rank(ts_max(vwap - close, 3)) + cs_rank(ts_min(vwap - close, 3))) * cs_rank(ts_delta(volume, 3))")
        self.add_feature("alpha12", "sign(ts_delta(volume, 1)) * (-1 * ts_delta(close, 1))")
        self.add_feature("alpha13", "-1 * cs_rank(ts_cov(cs_rank(close), cs_rank(volume), 5))")
        self.add_feature("alpha14", f"(-1 * cs_rank(({returns_expr}) - ts_delay({returns_expr}, 3))) * ts_corr(open, volume, 10)")
        self.add_feature("alpha15", "-1 * ts_sum(cs_rank(ts_corr(cs_rank(high), cs_rank(volume), 3)), 3)")
        self.add_feature("alpha16", "-1 * cs_rank(ts_cov(cs_rank(high), cs_rank(volume), 5))")
        self.add_feature("alpha17", "(-1 * cs_rank(ts_rank(close, 10))) * cs_rank(close - 2 * ts_delay(close, 1) + ts_delay(close, 2)) * cs_rank(ts_rank(volume / ts_mean(volume, 20), 5))")
        self.add_feature("alpha18", "-1 * cs_rank((ts_std(abs(close - open), 5) + (close - open)) + ts_corr(close, open, 10))")
        self.add_feature("alpha19", f"(-1 * sign(ts_delta(close, 7) + (close - ts_delay(close, 7)))) * (cs_rank(ts_sum({returns_expr}, 250) + 1) + 1)")
        self.add_feature("alpha20", "(-1 * cs_rank(open - ts_delay(high, 1))) * cs_rank(open - ts_delay(close, 1)) * cs_rank(open - ts_delay(low, 1))")
        self.add_feature("alpha21", "where(ts_mean(close, 8) + ts_std(close, 8) > ts_mean(close, 2), -1, where(ts_mean(close, 2) > (ts_mean(close, 8) - ts_std(close, 8)), where(volume / ts_mean(volume, 20) > 1, 1, -1), -1))")
        self.add_feature("alpha22", "-1 * ts_delta(ts_corr(high, volume, 5), 5) * cs_rank(ts_std(close, 20))")
        self.add_feature("alpha23", "where(ts_mean(high, 20) > high, -1 * ts_delta(high, 2), 0)")
        self.add_feature("alpha24", "where(ts_delta(ts_sum(close, 100) / 100, 100) / ts_delay(close, 100) < 0.05, (-1 * ts_delta(close, 3)), (-1 * (close - ts_min(close, 100))))")
        self.add_feature("alpha25", f"cs_rank((-1 * {returns_expr}) * ts_mean(volume, 20) * vwap * (high - close))")
        self.add_feature("alpha26", "-1 * ts_max(ts_corr(ts_rank(volume, 5), ts_rank(high, 5), 5), 3)")
        self.add_feature("alpha27", "where(cs_rank(ts_mean(ts_corr(cs_rank(volume), cs_rank(vwap), 6), 2)) > 0.5, -1, 1)")
        self.add_feature("alpha28", "cs_scale(ts_corr(ts_mean(volume, 20), low, 5) + (high + low) / 2 - close)")
        self.add_feature("alpha29", f"ts_min(ts_product(cs_rank(cs_rank(cs_scale(log(ts_sum(ts_min(cs_rank(cs_rank((-1 * cs_rank(ts_delta((close - 1), 5))))), 2), 1))))), 1), 5) + ts_rank(ts_delay((-1 * {returns_expr}), 6), 5)")
        self.add_feature("alpha30", "((cs_rank(sign(close - ts_delay(close, 1)) + sign(ts_delay(close, 1) - ts_delay(close, 2)) + sign(ts_delay(close, 2) - ts_delay(close, 3))) * -1 + 1) * ts_sum(volume, 5)) / ts_sum(volume, 20)")
        self.add_feature("alpha31", "cs_rank(cs_rank(cs_rank(ts_decay_linear((-1) * cs_rank(cs_rank(ts_delta(close, 10))), 10))) + cs_rank((-1) * ts_delta(close, 3)) + sign(cs_scale(ts_corr(ts_mean(volume, 20), low, 12))))")
        self.add_feature("alpha32", "cs_scale((ts_sum(close, 7) / 7 - close)) + (20 * cs_scale(ts_corr(vwap, ts_delay(close, 5), 230)))")
        self.add_feature("alpha33", "cs_rank((-1) * (open / close * -1 + 1))")
        self.add_feature("alpha34", f"cs_rank((cs_rank(ts_std({returns_expr}, 2) / ts_std({returns_expr}, 5)) * -1 + 1) + (cs_rank(ts_delta(close, 1)) * -1 + 1))")
        self.add_feature("alpha35", f"(ts_rank(volume, 32) * (ts_rank((close + high - low), 16) * -1 + 1)) * (ts_rank({returns_expr}, 32) * -1 + 1)")
        self.add_feature("alpha36", f"((((2.21 * cs_rank(ts_corr((close - open), ts_delay(volume, 1), 15))) + (0.7 * cs_rank((open - close)))) + (0.73 * cs_rank(ts_rank(ts_delay((-1) * {returns_expr}, 6), 5)))) + cs_rank(abs(ts_corr(vwap, ts_mean(volume, 20), 6)))) + (0.6 * cs_rank(((ts_sum(close, 200) / 200 - open) * (close - open))))")
        self.add_feature("alpha37", "cs_rank(ts_corr(ts_delay((open - close), 1), close, 200)) + cs_rank((open - close))")
        self.add_feature("alpha38", "((-1) * cs_rank(ts_rank(close, 10))) * cs_rank((close / open))")
        self.add_feature("alpha39", f"((-1) * cs_rank((ts_delta(close, 7) * (cs_rank(ts_decay_linear((volume / ts_mean(volume, 20)), 9)) * -1 + 1)))) * (cs_rank(ts_sum({returns_expr}, 250)) + 1)")
        self.add_feature("alpha40", "((-1) * cs_rank(ts_std(high, 10))) * ts_corr(high, volume, 10)")
        self.add_feature("alpha41", "power((high * low), 0.5) - vwap")
        self.add_feature("alpha42", "cs_rank((vwap - close)) / cs_rank((vwap + close))")
        self.add_feature("alpha43", "ts_rank((volume / ts_mean(volume, 20)), 20) * ts_rank((-1) * ts_delta(close, 7), 8)")
        self.add_feature("alpha44", "(-1) * ts_corr(high, cs_rank(volume), 5)")
        self.add_feature("alpha45", "(-1) * cs_rank(ts_sum(ts_delay(close, 5), 20) / 20) * ts_corr(close, volume, 2) * cs_rank(ts_corr(ts_sum(close, 5), ts_sum(close, 20), 2))")
        self.add_feature("alpha46", "where(((ts_delay(close, 20) - ts_delay(close, 10)) / 10 - (ts_delay(close, 10) - close) / 10) > 0.25, -1, where(((ts_delay(close, 20) - ts_delay(close, 10)) / 10 - (ts_delay(close, 10) - close) / 10) < 0, (-1) * (close - ts_delay(close, 1)), 1))")
        self.add_feature("alpha47", "((cs_rank(power(close, -1)) * volume / ts_mean(volume, 20)) * (high * cs_rank(high - close)) / (ts_sum(high, 5) / 5)) - cs_rank(vwap - ts_delay(vwap, 5))")
        self.add_feature("alpha49", "where(((ts_delay(close, 20) - ts_delay(close, 10)) / 10 - (ts_delay(close, 10) - close) / 10) < -0.1, (-1) * (close - ts_delay(close, 1)), 1)")
        self.add_feature("alpha50", "(-1) * ts_max(cs_rank(ts_corr(cs_rank(volume), cs_rank(vwap), 5)), 5)")
        self.add_feature("alpha51", "where(((ts_delay(close, 20) - ts_delay(close, 10)) / 10 - (ts_delay(close, 10) - close) / 10) < -0.05, (-1) * (close - ts_delay(close, 1)), 1)")
        self.add_feature("alpha52", f"(((-1) * ts_min(low, 5)) + ts_delay(ts_min(low, 5), 5)) * cs_rank((ts_sum({returns_expr}, 240) - ts_sum({returns_expr}, 20)) / 220) * ts_rank(volume, 5)")
        self.add_feature("alpha53", "(-1) * ts_delta(((close - low) - (high - close)) / (close - low), 9)")
        self.add_feature("alpha54", "((-1) * ((low - close) * power(open, 5))) / ((low - high) * power(close, 5))")
        self.add_feature("alpha55", "(-1) * ts_corr(cs_rank((close - ts_min(low, 12)) / (ts_max(high, 12) - ts_min(low, 12))), cs_rank(volume), 6)")
        self.add_feature("alpha57", "-1 * ((close - vwap) / ts_decay_linear(cs_rank(ts_argmax(close, 30)), 2))")
        self.add_feature("alpha60", "-1 * ((2 * cs_scale(cs_rank((((close - low) - (high - close)) / (high - low)) * volume))) - cs_scale(cs_rank(ts_argmax(close, 10))))")
        self.add_feature("alpha61", "where(cs_rank(vwap - ts_min(vwap, 16)) < cs_rank(ts_corr(vwap, ts_mean(volume, 180), 18)), 1, 0)")
        self.add_feature("alpha62", "(cs_rank(ts_corr(vwap, ts_sum(ts_mean(volume, 20), 22), 10)) < cs_rank((cs_rank(open) + cs_rank(open)) < (cs_rank((high + low) / 2) + cs_rank(high)))) * -1")
        self.add_feature("alpha64", "(cs_rank(ts_corr(ts_sum(((open * 0.178404) + (low * (1 - 0.178404))), 13), ts_sum(ts_mean(volume, 120), 13), 17)) < cs_rank(ts_delta((((high + low) / 2 * 0.178404) + (vwap * (1 - 0.178404))), 4))) * -1")
        self.add_feature("alpha65", "(cs_rank(ts_corr(((open * 0.00817205) + (vwap * (1 - 0.00817205))), ts_sum(ts_mean(volume, 60), 9), 6)) < cs_rank(open - ts_min(open, 14))) * -1")
        self.add_feature("alpha66", "(cs_rank(ts_decay_linear(ts_delta(vwap, 4), 7)) + ts_rank(ts_decay_linear((((low * 0.96633) + (low * (1 - 0.96633))) - vwap) / (open - ((high + low) / 2)), 11), 7)) * -1")
        self.add_feature("alpha68", "(ts_rank(ts_corr(cs_rank(high), cs_rank(ts_mean(volume, 15)), 9), 14) < cs_rank(ts_delta((close * 0.518371 + low * (1 - 0.518371)), 1))) * -1")
        self.add_feature("alpha71", "(ts_rank(ts_decay_linear(ts_corr(ts_rank(close, 3), ts_rank(ts_mean(volume, 180), 12), 18), 4), 16) > ts_rank(ts_decay_linear(power(cs_rank((low + open) - (vwap + vwap)), 2), 16), 4))")
        self.add_feature("alpha72", "cs_rank(ts_decay_linear(ts_corr((high + low) / 2, ts_mean(volume, 40), 9), 10)) / cs_rank(ts_decay_linear(ts_corr(ts_rank(vwap, 4), ts_rank(volume, 19), 7), 3))")
        self.add_feature("alpha73", "(cs_rank(ts_decay_linear(ts_delta(vwap, 5), 3)) > ts_rank(ts_decay_linear((ts_delta(open * 0.147155 + low * 0.852845, 2) / (open * 0.147155 + low * 0.852845)) * -1, 3), 17)) * -1")
        self.add_feature("alpha74", "where(cs_rank(ts_corr(close, ts_sum(ts_mean(volume, 30), 37), 15)) < cs_rank(ts_corr(cs_rank(high * 0.0261661 + vwap * 0.9738339), cs_rank(volume), 11)), 1, 0) * -1")
        self.add_feature("alpha75", "where(cs_rank(ts_corr(vwap, volume, 4)) < cs_rank(ts_corr(cs_rank(low), cs_rank(ts_mean(volume, 50)), 12)), 1, 0)")
        self.add_feature("alpha77", "(cs_rank(ts_decay_linear((((high + low) / 2 + high) - (vwap + high)), 20)) < cs_rank(ts_decay_linear(ts_corr((high + low) / 2, ts_mean(volume, 40), 3), 6)))")
        self.add_feature("alpha78", "power(cs_rank(ts_corr(ts_sum((low * 0.352233) + (vwap * (1 - 0.352233)), 20), ts_sum(ts_mean(volume, 40), 20), 7)), cs_rank(ts_corr(cs_rank(vwap), cs_rank(volume), 6)))")
        self.add_feature("alpha81", "where(cs_rank(log(ts_product(cs_rank(power(cs_rank(ts_corr(vwap, ts_sum(ts_mean(volume, 10), 50), 8)), 4)), 15))) < cs_rank(ts_corr(cs_rank(vwap), cs_rank(volume), 5)), 1, 0) * -1")
        self.add_feature("alpha83", "(cs_rank(ts_delay((high - low) / (ts_sum(close, 5) / 5), 2)) * cs_rank(cs_rank(volume))) / (((high - low) / (ts_sum(close, 5) / 5)) / (vwap - close))")
        self.add_feature("alpha84", "power(ts_rank(vwap - ts_max(vwap, 15), 21), ts_delta(close, 5))")
        self.add_feature("alpha85", "power(cs_rank(ts_corr(high * 0.876703 + close * 0.123297, ts_mean(volume, 30), 10)), cs_rank(ts_corr(ts_rank((high + low) / 2, 4), ts_rank(volume, 10), 7)))")
        self.add_feature("alpha86", "where(ts_rank(ts_corr(close, ts_sum(ts_mean(volume, 20), 15), 6), 20) > cs_rank((open + close) - (vwap + open)), 1, 0) * -1")
        self.add_feature("alpha88", "(cs_rank(ts_decay_linear((cs_rank(open) + cs_rank(low)) - (cs_rank(high) + cs_rank(close)), 8)) < ts_rank(ts_decay_linear(ts_corr(ts_rank(close, 8), ts_rank(ts_mean(volume, 60), 21), 8), 7), 3))")
        self.add_feature("alpha92", "(ts_rank(ts_decay_linear(where(((high + low) / 2 + close) > (low + open), 1, 0), 15), 19) < ts_rank(ts_decay_linear(ts_corr(cs_rank(low), cs_rank(ts_mean(volume, 30)), 8), 7), 7))")
        self.add_feature("alpha94", "power(cs_rank(vwap - ts_min(vwap, 12)), ts_rank(ts_corr(ts_rank(vwap, 20), ts_rank(ts_mean(volume, 60), 4), 18), 3)) * -1")
        self.add_feature("alpha95", "where(cs_rank(open - ts_min(open, 12)) < ts_rank(power(cs_rank(ts_corr(ts_sum((high + low) / 2, 19), ts_sum(ts_mean(volume, 40), 19), 13)), 5), 12), 1, 0)")
        self.add_feature("alpha96", "(ts_rank(ts_decay_linear(ts_corr(cs_rank(vwap), cs_rank(volume), 4), 4), 8) > ts_rank(ts_decay_linear(ts_argmax(ts_corr(ts_rank(close, 7), ts_rank(ts_mean(volume, 60), 4), 4), 13), 14), 13)) * -1")
        self.add_feature("alpha98", "cs_rank(ts_decay_linear(ts_corr(vwap, ts_sum(ts_mean(volume, 5), 26), 5), 7)) - cs_rank(ts_decay_linear(ts_rank(ts_argmin(ts_corr(cs_rank(open), cs_rank(ts_mean(volume, 15)), 21), 9), 7), 8))")
        self.add_feature("alpha99", "where(cs_rank(ts_corr(ts_sum((high + low) / 2, 20), ts_sum(ts_mean(volume, 60), 20), 9)) < cs_rank(ts_corr(low, volume, 6)), 1, 0) * -1")
        self.add_feature("alpha101", "((close - open) / ((high - low) + 0.001))")

        self.set_label(label)

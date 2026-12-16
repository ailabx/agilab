"""Agent edits this file to define factors and combination logic."""

# Define factor expressions using the DSL in factors/operators.py.
# Available fields: open, high, low, close, volume, amount, turnover_rate, pe_ttm, pb, total_mv, circ_mv
# Available functions: ts_mean, ts_std, ts_corr, ts_delta, ts_zscore, ts_rank, ts_sum, ts_max, ts_min, ts_delay,
#                      cs_rank, cs_zscore, cs_winsorize
factor_exprs = [
    # 20-day reversal
    "cs_rank(-ts_mean(close, 20) / (ts_std(close, 20) + 1e-9))",
    # 5-day momentum
    "cs_rank(ts_mean(close, 5) / (ts_std(close, 5) + 1e-9))",
    # volume-price correlation
    "cs_rank(ts_corr(close, volume, 20))",
]


def combine(df, factor_df):
    """Return a cross-sectional combined alpha Series.

    df: full panel DataFrame with raw fields and forward_return.
    factor_df: DataFrame with columns f000, f001, ... per factor.
    """
    # Drop anything with near-zero variance, rank each factor cross-sectionally, then equal-weight
    factor_df = factor_df.copy()
    factor_df = factor_df.loc[:, factor_df.std() > 1e-9]
    ranked = factor_df.groupby(df["date"]).rank(pct=True)
    return ranked.mean(axis=1)


def allocate(observations, state):
    """Fallback direct allocation (not used by factor_run.py)."""
    return {}

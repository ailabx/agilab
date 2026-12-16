"""Factor evaluation: IC, IR, long/short returns, and layer backtests."""

import numpy as np
import pandas as pd
from scipy import stats


def winsorize(series, lower=0.05, upper=0.95):
    lo = series.quantile(lower)
    hi = series.quantile(upper)
    return series.clip(lo, hi)


def evaluate_factor(df: pd.DataFrame, factor_col: str, forward_col: str = "forward_return",
                    date_col: str = "date", neutralizer: str = None):
    """Evaluate a single factor on a panel DataFrame.

    Returns dict with IC/IR and long/short metrics.
    """
    df = df.copy()
    required = {factor_col, forward_col, date_col}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {required - set(df.columns)}")

    # Clean
    df[forward_col] = df[forward_col].replace([np.inf, -np.inf], np.nan)
    df[forward_col] = winsorize(df[forward_col])

    # Cross-sectional zscore the factor within each day
    df["factor_z"] = df.groupby(date_col)[factor_col].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))

    # Daily IC
    ics = []
    for date, g in df.groupby(date_col):
        g = g.dropna(subset=["factor_z", forward_col])
        if len(g) < 5:
            continue
        x, y = g["factor_z"], g[forward_col]
        ic = np.corrcoef(x, y)[0, 1]
        ics.append((date, ic))
    ic_df = pd.DataFrame(ics, columns=["date", "ic"]).set_index("date")

    # Long/short portfolio: daily top/bottom quintile
    long_returns, short_returns = [], []
    for date, g in df.groupby(date_col):
        g = g.dropna(subset=["factor_z", forward_col])
        if len(g) < 10:
            continue
        q = g["factor_z"].quantile([0.2, 0.4, 0.6, 0.8])
        long_mask = g["factor_z"] >= q.iloc[-1]
        short_mask = g["factor_z"] <= q.iloc[0]
        if long_mask.sum() == 0 or short_mask.sum() == 0:
            continue
        long_r = g.loc[long_mask, forward_col].mean()
        short_r = g.loc[short_mask, forward_col].mean()
        long_returns.append(long_r)
        short_returns.append(short_r)

    long_returns = np.array(long_returns)
    short_returns = np.array(short_returns)
    ls_returns = long_returns - short_returns if len(long_returns) else np.array([])

    def ann(ret):
        if len(ret) == 0:
            return 0.0
        return (1 + ret.mean()) ** 252 - 1 if ret.mean() > -1 else ret.mean() * 252

    def sharpe(ret):
        if len(ret) == 0 or ret.std() == 0:
            return 0.0
        return ret.mean() / ret.std() * np.sqrt(252)

    def max_dd(ret):
        if len(ret) == 0:
            return 0.0
        equity = (1 + ret).cumprod()
        peak = np.maximum.accumulate(equity)
        return np.max(1 - equity / peak)

    t_stat = 0.0
    if len(ic_df) > 1:
        t_stat = stats.ttest_1samp(ic_df["ic"].dropna(), 0)[0]

    return {
        "ic_mean": float(ic_df["ic"].mean()) if len(ic_df) else 0.0,
        "ic_std": float(ic_df["ic"].std()) if len(ic_df) else 0.0,
        "ir": float(ic_df["ic"].mean() / (ic_df["ic"].std() + 1e-9)) if len(ic_df) else 0.0,
        "ic_positive_pct": float((ic_df["ic"] > 0).mean()) if len(ic_df) else 0.0,
        "t_stat": float(t_stat),
        "long_annual": ann(long_returns),
        "short_annual": ann(short_returns),
        "ls_annual": ann(ls_returns),
        "ls_sharpe": sharpe(ls_returns),
        "ls_max_drawdown": max_dd(ls_returns),
        "days": len(ic_df),
    }

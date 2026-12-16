"""Factor-mining demo.

Agent edits factors/strategy.py which defines:
    - factor_exprs: list of factor expression strings
    - combine(df, factors): returns combined alpha series (cross-sectional)
    - allocate(observations, state): maps alpha to portfolio weights

This script:
    1. Loads CSI300 panel from parquet
    2. Evaluates each factor expression
    3. Computes IC/IR per factor on train
    4. Combines factors via combine()
    5. Backtests the combined alpha on validation
    6. Tracks champion factor sets
"""

import argparse
import importlib.util
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from factors.operators import eval_factor
from factors.evaluator import evaluate_factor


PARQUET_DIR = Path("C:/Users/weijiabin/.agilab/datalake/parquet/daily_bars")
INDEX_WEIGHT_DIR = Path("C:/Users/weijiabin/.agilab/datalake/parquet/index_weight/index_code=000300_SH")
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data"
RUNS = ROOT / "runs"


def load_range(start_date, end_date):
    years = range(int(start_date[:4]), int(end_date[:4]) + 1)
    frames = []
    for year in years:
        path = PARQUET_DIR / f"year={year}.parquet"
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_parquet(path)
        df = df[(df["trade_date"] >= start_date) & (df["trade_date"] <= end_date)]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"trade_date": "date"})
    return df


def csi300_symbols(trade_dates):
    years = sorted({int(d[:4]) for d in trade_dates})
    symbols = set()
    for year in years:
        path = INDEX_WEIGHT_DIR / f"year={year}.parquet"
        if path.exists():
            iw = pd.read_parquet(path)
            symbols.update(iw["con_code"].unique())
    return symbols


def build_panel(start_date, end_date):
    print("Loading data...", file=sys.stderr)
    df = load_range(start_date, end_date)
    symbols = csi300_symbols(sorted(df["date"].unique()))
    df = df[df["symbol"].isin(symbols)]
    df = df[(df["open"] > 0) & (df["close"] > 0) & (df["volume"] > 0) & (df["close"] >= 1.0)]
    df = df.sort_values(["symbol", "date"])
    df = df.drop_duplicates(["date", "symbol"])

    # Forward return: buy at t+1 open, sell at t+2 open
    df["forward_return"] = df.groupby("symbol")["open"].transform(lambda s: s.shift(-2) / s.shift(-1) - 1)

    # Basic fields cleaning
    df["pe_ttm"] = df["pe_ttm"].replace({0: float("nan")})
    df["pb"] = df["pb"].replace({0: float("nan")})

    return df.reset_index(drop=True)


def split_dates(df, periods):
    """Return dict of date lists for train/validation/test."""
    all_dates = sorted(df["date"].unique())
    out = {}
    for name in ("train", "validation", "test"):
        start = periods[name]["start"].replace("-", "")
        end = periods[name]["end"].replace("-", "")
        out[name] = [d for d in all_dates if start <= d <= end]
    return out


def backtest(alpha_df, dates, buy_cost=0.0005, sell_cost=0.0015, top_k=10):
    """Simple long-only backtest: each day go long top_k by alpha."""
    equity, peak, max_dd = 1.0, 1.0, 0.0
    returns, turnovers = [], []
    prior_weights = {}

    for date in sorted(dates):
        g = alpha_df[alpha_df["date"] == date]
        g = g.dropna(subset=["alpha", "forward_return"])
        if len(g) < 2:
            continue
        g = g.sort_values("alpha", ascending=False).head(top_k)
        weights = {row["symbol"]: 1.0 / len(g) for _, row in g.iterrows()}
        gross = g["forward_return"].mean()

        symbols = set(prior_weights) | set(weights)
        buys = sum(max(weights.get(s, 0) - prior_weights.get(s, 0), 0) for s in symbols)
        sells = sum(max(prior_weights.get(s, 0) - weights.get(s, 0), 0) for s in symbols)
        cost = buys * buy_cost + sells * sell_cost
        net = (1 - cost) * (1 + gross) - 1
        equity *= 1 + net
        peak = max(peak, equity)
        max_dd = max(max_dd, 1 - equity / peak)
        returns.append(net)
        turnovers.append(buys + sells)
        prior_weights = {s: w * (1 + g[g["symbol"] == s]["forward_return"].iloc[0]) / (1 + gross)
                         for s, w in weights.items()}

    if not returns:
        return None
    sd = statistics.stdev(returns) if len(returns) > 1 else 0
    return {
        "days": len(returns),
        "total_return": equity - 1,
        "annual_return": equity ** (252 / len(returns)) - 1,
        "sharpe": statistics.mean(returns) / sd * math.sqrt(252) if sd > 1e-12 else 0.0,
        "max_drawdown": max_dd,
        "mean_turnover": statistics.mean(turnovers),
    }


def load_strategy(path: Path):
    spec = importlib.util.spec_from_file_location("factor_strategy", path)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(path.read_text(), str(path), "exec"), mod.__dict__)
    return mod


def run_attempt(description):
    config = json.loads((ROOT / "config.json").read_text())
    periods = json.loads((ROOT / "periods.json").read_text())

    cache_file = CACHE / "factor_panel.parquet"
    if not cache_file.exists():
        CACHE.mkdir(exist_ok=True)
        df = build_panel(config["start_date"], config["end_date"])
        df.to_parquet(cache_file)
    else:
        df = pd.read_parquet(cache_file)

    mod = load_strategy(ROOT / "factors" / "strategy.py")

    # Evaluate factors
    factor_names = []
    for i, expr in enumerate(mod.factor_exprs):
        name = f"f{i:03d}"
        factor_names.append(name)
        df[name] = eval_factor(df, expr)

    # IC eval on train
    date_groups = split_dates(df, periods)
    train_dates = date_groups["train"]
    train_df = df[df["date"].isin(train_dates)].copy()

    ic_results = {}
    for name in factor_names:
        metrics = evaluate_factor(train_df, name)
        ic_results[name] = metrics
        print(f"{name}: IC={metrics['ic_mean']:.4f} IR={metrics['ir']:.3f} "
              f"ls_ann={metrics['ls_annual']:.3f} ls_sharpe={metrics['ls_sharpe']:.3f}")

    # Combine factors (Agent controls combine; fallback: IC-weighted if combine not supplied or fails)
    if hasattr(mod, "combine"):
        try:
            alpha = mod.combine(df, df[factor_names])
        except Exception:
            alpha = None
    else:
        alpha = None

    if alpha is None:
        # IC-weighted combination: only keep factors with positive train IC
        weights = pd.Series({name: ic_results[name]["ic_mean"] for name in factor_names})
        weights = weights[weights > 0]
        if len(weights) == 0:
            weights = pd.Series({factor_names[0]: 1.0})
        weights = weights / weights.sum()
        alpha = df[weights.index].mul(weights, axis=1).sum(axis=1)

    df["alpha"] = alpha

    # Backtest on validation
    val_dates = date_groups["validation"]
    bt = backtest(df, val_dates, buy_cost=config["buy_cost"], sell_cost=config["sell_cost"], top_k=10)

    # Reward = validation Sharpe (or Calmar)
    reward = bt["sharpe"] if bt else -999.0
    ok = bt is not None and bt["max_drawdown"] <= config["max_drawdown"]
    tm = ok and reward >= config["target_reward"]

    result = {
        "description": description,
        "factor_exprs": mod.factor_exprs,
        "ic_results": ic_results,
        "backtest": bt,
        "reward": reward,
        "feasible": bool(ok),
        "target_met": bool(tm),
    }

    RUNS.mkdir(exist_ok=True)
    attempt_id = len(list(RUNS.glob("*.json"))) + 1
    result_path = RUNS / f"factor_{attempt_id:04d}.json"
    result_path.write_text(json.dumps(result, indent=2, allow_nan=False))

    champion_path = RUNS / "factor_champion.json"
    champion = json.loads(champion_path.read_text()) if champion_path.exists() else None
    better = ok and (champion is None or (tm, reward) > (champion["target_met"], champion["reward"]))
    if better:
        (RUNS / "factor_best.py").write_bytes((ROOT / "factors" / "strategy.py").read_bytes())
        result_path.write_text(json.dumps(result, indent=2, allow_nan=False))
        champion_path.write_text(json.dumps(result, indent=2, allow_nan=False))
    result["status"] = "keep" if better else "discard"

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--description", default="factor_baseline")
    args = parser.parse_args()
    run_attempt(args.description)

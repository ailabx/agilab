"""Brute-force search over a small factor expression space.

Agent can expand the grammar. This script evaluates each candidate on train,
keeps the top-k by IR, and backtests the best on validation.
"""

import itertools
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from factor_run import build_panel, split_dates
from factors.operators import eval_factor
from factors.evaluator import evaluate_factor
from factor_run import backtest

ROOT = Path(__file__).resolve().parent
config = json.loads((ROOT / "config.json").read_text())
periods = json.loads((ROOT / "periods.json").read_text())

df = build_panel(config["start_date"], config["end_date"])
dates = split_dates(df, periods)

# Grammar of candidate factors
windows = [5, 10, 20, 60]
fields = ["close", "volume", "amount", "turnover_rate"]

expressions = []
for f in fields:
    for w in windows:
        expressions.append(f"cs_rank(ts_mean({f}, {w}) / (ts_std({f}, {w}) + 1e-9))")
        expressions.append(f"cs_rank(-ts_mean({f}, {w}) / (ts_std({f}, {w}) + 1e-9))")
        expressions.append(f"cs_rank(ts_delta({f}, {w}))")
        expressions.append(f"cs_rank(-ts_delta({f}, {w}))")
        expressions.append(f"cs_rank(ts_zscore({f}, {w}))")
        expressions.append(f"cs_rank(ts_delay({f}, {w}))")

# price/volume interactions
for w in [10, 20, 60]:
    expressions.append(f"cs_rank(ts_corr(close, volume, {w}))")
    expressions.append(f"cs_rank(-ts_corr(close, volume, {w}))")
    expressions.append(f"cs_rank(ts_corr(close, amount, {w}))")
    expressions.append(f"cs_rank(-ts_corr(close, amount, {w}))")

# volume-weighted returns
for w in [5, 10, 20]:
    expressions.append(f"cs_rank(ts_mean(volume * close, {w}) / (ts_mean(close, {w}) + 1e-9))")
    expressions.append(f"cs_rank(-ts_mean(volume * close, {w}) / (ts_mean(close, {w}) + 1e-9))")

# range / volatility
for w in [10, 20, 60]:
    expressions.append(f"cs_rank(ts_mean(high - low, {w}) / ts_mean(close, {w}))")
    expressions.append(f"cs_rank(-ts_mean(high - low, {w}) / ts_mean(close, {w}))")

print(f"Searching {len(expressions)} candidate factors...", file=sys.stderr)

print(f"Searching {len(expressions)} candidate factors...", file=sys.stderr)

train_df = df[df["date"].isin(dates["train"])].copy()
val_df = df[df["date"].isin(dates["validation"])].copy()

results = []
for expr in expressions:
    try:
        train_df["f"] = eval_factor(train_df, expr)
    except Exception as e:
        print(f"skip {expr}: {e}")
        continue
    metrics = evaluate_factor(train_df, "f")
    results.append({
        "expr": expr,
        "ic": metrics["ic_mean"],
        "ir": metrics["ir"],
        "ls_sharpe": metrics["ls_sharpe"],
    })

results.sort(key=lambda x: x["ir"], reverse=True)
print("\nTop 10 by train IR:")
for r in results[:10]:
    print(f"  IR={r['ir']:.3f} IC={r['ic']:.4f} {r['expr']}")

# Take top 3 by IR, combine equally, and backtest on validation
top_exprs = [r["expr"] for r in results[:3]]
print("\nBacktesting combined top-3 on validation...", file=sys.stderr)
for i, expr in enumerate(top_exprs):
    df[f"f{i}"] = eval_factor(df, expr)

df["alpha"] = df[[f"f{i}" for i in range(len(top_exprs))]].mean(axis=1)
bt = backtest(df, dates["validation"], buy_cost=config["buy_cost"], sell_cost=config["sell_cost"], top_k=10)
print("\nValidation backtest (top-k=10, equal-weight top-3):")
print(bt)

# Also show single-best validation performance
print("\nSingle-best validation backtest (top-1 by train IR):")
df["alpha"] = df["f0"]
bt1 = backtest(df, dates["validation"], buy_cost=config["buy_cost"], sell_cost=config["sell_cost"], top_k=10)
print(bt1)

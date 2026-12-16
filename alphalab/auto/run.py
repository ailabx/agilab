"""Minimal auto-research runner for A-share data.

One run = one attempt. Keeps champion on validation, freezes at end, runs final test once.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

PARQUET_DIR = Path("C:/Users/weijiabin/.agilab/datalake/parquet/daily_bars")
INDEX_WEIGHT_DIR = Path("C:/Users/weijiabin/.agilab/datalake/parquet/index_weight/index_code=000300_SH")
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data"
RUNS = ROOT / "runs"

# ---------- data ----------

def load_range(start_date: str, end_date: str) -> pd.DataFrame:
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
    """Return the set of CSI300 constituent symbols that appear on any trade_date."""
    years = sorted({int(d[:4]) for d in trade_dates})
    symbols = set()
    for year in years:
        path = INDEX_WEIGHT_DIR / f"year={year}.parquet"
        if path.exists():
            iw = pd.read_parquet(path)
            symbols.update(iw["con_code"].unique())
    return symbols


def make_panel(start_date: str, end_date: str, history_days: int) -> pd.DataFrame:
    df = load_range(start_date, end_date)
    # Restrict to CSI300 constituents
    symbols = csi300_symbols(sorted(df["date"].unique()))
    df = df[df["symbol"].isin(symbols)]
    df = df[(df["open"] > 0) & (df["close"] > 0) & (df["volume"] > 0) & (df["close"] >= 1.0)]
    df = df.sort_values(["symbol", "date"])

    df["ret1"] = df.groupby("symbol")["close"].pct_change()
    for w in (5, 20, 60):
        df[f"ret{w}"] = df.groupby("symbol")["close"].pct_change(w)

    # momentum
    df["mom5"] = df["ret5"]
    df["mom20"] = df["ret20"]
    df["mom60"] = df["ret60"]

    # volatility
    for w in (20, 60):
        df[f"vol{w}"] = df.groupby("symbol")["ret1"].transform(lambda x: x.rolling(w, min_periods=w).std() * math.sqrt(252))

    # trend: close vs moving average
    for w in (20, 60):
        ma = df.groupby("symbol")["close"].transform(lambda x: x.rolling(w, min_periods=w).mean())
        df[f"trend{w}"] = (df["close"] - ma) / ma

    # volume/turnover features
    df["amt_ma20"] = df.groupby("symbol")["amount"].transform(lambda x: x.rolling(20, min_periods=20).mean())
    df["volume_ma20"] = df.groupby("symbol")["volume"].transform(lambda x: x.rolling(20, min_periods=20).mean())
    df["turnover20"] = df["volume"] / (df["volume_ma20"] + 1e-9)

    # valuation
    df["pe_ttm"] = df["pe_ttm"].replace({0: float("nan")})
    df["pb"] = df["pb"].replace({0: float("nan")})
    df["ep"] = 1 / df["pe_ttm"]
    df["bp"] = 1 / df["pb"]

    # size
    df["log_mv"] = np.log1p(df["total_mv"])

    # ranks per day
    for col in ["mom5", "mom20", "mom60", "vol20", "vol60", "trend20", "trend60", "turnover20", "ep", "bp", "log_mv"]:
        df[f"{col}_rank"] = df.groupby("date")[col].rank(pct=True)

    return df.dropna(subset=["close", "mom20", "vol20"]).sort_values(["date", "symbol"])


def build_observations(df: pd.DataFrame, history_days: int, periods: dict):
    feature_cols = ["volume", "amount", "turnover_rate", "pe_ttm", "pb",
                    "total_mv", "circ_mv",
                    "mom5", "mom20", "mom60", "vol20", "vol60", "trend20", "trend60",
                    "turnover20", "ep", "bp", "log_mv",
                    "mom5_rank", "mom20_rank", "mom60_rank", "vol20_rank", "vol60_rank",
                    "trend20_rank", "trend60_rank", "turnover20_rank", "ep_rank", "bp_rank", "log_mv_rank"]

    # Pivot for fast index-based access
    close = df.pivot(index="date", columns="symbol", values="close").sort_index()
    opening = df.pivot(index="date", columns="symbol", values="open").sort_index()
    dates = list(close.index)
    symbols = list(close.columns)

    # feature arrays per symbol
    feature_data = {c: df.pivot(index="date", columns="symbol", values=c).sort_index().values
                    for c in feature_cols}

    rows = []
    n = len(dates)
    for i, day in enumerate(dates):
        if i + 2 >= n or i < history_days - 1:
            continue
        label_day = dates[i + 2]
        next_day = dates[i + 1]
        # symbols that have data on day, next_day, label_day
        valid = close.iloc[i].notna() & close.iloc[i + 1].notna() & close.iloc[i + 2].notna()
        for j, symbol in enumerate(symbols):
            if not valid.iloc[j]:
                continue
            hist = [close.iloc[k].iloc[j] for k in range(i - history_days + 1, i + 1)]
            features = {c: float(feature_data[c][i, j]) for c in feature_cols}
            rows.append({
                "symbol": symbol,
                "date": day,
                "history": hist,
                "label_end": label_day,
                "forward_return": opening.iloc[i + 2, j] / opening.iloc[i + 1, j] - 1,
                "features": features,
            })

    # split
    result = {}
    for name in ("train", "validation", "test"):
        period = periods[name]
        start = period["start"].replace("-", "")
        end = period["end"].replace("-", "")
        part = [r for r in rows if start <= r["date"] <= r["label_end"] <= end]
        result[name] = part
    return result


def load_strategy(path: Path):
    spec = importlib.util.spec_from_file_location("strategy", path)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(path.read_text(), str(path), "exec"), mod.__dict__)
    return mod


def simulate(strategy, train_rows, rows, buy_cost=0.0005, sell_cost=0.0015):
    state = strategy.fit(train_rows)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["date"]].append(r)

    prior, equity, peak, max_dd = {}, 1.0, 1.0, 0.0
    returns, turnovers = [], []
    for day in sorted(grouped):
        batch = grouped[day]
        labels = {r["symbol"]: r["forward_return"] for r in batch}
        obs = [{"symbol": r["symbol"], "date": r["date"], "history": r["history"], "features": r["features"]} for r in batch]
        weights = strategy.allocate(obs, state)
        if not isinstance(weights, dict) or (set(weights) - set(labels)):
            raise ValueError("allocate must return weights for observable symbols only")
        weights = {s: float(w) for s, w in weights.items() if w > 0}
        if sum(weights.values()) > 1 + 1e-9:
            raise ValueError("weights must sum <= 1")

        symbols = set(prior) | set(weights)
        buys = sum(max(weights.get(s, 0) - prior.get(s, 0), 0) for s in symbols)
        sells = sum(max(prior.get(s, 0) - weights.get(s, 0), 0) for s in symbols)
        cost = buys * buy_cost + sells * sell_cost
        gross = sum(w * labels[s] for s, w in weights.items())
        net = (1 - cost) * (1 + gross) - 1
        equity *= 1 + net
        peak = max(peak, equity)
        max_dd = max(max_dd, 1 - equity / peak)
        returns.append(net)
        turnovers.append(buys + sells)
        prior = {s: w * (1 + labels[s]) / (1 + gross) for s, w in weights.items()}

    if not returns:
        raise ValueError("No evaluation dates")

    equity *= 1 - sum(prior.values()) * sell_cost
    returns[-1] = (1 + returns[-1]) * (1 - sum(prior.values()) * sell_cost) - 1
    sd = statistics.stdev(returns) if len(returns) > 1 else 0
    return {
        "days": len(returns),
        "total_return": equity - 1,
        "annual_return": equity ** (252 / len(returns)) - 1,
        "sharpe": statistics.mean(returns) / sd * math.sqrt(252) if sd > 1e-12 else 0.0,
        "max_drawdown": max_dd,
        "mean_turnover": statistics.mean(turnovers),
    }


def reward(metrics):
    return metrics["sharpe"]


def feasible(metrics, config):
    return (metrics["max_drawdown"] <= config["max_drawdown"] and
            metrics["days"] >= config["min_days"])


def target_met(metrics, score, config):
    return score >= config["target_reward"]


# ---------- runner ----------

def run_attempt(description: str):
    config = json.loads((ROOT / "config.json").read_text())
    periods = json.loads((ROOT / "periods.json").read_text())
    history_days = config["history_days"]

    if not (CACHE / "panel.json").exists():
        print("Preparing data...", file=sys.stderr)
        df = make_panel(config["start_date"], config["end_date"], history_days)
        obs = build_observations(df, history_days, periods)
        (CACHE / "panel.json").write_text(json.dumps({"config": config, "periods": periods, "obs": obs}))
    else:
        cached = json.loads((CACHE / "panel.json").read_text())
        if cached["config"] != config or cached["periods"] != periods:
            print("Config changed, rebuilding data...", file=sys.stderr)
            (CACHE / "panel.json").unlink()
            df = make_panel(config["start_date"], config["end_date"], history_days)
            obs = build_observations(df, history_days, periods)
            (CACHE / "panel.json").write_text(json.dumps({"config": config, "periods": periods, "obs": obs}))
        else:
            obs = cached["obs"]

    train, validation = obs["train"], obs["validation"]

    RUNS.mkdir(exist_ok=True)
    attempt_id = len(list(RUNS.glob("*"))) + 1
    attempt_dir = RUNS / f"{attempt_id:04d}"
    attempt_dir.mkdir()

    strategy_src = ROOT / "strategies" / "strategy.py"
    (attempt_dir / "strategy.py").write_bytes(strategy_src.read_bytes())

    mod = load_strategy(strategy_src)
    metrics = simulate(mod, train, validation, config["buy_cost"], config["sell_cost"])
    score = reward(metrics)
    ok = feasible(metrics, config)
    tm = ok and target_met(metrics, score, config)

    result = {
        "description": description,
        "metrics": metrics,
        "reward": score,
        "feasible": bool(ok),
        "target_met": bool(tm),
    }
    (attempt_dir / "result.json").write_text(json.dumps(result, indent=2))

    # Champion logic
    champion_path = RUNS / "champion.json"
    champion = json.loads(champion_path.read_text()) if champion_path.exists() else None
    better = ok and (champion is None or (tm, score) > (champion["target_met"], champion["reward"]))
    if better:
        (RUNS / "best.py").write_bytes(strategy_src.read_bytes())
        dump(champion_path, result)
    result["status"] = "keep" if better else "discard"
    print(json.dumps(result, indent=2))


def freeze():
    champion_path = RUNS / "champion.json"
    if not champion_path.exists():
        raise ValueError("No champion to freeze")
    (RUNS / "frozen.json").write_bytes(champion_path.read_bytes())
    print("Frozen.")


def test():
    frozen = json.loads((RUNS / "frozen.json").read_text())
    cached = json.loads((CACHE / "panel.json").read_text())
    config, periods, obs = cached["config"], cached["periods"], cached["obs"]
    mod = load_strategy(RUNS / "best.py")
    metrics = simulate(mod, obs["train"], obs["test"], config["buy_cost"], config["sell_cost"])
    print(json.dumps({"test_metrics": metrics, "validation": frozen}, indent=2))


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--description", default="baseline")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze()
    elif args.test:
        test()
    else:
        run_attempt(args.description)


if __name__ == "__main__":
    main()

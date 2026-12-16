# cell 2
from __future__ import annotations

import sys
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

# 把项目根目录加入路径（notebook 所在目录的父目录）
sys.path.insert(0, str(Path.cwd().parent))

from alphalab.data.index_weight import IndexWeightStore
from alphalab.lab import AlphaLab, Alpha158, LgbModel, Segment
from alphalab.lab.dataset import (
    process_drop_na,
    process_cs_norm,
    process_replace_inf,
)
from alphalab.backtest import StrategyConfig
from alphalab.backtest.data_provider import DataProvider
from alphalab.data.storage import Storage

# ============================================================
# 参数配置
# ============================================================
NAME = "csi300_lgb"
INDEX_SYMBOL = "000300.SH"

# 数据区间（需要预留 alpha158 的 60 天滚动窗口）
START_DATE = "20200101"
END_DATE = "20261231"

# 三段区间
TRAIN_PERIOD = ("20200101", "20231231")
VALID_PERIOD = ("20240201", "20240831")
TEST_PERIOD = ("20240901", "20261231")

# AlphaLab 工作空间
LAB_ROOT = Path.home() / ".agilab" / "lab"
LAB_NAME = "csi300"

lab = AlphaLab(LAB_ROOT / LAB_NAME)
print(f"Lab workspace: {lab.lab_path}")
# cell 4
def load_component_symbols(index_code: str, start: str, end: str) -> list[str]:
    """取时间区间内出现过的所有成分股代码"""
    start_year = int(start[:4])
    end_year = int(end[:4])
    store = IndexWeightStore()
    df = store.load_range(index_code, list(range(start_year, end_year + 1)))
    if df.empty:
        raise ValueError(f"未找到指数 {index_code} 成分股数据")
    return sorted(df["con_code"].unique().tolist())

component_symbols = load_component_symbols(INDEX_SYMBOL, START_DATE, END_DATE)
print(f"Component symbols: {len(component_symbols)}")
# cell 6
def load_daily_data(lab: AlphaLab, symbols: list[str], start: str, end: str) -> pd.DataFrame:
    """加载日线，并补充 vwap / factor 等字段"""
    extended_start = pd.to_datetime(start) - pd.Timedelta(days=120)
    extended_start = extended_start.strftime("%Y%m%d")

    df = lab.load_daily(
        symbols=symbols,
        start_date=extended_start,
        end_date=end,
        fields=["open", "high", "low", "close", "volume", "amount", "factor"],
    )
    if df.empty:
        raise ValueError("未加载到日线数据")

    if "vwap" not in df.columns:
        df["vwap"] = np.where(
            (df["volume"] > 0) & df["amount"].notna(),
            df["amount"] / df["volume"],
            (df["high"] + df["low"] + df["close"]) / 3.0,
        )

    if "factor" not in df.columns:
        df["factor"] = 1.0

    df = df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)
    return df

df = load_daily_data(lab, component_symbols, START_DATE, END_DATE)
print(f"Daily bars: {len(df)}, dates: {df['date'].min()} ~ {df['date'].max()}")
df.head()
# cell 8
def build_dataset(lab: AlphaLab, df: pd.DataFrame, progress: bool = True) -> Alpha158:
    """构建 Alpha158 数据集并预处理"""
    dataset = Alpha158(
        df,
        train_period=TRAIN_PERIOD,
        valid_period=VALID_PERIOD,
        test_period=TEST_PERIOD,
        label="ts_delay(close, -5) / ts_delay(close, -1) - 1",
    )

    dataset.add_processor("learn", process_replace_inf)
    dataset.add_processor("learn", partial(process_drop_na, names=["label"]))
    dataset.add_processor("learn", partial(process_cs_norm, names=["label"], method="zscore"))

    dataset.prepare_data(progress=progress, max_workers=1)
    dataset.process_data()

    return dataset

# 尝试从 lab 缓存加载 dataset（因子逻辑或数据更新后，建议手动删除 ~/.agilab/lab/csi300/dataset 缓存重新构建）
cache_path = lab.dataset_path / f"{NAME}.pkl"
if cache_path.exists():
    print(f"从缓存加载 dataset: {cache_path}")
    dataset = lab.load_dataset(NAME)
else:
    print("缓存未命中，开始构建 Alpha158 数据集...")
    dataset = build_dataset(lab, df)
    lab.save_dataset(NAME, dataset)
print(f"Dataset: features={len(dataset.feature_names)}, rows={len(dataset.raw_df)}")
# cell 10
# 滚动训练：每年滚动一次，用过去 4 年的数据训练，预测下一年\nimport lightgbm as lgb\nfrom alphalab.lab import Segment\n\ndef rolling_train_predict(dataset, train_years=4, predict_days=252):\n    """滚动训练并返回 TEST 段每个交易日的 signal"""\n    full_learn = dataset.learn_df.copy().reset_index(drop=True)\n    full_learn["date"] = full_learn["date"].astype(str)\n    dates = sorted(full_learn["date"].unique())\n    dates_dt = pd.to_datetime(dates)\n    date_to_idx = {d: i for i, d in enumerate(dates)}\n    \n    test_df = dataset.fetch_learn(Segment.TEST).copy().reset_index(drop=True)\n    test_df["date"] = test_df["date"].astype(str)\n    test_dates = sorted(test_df["date"].unique())\n    \n    all_preds = []\n    feature_cols = [c for c in full_learn.columns if c not in ["date", "symbol", "label"]]\n    \n    total_windows = (len(test_dates) + predict_days - 1) // predict_days\n    \n    for i, pred_start in enumerate(test_dates[::predict_days]):\n        pred_end_idx = min((i + 1) * predict_days - 1, len(test_dates) - 1)\n        pred_end = test_dates[pred_end_idx]\n        \n        # 训练数据：pred_start 之前 4 年的数据\n        pred_start_dt = pd.to_datetime(pred_start)\n        train_end_dt = pred_start_dt - pd.Timedelta(days=1)\n        train_start_dt = pred_start_dt - pd.DateOffset(years=train_years)\n        \n        mask = (dates_dt <= train_end_dt) & (dates_dt >= train_start_dt)\n        train_dates = [d for d, m in zip(dates, mask) if m]\n        \n        # 训练/验证集划分：训练数据最后 20% 做 valid\n        split_idx = int(len(train_dates) * 0.8)\n        train_part = train_dates[:split_idx]\n        valid_part = train_dates[split_idx:]\n        \n        train_df = full_learn[full_learn["date"].isin(train_part)]\n        valid_df = full_learn[full_learn["date"].isin(valid_part)]\n        \n        if train_df.empty or valid_df.empty:\n            continue\n        \n        X_train = train_df[feature_cols]\n        y_train = train_df["label"]\n        X_valid = valid_df[feature_cols]\n        y_valid = valid_df["label"]\n        \n        dtrain = lgb.Dataset(X_train, label=y_train)\n        dvalid = lgb.Dataset(X_valid, label=y_valid, reference=dtrain)\n        \n        params = {\n            "objective": "regression",\n            "learning_rate": 0.05,\n            "num_leaves": 31,\n            "seed": 42,\n        }\n        model = lgb.train(\n            params,\n            dtrain,\n            num_boost_round=200,\n            valid_sets=[dtrain, dvalid],\n            valid_names=["train", "valid"],\n            callbacks=[lgb.early_stopping(20, verbose=False)],\n        )\n        \n        # 预测未来 predict_days 个 TEST 交易日\n        pred_dates = test_dates[pred_end_idx - min(predict_days, pred_end_idx + 1 - i * predict_days) + 1:pred_end_idx + 1]\n        pred_df = full_learn[full_learn["date"].isin(pred_dates)].copy()\n        if pred_df.empty:\n            continue\n        \n        pred = model.predict(pred_df[feature_cols])\n        pred_df["signal"] = pred\n        all_preds.append(pred_df[["date", "symbol", "signal"]])\n        \n        print(f"rolling [{i+1}/{total_windows}] train={train_dates[0]}~{train_dates[-1]} predict={pred_dates[0]}~{pred_dates[-1]}")\n    \n    signal_df = pd.concat(all_preds, ignore_index=True)\n    return signal_df\n\nsignal_df = rolling_train_predict(dataset, train_years=4, predict_days=252)\nlab.save_signal(NAME, signal_df)\nprint(f"Signal saved: {len(signal_df)} rows, dates {signal_df['date'].min()} ~ {signal_df['date'].max()}")\nsignal_df.head()\n
# cell 12
# 滚动训练已在上面完成，signal_df 已保存\nprint(f"Signal saved: {len(signal_df)} rows")\nsignal_df.head()\n
# cell 14
# 如果前面没有运行滚动训练，尝试从缓存加载 signal\nif "signal_df" not in globals():\n    signal_df = lab.load_signal(NAME)\n    print(f"从缓存加载 signal: {len(signal_df)} rows")\n\nclass SignalDataProvider(DataProvider):\n    def __init__(self, signal: pd.DataFrame):\n        self.signal = signal.copy()\n        self.signal["date"] = self.signal["date"].astype(str)\n        self.storage = Storage()\n\n    def load_bars(self, symbols: list[str], start_date: str, end_date: str | None = None) -> pd.DataFrame:\n        if end_date is None:\n            end_date = start_date\n        years = list(range(int(start_date[:4]), int(end_date[:4]) + 1))\n        parts = []\n        for year in years:\n            df = self.storage.load_daily(year)\n            if df is not None and not df.empty:\n                parts.append(df)\n        if not parts:\n            return pd.DataFrame()\n        df = pd.concat(parts, ignore_index=True)\n        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y%m%d")\n        df = df.rename(columns={"trade_date": "date"})\n        df = df[df["symbol"].isin(symbols)]\n        df = df[(df["date"] >= start_date) & (df["date"] <= end_date)]\n        df = df.merge(self.signal, on=["date", "symbol"], how="left")\n        return df\n\n    def load_benchmark(self, benchmark: str, start_date: str, end_date: str | None = None) -> pd.Series:\n        df = self.load_bars([benchmark], start_date, end_date)\n        if df.empty:\n            return pd.Series(dtype=float)\n        df["date"] = pd.to_datetime(df["date"])\n        df = df.sort_values("date").set_index("date")\n        return df["close"].pct_change().fillna(0)\n\nclass SignalStrategyConfig(StrategyConfig):\n    def __init__(self, signal: pd.DataFrame, symbols: list[str], start_date: str, end_date: str):\n        super().__init__()\n        self.symbols = symbols\n        self.start_date = start_date\n        self.end_date = end_date\n        self.order_by = "signal"\n        self.order_by_topk = 30\n        self.weight = "WeightEqually"\n        self.period = "RunDaily"\n        self.order_by_signal = signal\n\nfrom alphalab.backtest.engine import Engine\nfrom alphalab.backtest.performance import PerformanceOne\n\nsymbols = signal_df["symbol"].unique().tolist()\nstart_date = signal_df["date"].min()\nend_date = signal_df["date"].max()\n\nconfig = SignalStrategyConfig(signal_df, symbols, start_date, end_date)\nengine = Engine(data_provider=SignalDataProvider(signal_df))\nengine.run(config)\n\nperf = PerformanceOne(engine)\nmetrics, equity, benchmark, drawdown = perf.calculate_statistics()\n\nfor k, v in metrics.items():\n    print(f"{k}: {v}")\n
# cell 16
import pickle
from pathlib import Path

result_path = lab.lab_path / f"{NAME}_backtest.pkl"

# 如果前面没有运行回测，尝试从缓存加载
if "equity" not in globals():
    if result_path.exists():
        with open(result_path, "rb") as f:
            cached = pickle.load(f)
        equity = cached["equity"]
        benchmark = cached["benchmark"]
        drawdown = cached["drawdown"]
        metrics = cached["metrics"]
        print(f"从缓存加载回测结果: {result_path}")
    else:
        print(f"警告: 没有找到回测缓存: {result_path}，请先运行前面的回测 cell。")

# 只有当变量都存在时才保存
if all(k in globals() for k in ("equity", "benchmark", "drawdown", "metrics")):
    with open(result_path, "wb") as f:
        pickle.dump({"equity": equity, "benchmark": benchmark, "drawdown": drawdown, "metrics": metrics}, f)
    print(f"回测结果已保存: {result_path}, equity={len(equity)}")
# cell 18
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

# 单独执行本 cell 时的 fallback
if "equity" not in globals():
    import pickle
    result_path = lab.lab_path / f"{NAME}_backtest.pkl"
    if result_path.exists():
        with open(result_path, "rb") as f:
            cached = pickle.load(f)
        equity = cached["equity"]
        benchmark = cached["benchmark"]
        drawdown = cached["drawdown"]
        metrics = cached["metrics"]

if "equity" not in globals():
    print(f"警告: 没有找到回测缓存，请先运行回测 cell。")
else:
    def _dict_to_df(d: dict, name: str) -> pd.DataFrame:
        df = pd.DataFrame.from_dict(d, orient="index", columns=[name])
        df.index.name = "date"
        df = df.reset_index()
        df["date"] = df["date"].astype(str)
        return df

    equity_df = _dict_to_df(equity, "strategy").set_index("date")
    bench_df = _dict_to_df(benchmark, "benchmark").set_index("date")
    dd_df = _dict_to_df(drawdown, "drawdown").set_index("date")

    combined = equity_df.join(bench_df, how="outer").sort_index()
    combined.index = pd.to_datetime(combined.index)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})

    axes[0].plot(combined.index, combined["strategy"], label="Strategy", linewidth=1.2)
    axes[0].plot(combined.index, combined["benchmark"], label="CSI300", linewidth=1.2, alpha=0.8)
    axes[0].set_ylabel("Cumulative Return")
    axes[0].set_title(f"{NAME} Strategy vs Benchmark")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, alpha=0.3)

    axes[1].fill_between(pd.to_datetime(dd_df.index), dd_df["drawdown"].astype(float).values, 0, color="red", alpha=0.3)
    axes[1].set_ylabel("Drawdown")
    axes[1].set_xlabel("Date")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_png = Path.cwd() / "scripts" / f"{NAME}_curve.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"曲线已保存: {out_png}")

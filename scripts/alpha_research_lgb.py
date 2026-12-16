"""
Alpha158 + LightGBM 研究流程复现

参考：vnpy/examples/alpha_research/research_workflow_lgb.ipynb
适配 alphalab 现有数据层（alphalab.data / alphalab.lab / alphalab.backtest）

流程：
1. 加载沪深300成分股日线数据
2. 用 Alpha158 计算特征
3. 训练 LightGBM 模型
4. 预测并生成 signal
5. 用 alphalab.backtest 做 top-k 回测
"""

from __future__ import annotations

import sys
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

# 把项目根目录加入路径
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphalab.lab import AlphaLab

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
START_DATE = "20230101"
END_DATE = "20241231"

# 三段区间
TRAIN_PERIOD = ("20240101", "20240630")
VALID_PERIOD = ("20240701", "20240831")
TEST_PERIOD = ("20240901", "20241231")

# AlphaLab 工作空间（默认 ~/.agilab/lab/csi300，可由命令行 --lab-root 覆盖）
LAB_ROOT: Path | None = None
LAB_NAME = "csi300"


# ============================================================
# 1. 数据加载
# ============================================================

def load_component_symbols(index_code: str, start: str, end: str) -> list[str]:
    """取时间区间内出现过的所有成分股代码"""
    start_year = int(start[:4])
    end_year = int(end[:4])
    store = IndexWeightStore()
    df = store.load_range(index_code, list(range(start_year, end_year + 1)))
    if df.empty:
        raise ValueError(f"未找到指数 {index_code} 成分股数据")
    return sorted(df["con_code"].unique().tolist())


def load_daily_data(lab: AlphaLab, symbols: list[str], start: str, end: str) -> pd.DataFrame:
    """加载日线，并补充 vwap / factor 等字段"""
    # 数据区间向前扩展 100 天用于计算时序因子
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

    # 计算 vwap（若不存在）：vwap = amount / volume，缺失时用 (high+low+close)/3
    if "vwap" not in df.columns:
        df["vwap"] = np.where(
            (df["volume"] > 0) & df["amount"].notna(),
            df["amount"] / df["volume"],
            (df["high"] + df["low"] + df["close"]) / 3.0,
        )

    # 确保 factor 存在
    if "factor" not in df.columns:
        df["factor"] = 1.0

    # 过滤到目标区间
    df = df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)
    return df


# ============================================================
# 2. 特征计算
# ============================================================

def build_dataset(lab: AlphaLab, df: pd.DataFrame) -> Alpha158:
    """构建 Alpha158 数据集并预处理"""
    dataset = Alpha158(
        df,
        train_period=TRAIN_PERIOD,
        valid_period=VALID_PERIOD,
        test_period=TEST_PERIOD,
        label="ts_delay(close, -5) / ts_delay(close, -1) - 1",
    )

    # 预处理器：去 inf、去 label 缺失值、label 截面 zscore 标准化
    dataset.add_processor("learn", process_replace_inf)
    dataset.add_processor("learn", partial(process_drop_na, names=["label"]))
    dataset.add_processor("learn", partial(process_cs_norm, names=["label"], method="zscore"))

    # 准备特征
    dataset.prepare_data()

    # 执行预处理
    dataset.process_data()

    return dataset


# ============================================================
# 3. 模型训练
# ============================================================

def train_model(lab: AlphaLab, dataset: Alpha158) -> LgbModel:
    """训练 LightGBM 模型"""
    model = LgbModel(seed=42, num_boost_round=200, early_stopping_rounds=20)
    model.fit(dataset)
    return model


# ============================================================
# 4. 预测信号
# ============================================================

def generate_signal(dataset: Alpha158, model: LgbModel) -> pd.DataFrame:
    """生成测试集 signal: date, symbol, signal"""
    pred = model.predict(dataset, Segment.TEST)

    # 与 predict 使用的 learn_df 对齐（已去除 label 缺失行）
    df_test = dataset.fetch_learn(Segment.TEST).copy().reset_index(drop=True)
    if len(df_test) != len(pred):
        raise ValueError(f"learn_df length {len(df_test)} != prediction length {len(pred)}")
    df_test["signal"] = pred

    # 只保留必要列
    return df_test[["date", "symbol", "signal"]].reset_index(drop=True)


# ============================================================
# 5. 回测
# ============================================================

class SignalDataProvider(DataProvider):
    """把 signal 当 order_by 的数据提供器"""

    def __init__(self, signal: pd.DataFrame):
        self.signal = signal.copy()
        self.signal["date"] = self.signal["date"].astype(str)
        self.storage = Storage()

    def load_bars(self, symbols: list[str], start_date: str, end_date: str | None = None) -> pd.DataFrame:
        if end_date is None:
            end_date = start_date
        years = sorted({int(start_date[:4]), int(end_date[:4])})
        parts = []
        for year in years:
            df = self.storage.load_daily(year)
            if df is not None and not df.empty:
                parts.append(df)
        if not parts:
            return pd.DataFrame()
        df = pd.concat(parts, ignore_index=True)
        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y%m%d")
        df = df.rename(columns={"trade_date": "date"})
        df = df[df["symbol"].isin(symbols)]
        df = df[(df["date"] >= start_date) & (df["date"] <= end_date)]
        df = df.merge(self.signal, on=["date", "symbol"], how="left")
        return df

    def load_benchmark(self, benchmark: str, start_date: str, end_date: str | None = None) -> pd.Series:
        df = self.load_bars([benchmark], start_date, end_date)
        if df.empty:
            return pd.Series(dtype=float)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").set_index("date")
        return df["close"].pct_change().fillna(0)


class SignalStrategyConfig(StrategyConfig):
    """基于 signal 排序的选股策略"""

    def __init__(self, signal: pd.DataFrame, symbols: list[str], start_date: str, end_date: str):
        super().__init__()
        self.symbols = symbols
        self.start_date = start_date
        self.end_date = end_date
        self.order_by = "signal"
        self.order_by_topk = 30
        self.weight = "WeightEqually"
        self.period = "RunDaily"
        self.order_by_signal = signal


def backtest_signal(signal_df: pd.DataFrame, lab: AlphaLab) -> dict:
    """用 alphalab.backtest 做 top-k 等权轮动回测，并把结果指标保存到 lab 工作空间"""
    from alphalab.backtest.engine import Engine
    from alphalab.backtest.strategy import StrategyConfig
    from alphalab.backtest.performance import PerformanceOne

    symbols = signal_df["symbol"].unique().tolist()
    start_date = signal_df["date"].min()
    end_date = signal_df["date"].max()

    config = SignalStrategyConfig(signal_df, symbols, start_date, end_date)
    engine = Engine(data_provider=SignalDataProvider(signal_df))
    engine.run(config)

    perf = PerformanceOne(engine)
    metrics, equity, benchmark, drawdown = perf.calculate_statistics()

    # 保存回测结果（PerformanceOne 已把序列转成 dict，这里还原为 DataFrame）
    def _dict_to_df(d: dict, name: str) -> pd.DataFrame:
        df = pd.DataFrame.from_dict(d, orient="index", columns=[name])
        df.index.name = "date"
        df = df.reset_index()
        df["date"] = df["date"].astype(str)
        return df

    lab.save_signal(f"{NAME}_equity", _dict_to_df(equity, "equity"))
    lab.save_signal(f"{NAME}_drawdown", _dict_to_df(drawdown, "drawdown"))
    lab.save_signal(f"{NAME}_benchmark", _dict_to_df(benchmark, "benchmark"))

    # 指标保存为 CSV
    metrics_df = pd.DataFrame(
        [(k, str(v) if isinstance(v, (pd.Timestamp, datetime)) else v) for k, v in metrics.items()],
        columns=["metric", "value"],
    )
    metrics_df.to_csv(lab.signal_path / f"{NAME}_metrics.csv", index=False, encoding="utf-8-sig")

    print("\n=== 回测绩效 ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    return metrics


# ============================================================
# 主流程
# ============================================================

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Alpha158 + LightGBM 研究流程")
    parser.add_argument("--lab-root", type=str, default=None, help="lab 工作空间根目录，默认 ~/.agilab/lab")
    args = parser.parse_args()

    global LAB_ROOT
    if args.lab_root:
        LAB_ROOT = Path(args.lab_root)
    else:
        LAB_ROOT = Path.home() / ".agilab" / "lab"

    lab = AlphaLab(LAB_ROOT / LAB_NAME)
    print(f"Lab workspace: {lab.lab_path}")

    # 1) 成分股
    print(f"Loading component symbols for {INDEX_SYMBOL} ...")
    component_symbols = load_component_symbols(INDEX_SYMBOL, START_DATE, END_DATE)
    print(f"Component symbols: {len(component_symbols)}")

    # 2) 日线
    print("Loading daily bars ...")
    df = load_daily_data(lab, component_symbols, START_DATE, END_DATE)
    print(f"Daily bars: {len(df)}, dates: {df['date'].min()} ~ {df['date'].max()}")

    # 3) 构建数据集
    print("Building Alpha158 dataset ...")
    dataset = build_dataset(lab, df)
    lab.save_dataset(NAME, dataset)
    print(f"Dataset saved: features={len(dataset.feature_names)}, rows={len(dataset.raw_df)}")

    # 4) 训练模型
    print("Training LightGBM ...")
    model = train_model(lab, dataset)
    lab.save_model(NAME, model)
    print("Model saved.")

    # 5) 生成 signal
    print("Generating signal ...")
    signal_df = generate_signal(dataset, model)
    lab.save_signal(NAME, signal_df)
    print(f"Signal saved: {len(signal_df)} rows")
    print(signal_df.head())

    # 6) 回测
    print("Running backtest ...")
    metrics = backtest_signal(signal_df, lab)
    return metrics


if __name__ == "__main__":
    main()

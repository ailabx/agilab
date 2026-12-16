"""
AlphaLab 工作空间

参考 vnpy/alpha/lab.py，但完全基于 pandas 和 alphalab 现有数据层。
Workspace 根目录：~/.agilab/lab
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, List, Optional

import pandas as pd

from alphalab.config import DATALAKE_DIR
from alphalab.data.storage import Storage

from .dataset import AlphaDataset
from .model import AlphaModel


LAB_ROOT = Path.home() / ".agilab" / "lab"
LAB_ROOT.mkdir(parents=True, exist_ok=True)


class AlphaLab:
    """Alpha 研究工作空间"""

    def __init__(self, lab_path: Optional[str | Path] = None) -> None:
        self.lab_path: Path = Path(lab_path) if lab_path else LAB_ROOT
        self.lab_path.mkdir(parents=True, exist_ok=True)

        self.dataset_path = self.lab_path / "dataset"
        self.model_path = self.lab_path / "model"
        self.signal_path = self.lab_path / "signal"
        self.raw_path = self.lab_path / "raw"

        for path in [self.dataset_path, self.model_path, self.signal_path, self.raw_path]:
            path.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 数据加载（复用 alphalab.data.Storage）
    # ------------------------------------------------------------------
    def load_daily(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        fields: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        从 alphalab.data.Storage 加载日线数据。
        返回长表 DataFrame，包含 date, symbol, open/high/low/close/volume/amount 等字段。
        """
        storage = Storage()

        start_year = int(start_date[:4])
        end_year = int(end_date[:4])

        parts = []
        for year in range(start_year, end_year + 1):
            df = storage.load_daily(year)
            if df is None or df.empty:
                continue
            parts.append(df)

        if not parts:
            return pd.DataFrame()

        df = pd.concat(parts, ignore_index=True)
        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y%m%d")
        df = df.rename(columns={"trade_date": "date"})

        if symbols:
            df = df[df["symbol"].isin(symbols)]

        df = df[(df["date"] >= start_date) & (df["date"] <= end_date)]

        if fields:
            cols = [c for c in ["date", "symbol"] + fields if c in df.columns]
            df = df[cols]

        return df.sort_values(["date", "symbol"]).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Dataset 持久化
    # ------------------------------------------------------------------
    def save_dataset(self, name: str, dataset: AlphaDataset) -> None:
        file_path = self.dataset_path / f"{name}.pkl"
        with open(file_path, "wb") as f:
            pickle.dump(dataset, f)

    def load_dataset(self, name: str) -> AlphaDataset:
        file_path = self.dataset_path / f"{name}.pkl"
        if not file_path.exists():
            raise FileNotFoundError(f"Dataset {name} does not exist")
        with open(file_path, "rb") as f:
            return pickle.load(f)

    def remove_dataset(self, name: str) -> None:
        file_path = self.dataset_path / f"{name}.pkl"
        if file_path.exists():
            file_path.unlink()

    def list_datasets(self) -> List[str]:
        return [p.stem for p in self.dataset_path.glob("*.pkl")]

    # ------------------------------------------------------------------
    # Model 持久化
    # ------------------------------------------------------------------
    def save_model(self, name: str, model: AlphaModel) -> None:
        file_path = self.model_path / f"{name}.pkl"
        with open(file_path, "wb") as f:
            pickle.dump(model, f)

    def load_model(self, name: str) -> AlphaModel:
        file_path = self.model_path / f"{name}.pkl"
        if not file_path.exists():
            raise FileNotFoundError(f"Model {name} does not exist")
        with open(file_path, "rb") as f:
            return pickle.load(f)

    def remove_model(self, name: str) -> None:
        file_path = self.model_path / f"{name}.pkl"
        if file_path.exists():
            file_path.unlink()

    def list_models(self) -> List[str]:
        return [p.stem for p in self.model_path.glob("*.pkl")]

    # ------------------------------------------------------------------
    # Signal 持久化
    # ------------------------------------------------------------------
    def save_signal(self, name: str, signal: pd.DataFrame) -> None:
        file_path = self.signal_path / f"{name}.parquet"
        signal.to_parquet(file_path, index=False)

    def load_signal(self, name: str) -> pd.DataFrame:
        file_path = self.signal_path / f"{name}.parquet"
        if not file_path.exists():
            raise FileNotFoundError(f"Signal {name} does not exist")
        return pd.read_parquet(file_path)

    def remove_signal(self, name: str) -> None:
        file_path = self.signal_path / f"{name}.parquet"
        if file_path.exists():
            file_path.unlink()

    def list_signals(self) -> List[str]:
        return [p.stem for p in self.signal_path.glob("*.parquet")]

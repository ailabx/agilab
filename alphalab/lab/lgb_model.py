"""
LightGBM 模型实现（纯 pandas）

参考 vnpy/alpha/model/models/lgb_model.py，但使用 alphalab 的 AlphaDataset。
"""

from typing import Optional

import numpy as np

from .dataset import AlphaDataset, Segment
from .model import AlphaModel

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None  # type: ignore


class LgbModel(AlphaModel):
    """基于 LightGBM 的 alpha 预测模型"""

    def __init__(
        self,
        objective: str = "regression",
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        num_boost_round: int = 1000,
        early_stopping_rounds: int = 50,
        log_evaluation_period: int = 0,
        seed: Optional[int] = None,
    ) -> None:
        if lgb is None:
            raise ImportError("使用 LgbModel 需要安装 lightgbm")

        self.params = {
            "objective": objective,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "seed": seed,
        }
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.log_evaluation_period = log_evaluation_period
        self.model: Optional[lgb.Booster] = None

    def _prepare_data(self, dataset: AlphaDataset) -> tuple:
        """构建 train / valid 的 X, y"""
        X_train, y_train = dataset.fetch_features_label(Segment.TRAIN)
        X_valid, y_valid = dataset.fetch_features_label(Segment.VALID)

        # 移除 label 与索引列（如果存在）
        for col in ["date", "symbol", "label"]:
            if col in X_train.columns:
                X_train = X_train.drop(columns=[col])
                X_valid = X_valid.drop(columns=[col])

        return X_train, y_train, X_valid, y_valid

    def fit(self, dataset: AlphaDataset) -> None:
        X_train, y_train, X_valid, y_valid = self._prepare_data(dataset)

        train_data = lgb.Dataset(X_train, label=y_train)
        valid_data = lgb.Dataset(X_valid, label=y_valid, reference=train_data)

        callbacks = []
        if self.early_stopping_rounds:
            callbacks.append(lgb.early_stopping(self.early_stopping_rounds, verbose=False))
        if self.log_evaluation_period:
            callbacks.append(lgb.log_evaluation(self.log_evaluation_period))

        self.model = lgb.train(
            self.params,
            train_data,
            num_boost_round=self.num_boost_round,
            valid_sets=[train_data, valid_data],
            valid_names=["train", "valid"],
            callbacks=callbacks,
        )

    def predict(self, dataset: AlphaDataset, segment: Segment) -> np.ndarray:
        if self.model is None:
            raise ValueError("model is not fitted yet")
        X, _ = dataset.fetch_features_label(segment)
        for col in ["date", "symbol", "label"]:
            if col in X.columns:
                X = X.drop(columns=[col])
        return self.model.predict(X)

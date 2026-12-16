"""
AlphaModel 抽象接口

参考 vnpy/alpha/model/template.py，使用 alphalab 自身的 AlphaDataset 作为入参。
"""

from abc import ABCMeta, abstractmethod
from typing import Any

import numpy as np

from .dataset import AlphaDataset, Segment


class AlphaModel(metaclass=ABCMeta):
    """机器学习模型抽象基类"""

    @abstractmethod
    def fit(self, dataset: AlphaDataset) -> None:
        """训练模型"""
        pass

    @abstractmethod
    def predict(self, dataset: AlphaDataset, segment: Segment) -> np.ndarray:
        """预测"""
        pass

    def detail(self) -> Any:
        """输出模型详细信息"""
        return None

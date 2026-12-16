"""
AlphaLab 研究实验室（纯 pandas 实现）

参考 vnpy alpha 的 model / dataset / lab 设计，复用 alphalab 现有基础设施：
- 数据读取：alphalab.data.storage.Storage
- 表达式计算：alphalab.factors.expression.ExpressionEngine
- 回测对接：alphalab.backtest.data_provider.DataProvider

核心对象：
- Segment：数据分段枚举（TRAIN/VALID/TEST）
- AlphaDataset：因子数据集，支持表达式特征、label、分段、预处理
- AlphaModel：机器学习模型抽象
- LgbModel：默认 LightGBM 实现
- AlphaLab：研究工作空间，持久化 dataset / model / signal
"""

from .dataset import AlphaDataset, Segment
from .model import AlphaModel
from .lab import AlphaLab
from .datasets import Alpha101, Alpha158

try:
    from .lgb_model import LgbModel
except ImportError:
    LgbModel = None  # type: ignore


__all__ = [
    "Segment",
    "AlphaDataset",
    "AlphaModel",
    "LgbModel",
    "AlphaLab",
    "Alpha101",
    "Alpha158",
]

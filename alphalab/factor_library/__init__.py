"""AlphaLab 因子库管理模块。

提供因子的元数据管理、版本快照、计算调度和生命周期管理能力。
"""

from .models import FactorDef, ValidationResult, ComputeLog, FactorSource, FormulaType
from .repository import FactorRepository
from .service import FactorLibraryService

try:
    from .api import router as factor_api_router
except ImportError:  # FastAPI 等依赖缺失时允许部分导入
    factor_api_router = None  # type: ignore

try:
    from .templates import router as factor_library_router
except ImportError:
    factor_library_router = None  # type: ignore

__all__ = [
    "FactorDef",
    "ValidationResult",
    "ComputeLog",
    "FactorSource",
    "FormulaType",
    "FactorRepository",
    "FactorLibraryService",
    "factor_api_router",
]

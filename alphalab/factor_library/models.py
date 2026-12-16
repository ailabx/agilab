"""因子库模型定义"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class FactorSource(str, Enum):
    PRESET = "preset"
    USER = "user"


class FormulaType(str, Enum):
    EXPRESSION = "expression"
    PYTHON = "python"


class FactorStatus(str, Enum):
    ACTIVE = "active"
    DISABLED = "disabled"
    DEPRECATED = "deprecated"


@dataclass
class FactorDef:
    """因子定义"""

    name: str
    display_name: str
    formula_type: FormulaType
    formula: str
    source: FactorSource = FactorSource.USER
    category: str = "未分类"
    sub_category: str = ""
    description: str = ""
    dependencies: List[str] = field(default_factory=list)
    parameters: Dict[str, Any] = field(default_factory=dict)
    outputs: List[str] = field(default_factory=list)
    is_active: bool = True
    version: int = 1
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)
    id: Optional[int] = None

    def __post_init__(self):
        if self.outputs is None or len(self.outputs) == 0:
            self.outputs = [self.name]
        if self.created_at is None:
            self.created_at = datetime.now().isoformat()
        if self.updated_at is None:
            self.updated_at = self.created_at

    def to_record(self) -> Dict[str, Any]:
        """转成数据库存储的 dict"""
        import json

        return {
            "id": self.id,
            "name": self.name,
            "display_name": self.display_name,
            "formula_type": self.formula_type.value,
            "formula": self.formula,
            "source": self.source.value,
            "category": self.category,
            "sub_category": self.sub_category,
            "description": self.description,
            "dependencies": json.dumps(self.dependencies, ensure_ascii=False),
            "parameters": json.dumps(self.parameters, ensure_ascii=False),
            "outputs": json.dumps(self.outputs, ensure_ascii=False),
            "is_active": 1 if self.is_active else 0,
            "version": self.version,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "extra": json.dumps(self.extra, ensure_ascii=False),
        }

    @classmethod
    def from_record(cls, record: Dict[str, Any]) -> "FactorDef":
        """从数据库 dict 恢复"""
        import json

        def _json_loads(s: Any):
            if s is None:
                return []
            if isinstance(s, str):
                try:
                    return json.loads(s)
                except Exception:
                    return []
            return []

        return cls(
            id=record.get("id"),
            name=record["name"],
            display_name=record["display_name"],
            formula_type=FormulaType(record["formula_type"]),
            formula=record["formula"],
            source=FactorSource(record["source"]),
            category=record.get("category", "未分类"),
            sub_category=record.get("sub_category", ""),
            description=record.get("description", ""),
            dependencies=_json_loads(record.get("dependencies")),
            parameters=_json_loads(record.get("parameters")),
            outputs=_json_loads(record.get("outputs")) or [record["name"]],
            is_active=bool(record.get("is_active", 1)),
            version=record.get("version", 1),
            created_at=record.get("created_at"),
            updated_at=record.get("updated_at"),
            extra=_json_loads(record.get("extra")),
        )


@dataclass
class ValidationResult:
    """因子验证结果"""

    valid: bool
    message: str = ""
    nan_ratio: float = 0.0
    inf_ratio: float = 0.0
    constant: bool = False
    sample_count: int = 0


@dataclass
class ComputeLog:
    """因子计算日志"""

    id: Optional[int]
    factor_name: str
    year: int
    status: str  # pending / running / success / failed
    records: Optional[int] = None
    nan_ratio: Optional[float] = None
    coverage: Optional[float] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    error_message: Optional[str] = None

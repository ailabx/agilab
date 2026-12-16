"""因子库业务服务层"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import yaml
except ImportError:  # type: ignore
    yaml = None

from alphalab.lab.factors.compute import FactorComputer
from alphalab.lab.factors.storage import FactorStorage
from alphalab.lab.factors.expression import ExpressionEngine

from .models import ComputeLog, FactorDef, FactorSource, FormulaType, ValidationResult
from .repository import FactorRepository

import pandas as pd


class FactorLibraryService:
    """因子库业务服务"""

    def __init__(self, repo: Optional[FactorRepository] = None):
        self.repo = repo or FactorRepository()
        self.computer = FactorComputer()
        self.storage = FactorStorage()
        self.engine = ExpressionEngine()

    # ----------------- 预置因子同步 -----------------

    def sync_builtin_factors(self, preset_path: Optional[str] = None):
        """从 YAML 同步预置因子"""
        if yaml is None:
            raise ImportError("请先安装 PyYAML: pip install pyyaml")
        path = preset_path or str(Path(__file__).with_name("presets.yaml"))
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        presets = data.get("factors", [])
        return self.repo.sync_presets(presets)

    # ----------------- 因子 CRUD -----------------

    def list_factors(self, **kwargs) -> List[FactorDef]:
        return self.repo.list_factors(**kwargs)

    def get_factor(self, name: str) -> Optional[FactorDef]:
        return self.repo.get_factor(name)

    def create_factor(self, data: Dict[str, Any]) -> FactorDef:
        factor = FactorDef(
            name=data["name"],
            display_name=data.get("display_name") or data["name"],
            formula_type=FormulaType(data.get("formula_type", "expression")),
            formula=data["formula"],
            source=FactorSource.USER,
            category=data.get("category", "未分类"),
            sub_category=data.get("sub_category", ""),
            description=data.get("description", ""),
            dependencies=data.get("dependencies", []),
            parameters=data.get("parameters", {}),
            outputs=data.get("outputs") or [data["name"]],
            is_active=data.get("is_active", True),
        )
        # 自动推断依赖字段
        if not factor.dependencies and factor.formula_type == FormulaType.EXPRESSION:
            factor.dependencies = self.infer_dependencies(factor.formula)
        return self.repo.create_factor(factor)

    def update_factor(self, name: str, data: Dict[str, Any]) -> FactorDef:
        if "formula" in data and "dependencies" not in data:
            data["dependencies"] = self.infer_dependencies(data["formula"])
        return self.repo.update_factor(name, data)

    def delete_factor(self, name: str):
        self.repo.delete_factor(name)

    def copy_factor(self, name: str, new_name: str) -> FactorDef:
        return self.repo.copy_factor(name, new_name)

    # ----------------- 验证 -----------------

    def infer_dependencies(self, formula: str) -> List[str]:
        """从表达式中提取依赖字段（简单实现）"""
        deps = []
        known = {
            "open", "high", "low", "close", "volume", "amount",
            "turnover_rate", "turnover_rate_f", "volume_ratio",
            "pe", "pe_ttm", "pb", "ps", "ps_ttm", "dv_ratio", "dv_ttm",
            "total_share", "float_share", "free_share", "total_mv", "circ_mv",
        }
        for field in known:
            if field in formula:
                deps.append(field)
        return deps

    def validate_expression(self, formula: str) -> ValidationResult:
        """在样本数据上验证表达式是否可执行"""
        import numpy as np

        try:
            # 构造 100 行 × N 股票的模拟面板数据（矩阵式）
            dates = pd.date_range("2024-01-01", periods=100, freq="B")  # type: ignore
            symbols = ["000001.SZ", "000002.SZ"]
            np.random.seed(42)
            close = pd.DataFrame(np.random.rand(len(dates), len(symbols)) + 10, index=dates, columns=symbols)
            open_ = close + pd.DataFrame(np.random.randn(len(dates), len(symbols)) * 0.1, index=dates, columns=symbols)
            high = close + abs(pd.DataFrame(np.random.randn(len(dates), len(symbols)) * 0.2, index=dates, columns=symbols))
            low = close - abs(pd.DataFrame(np.random.randn(len(dates), len(symbols)) * 0.2, index=dates, columns=symbols))
            volume = pd.DataFrame(np.abs(np.random.randn(len(dates), len(symbols)) * 10000), index=dates, columns=symbols)
            amount = volume * close * 10
            turnover_rate = pd.DataFrame(np.abs(np.random.randn(len(dates), len(symbols)) * 0.01), index=dates, columns=symbols)
            pe_ttm = pd.DataFrame(np.abs(np.random.randn(len(dates), len(symbols)) * 20 + 15), index=dates, columns=symbols)
            pb = pd.DataFrame(np.abs(np.random.randn(len(dates), len(symbols)) * 3 + 2), index=dates, columns=symbols)
            total_mv = pd.DataFrame(np.abs(np.random.randn(len(dates), len(symbols)) * 1e8 + 1e9), index=dates, columns=symbols)

            inputs = {
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                "amount": amount,
                "turnover_rate": turnover_rate,
                "pe_ttm": pe_ttm,
                "pb": pb,
                "total_mv": total_mv,
            }
            result = self.engine.eval(formula, inputs)
            if result is None:
                return ValidationResult(valid=False, message="表达式返回 None")
            total = result.size
            nan_ratio = float(result.isna().sum().sum() / total)
            inf_count = int(np.isinf(result.to_numpy()).sum())
            inf_ratio = float(inf_count / total)
            unique = result.stack().dropna().nunique()
            return ValidationResult(
                valid=True,
                message="验证通过",
                nan_ratio=nan_ratio,
                inf_ratio=inf_ratio,
                constant=unique <= 1,
                sample_count=total,
            )
        except Exception as e:
            return ValidationResult(valid=False, message=str(e))

    # ----------------- 计算调度 -----------------

    def compute_factor(self, name: str, year: int, force: bool = False) -> Dict[str, Any]:
        """触发单个因子计算"""
        factor = self.repo.get_factor(name)
        if factor is None:
            raise ValueError(f"因子 {name} 不存在")

        log_id = self.repo.create_compute_log(name, year)
        self.repo.update_compute_log(log_id, status="running", started_at=self._now())

        try:
            self.storage.update_year(year, factor_names=[name], force=force)
            df = self.storage.load(year)
            if name in df.columns:
                col = df[name]
                total = col.size
                nan_ratio = float(col.isna().sum() / total)
                coverage = float(col.notna().sum() / total)
                self.repo.update_compute_log(
                    log_id,
                    status="success",
                    finished_at=self._now(),
                    records=int(total),
                    nan_ratio=nan_ratio,
                    coverage=coverage,
                )
                return {"status": "success", "factor": name, "year": year, "records": total, "nan_ratio": nan_ratio}
            else:
                raise ValueError(f"因子 {name} 未出现在计算结果中")
        except Exception as e:
            self.repo.update_compute_log(
                log_id,
                status="failed",
                finished_at=self._now(),
                error_message=str(e),
            )
            raise

    def list_compute_logs(self, **kwargs) -> List[ComputeLog]:
        return self.repo.list_compute_logs(**kwargs)

    @staticmethod
    def _now() -> str:
        from datetime import datetime
        return datetime.now().isoformat()

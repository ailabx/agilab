"""策略工坊 API"""

from typing import Dict, List

try:
    import tomllib  # Python 3.11+
except ImportError:  # type: ignore
    tomllib = None  # type: ignore

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .config import (
    BacktestConfig,
    RebalanceConfig,
    RiskConfig,
    SignalConfig,
    StrategyConfig,
    UniverseConfig,
    WeightConfig,
    to_toml,
)
from .runner import StrategyRunner


def _load_toml_config(toml_text: str) -> StrategyConfig:
    """从 TOML 文本构建 StrategyConfig"""
    if tomllib is None:
        raise ImportError("Python<3.11 不支持 tomllib，请升级 Python")
    data = tomllib.loads(toml_text)
    return StrategyConfig(
        name=data.get("name", "未命名策略"),
        description=data.get("description", ""),
        universe=UniverseConfig(**data.get("universe", {})),
        signal=SignalConfig(**data.get("signal", {})),
        weight=WeightConfig(**data.get("weight", {})),
        rebalance=RebalanceConfig(**data.get("rebalance", {})),
        risk=RiskConfig(**data.get("risk", {})),
        backtest=BacktestConfig(**data.get("backtest", {})),
        extra=data.get("extra", {}),
    )


router = APIRouter(prefix="/api/strategies", tags=["strategies"])

runner = StrategyRunner()


class BacktestRunRequest(BaseModel):
    toml: str


class PreviewTomlRequest(BaseModel):
    toml: str


@router.post("/backtest")
def run_backtest(req: BacktestRunRequest):
    """运行策略回测"""
    try:
        config = _load_toml_config(req.toml)
        result = runner.run_config(config)
        return {
            "metrics": result.metrics,
            "dates": [d.strftime("%Y-%m-%d") for d in result.dates],
            "daily_return": result.daily_return.tolist(),
            "cumulative_return": result.cumulative_return.tolist(),
            "nav": result.nav.tolist(),
            "turnover": result.turnover.tolist(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/preview-toml")
def preview_toml(req: PreviewTomlRequest):
    """预览策略 TOML"""
    try:
        config = _load_toml_config(req.toml)
        return {"toml": to_toml(config)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

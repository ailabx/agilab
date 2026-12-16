"""因子评估 API"""

from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from alphalab.factor_library.repository import FactorRepository
from alphalab.lab.factors.compute import FactorComputer

from .evaluator import FactorEvaluator

router = APIRouter(prefix="/api/factors", tags=["factor-evaluation"])


class EvaluateFactorRequest(BaseModel):
    start_year: int = 2022
    end_year: int = 2024
    forward_days: int = 1
    quantiles: int = 10


class EvaluateFactorResponse(BaseModel):
    metrics: dict
    dates: List[str]
    ic_series: List[float]
    rank_ic_series: List[float]
    quantile_returns: dict


def _load_factor_matrix(name: str, years: List[int]) -> "pd.DataFrame":
    import pandas as pd
    from alphalab.config import DATALAKE_DIR

    parts = []
    for year in years:
        path = DATALAKE_DIR / "parquet" / "factors" / f"year={year}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        if name not in df.columns:
            continue
        parts.append(df[["symbol", "trade_date", name]])
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df.pivot(index="trade_date", columns="symbol", values=name)


def _load_close_matrix(years: List[int]) -> "pd.DataFrame":
    import pandas as pd
    from alphalab.data.storage import Storage

    storage = Storage()
    parts = []
    for year in years:
        df = storage.load_daily(year)
        if df.empty:
            continue
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df["close_hfq"] = df["close"] * df.get("factor", 1)
    return df.pivot(index="trade_date", columns="symbol", values="close_hfq")


@router.post("/{name}/evaluate")
def evaluate_factor(name: str, req: EvaluateFactorRequest):
    """评估指定因子"""
    years = list(range(req.start_year, req.end_year + 1))
    factor_matrix = _load_factor_matrix(name, years)
    if factor_matrix.empty:
        raise HTTPException(status_code=404, detail=f"因子 {name} 数据为空，请先计算")

    close = _load_close_matrix(years)
    if close.empty:
        raise HTTPException(status_code=404, detail="行情数据为空")

    # 计算 t+1 收益率
    forward_return = close.pct_change(req.forward_days).shift(-req.forward_days)

    evaluator = FactorEvaluator(factor_matrix, forward_return, periods=req.forward_days)
    result = evaluator.evaluate(quantiles=req.quantiles)

    def _clean_value(v):
        import math
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
        return v

    return {
        "metrics": {k: _clean_value(v) for k, v in result.summary().items()},
        "dates": result.dates,
        "ic_series": [_clean_value(v) for v in result.ic_series],
        "rank_ic_series": [_clean_value(v) for v in result.rank_ic_series],
        "quantile_returns": {
            k: [_clean_value(v) for v in vals] for k, vals in result.quantile_returns.items()
        },
    }

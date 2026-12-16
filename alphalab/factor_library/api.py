"""Factor Library FastAPI 路由"""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from .models import FactorDef
from .service import FactorLibraryService


router = APIRouter(prefix="/api/factors", tags=["factors"])

service = FactorLibraryService()


class FactorCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    display_name: str = ""
    formula_type: str = "expression"
    formula: str
    category: str = "未分类"
    sub_category: str = ""
    description: str = ""
    is_active: bool = True


class FactorUpdate(BaseModel):
    display_name: Optional[str] = None
    formula_type: Optional[str] = None
    formula: Optional[str] = None
    category: Optional[str] = None
    sub_category: Optional[str] = None
    description: Optional[str] = None
    is_active: Optional[bool] = None


class ComputeRequest(BaseModel):
    year: int
    force: bool = False


class FormulaValidateRequest(BaseModel):
    formula: str


@router.post("/sync-presets")
def sync_presets():
    """手动同步预置因子"""
    count = len(service.sync_builtin_factors())
    return {"count": count}


@router.post("/validate-formula")
def validate_formula(req: FormulaValidateRequest):
    """验证任意表达式"""
    result = service.validate_expression(req.formula)
    return {
        "valid": result.valid,
        "message": result.message,
        "nan_ratio": result.nan_ratio,
        "inf_ratio": result.inf_ratio,
        "constant": result.constant,
        "sample_count": result.sample_count,
    }


def _factor_to_dict(f: FactorDef) -> Dict[str, Any]:
    return {
        "id": f.id,
        "name": f.name,
        "display_name": f.display_name,
        "formula_type": f.formula_type.value,
        "formula": f.formula,
        "source": f.source.value,
        "category": f.category,
        "sub_category": f.sub_category,
        "description": f.description,
        "dependencies": f.dependencies,
        "parameters": f.parameters,
        "outputs": f.outputs,
        "is_active": f.is_active,
        "version": f.version,
        "created_at": f.created_at,
        "updated_at": f.updated_at,
    }


@router.get("/")
def list_factors(
    source: Optional[str] = None,
    category: Optional[str] = None,
    active_only: bool = False,
    search: Optional[str] = None,
):
    from .models import FactorSource

    fs = service.list_factors(
        source=FactorSource(source) if source else None,
        category=category,
        active_only=active_only,
        search=search,
    )
    return {"data": [_factor_to_dict(f) for f in fs], "count": len(fs)}


@router.get("/categories")
def list_categories():
    return {"categories": service.repo.list_categories()}


@router.get("/{name}")
def get_factor(name: str):
    f = service.get_factor(name)
    if f is None:
        raise HTTPException(status_code=404, detail=f"因子 {name} 不存在")
    return _factor_to_dict(f)


@router.post("/")
def create_factor(req: FactorCreate):
    try:
        f = service.create_factor(req.model_dump())
        return _factor_to_dict(f)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.put("/{name}")
def update_factor(name: str, req: FactorUpdate):
    try:
        f = service.update_factor(name, req.model_dump(exclude_none=True))
        return _factor_to_dict(f)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.delete("/{name}")
def delete_factor(name: str):
    try:
        service.delete_factor(name)
        return {"success": True}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{name}/copy")
def copy_factor(name: str, new_name: str):
    try:
        f = service.copy_factor(name, new_name)
        return _factor_to_dict(f)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{name}/validate")
def validate_factor(name: str):
    f = service.get_factor(name)
    if f is None:
        raise HTTPException(status_code=404, detail=f"因子 {name} 不存在")
    result = service.validate_expression(f.formula)
    return {
        "valid": result.valid,
        "message": result.message,
        "nan_ratio": result.nan_ratio,
        "inf_ratio": result.inf_ratio,
        "constant": result.constant,
        "sample_count": result.sample_count,
    }


@router.post("/{name}/compute")
def compute_factor(name: str, req: ComputeRequest):
    try:
        return service.compute_factor(name, req.year, force=req.force)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{name}/compute-log")
def factor_compute_log(name: str, year: Optional[int] = None, limit: int = 100):
    logs = service.list_compute_logs(factor_name=name, year=year, limit=limit)
    return {"data": [log.__dict__ for log in logs], "count": len(logs)}


@router.get("/{name}/versions")
def factor_versions(name: str):
    return {"data": service.repo.list_versions(name)}

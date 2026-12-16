"""因子挖掘 API"""

from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from alphalab.factor_library.service import FactorLibraryService

from .miner import FactorMiner

router = APIRouter(prefix="/api/factors", tags=["factor-mining"])

service = FactorLibraryService()


class MineRequest(BaseModel):
    prompt: str
    count: int = 5
    auto_save: bool = False

class MineResponse(BaseModel):
    candidates: List[dict]


@router.post("/mine")
def mine_factors(req: MineRequest):
    """基于 LLM 挖掘候选因子"""
    try:
        from alphalab.lab.factors.registry import BUILTIN_FIELDS
        field_pool = [f["name"] for f in BUILTIN_FIELDS]

        # 尝试使用项目 LLM 客户端
        llm_client = None
        try:
            from llm import get_model
            llm_client = get_model()
        except Exception:
            pass

        miner = FactorMiner(llm_client=llm_client)
        candidates = miner.mine(req.prompt, field_pool=field_pool, count=req.count)

        result = []
        for f in candidates:
            item = {
                "name": f.name,
                "display_name": f.display_name,
                "formula": f.formula,
                "formula_type": f.formula_type,
                "category": f.category,
                "description": f.description,
            }
            if req.auto_save:
                try:
                    saved = service.create_factor({
                        "name": f.name,
                        "display_name": f.display_name,
                        "formula": f.formula,
                        "formula_type": f.formula_type,
                        "category": f.category,
                        "description": f.description,
                    })
                    item["saved"] = True
                    item["id"] = saved.id
                except Exception as save_err:
                    item["saved"] = False
                    item["error"] = str(save_err)
            result.append(item)

        return {"candidates": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

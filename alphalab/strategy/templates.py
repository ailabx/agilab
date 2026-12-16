"""策略工坊页面路由"""

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.templating import Jinja2Templates


router = APIRouter(tags=["strategy-pages"])

_TEMPLATE_DIR = Path(__file__).resolve().parent.parent.parent / "backend" / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATE_DIR))


@router.get("/strategy-studio")
async def strategy_studio_page(request: Request):
    return templates.TemplateResponse(request, "strategy/studio.html", {"active_page": "strategy-studio"})

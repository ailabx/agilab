"""FastAPI Jinja2 模板路由"""

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.templating import Jinja2Templates


router = APIRouter(tags=["factor-library-pages"])

_TEMPLATE_DIR = Path(__file__).resolve().parent.parent.parent / "backend" / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATE_DIR))


@router.get("/factor-library")
async def factor_library_page(request: Request):
    return templates.TemplateResponse(request, "factor_library/index.html", {"active_page": "factor-library"})


@router.get("/factor-library/{name}")
async def factor_detail_page(request: Request, name: str):
    return templates.TemplateResponse(
        request, "factor_library/detail.html", {"active_page": "factor-library", "factor_name": name}
    )

"""AgiLab Web 服务端——FastAPI + Jinja2 模板渲染

启动:
    .venv/Scripts/python.exe backend/server.py

访问:
    http://localhost:8765
"""

import json
import os
import queue
import threading
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from config import config
from llm import get_model

app = FastAPI(title="AGI实验室", version="0.2")

# 挂载因子库 API
try:
    from alphalab.factor_library import factor_api_router, factor_library_router
    app.include_router(factor_api_router)
    app.include_router(factor_library_router)
except Exception as e:
    import traceback
    print("factor_library mount failed:", e)
    print(traceback.format_exc())

# 挂载因子评估 API
try:
    from alphalab.factor_evaluation.api import router as factor_eval_router
    app.include_router(factor_eval_router)
except Exception as e:
    import traceback
    print("factor evaluation api mount failed:", e)
    print(traceback.format_exc())

# 挂载因子挖掘 API
try:
    from alphalab.factor_mining.api import router as factor_mining_router
    app.include_router(factor_mining_router)
except Exception as e:
    import traceback
    print("factor mining api mount failed:", e)
    print(traceback.format_exc())

# 挂载策略工坊 API
try:
    from alphalab.strategy.api import router as strategy_api_router
    app.include_router(strategy_api_router)
except Exception as e:
    import traceback
    print("strategy api mount failed:", e)
    print(traceback.format_exc())

try:
    from alphalab.strategy.templates import router as strategy_page_router
    app.include_router(strategy_page_router)
except Exception as e:
    import traceback
    print("strategy page mount failed:", e)
    print(traceback.format_exc())

# 模板目录
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# 静态文件
STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ==================== 页面 ====================

@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    return templates.TemplateResponse(request, "dashboard.html", {
        "active_page": "dashboard",
        "cache": _load_dashboard_counts(),
        "stats": {"completed_tasks": 0},
        "recent_analyses": [],
        "cfg": {"MODEL": getattr(config, "MODEL", "")},
    })


@app.get("/chat", response_class=HTMLResponse)
async def chat_page(request: Request):
    return templates.TemplateResponse(request, "chat.html", {"active_page": "chat"})


def _count_all(api, func, **kwargs) -> int:
    """分页统计 Tushare 接口返回的总记录数"""
    total = 0
    offset = 0
    page_size = 8000
    while True:
        try:
            df = func(offset=offset, limit=page_size, **kwargs)
            if df is None or df.empty:
                break
            total += len(df)
            if len(df) < page_size:
                break
            offset += page_size
        except Exception:
            break
    return total


def _load_dashboard_counts() -> dict:
    """从本地 DataQueryUtils 拉取数据资产统计"""
    try:
        return data_summary.summary()
    except Exception as exc:  # noqa: BLE001
        import traceback
        print("load dashboard counts failed:", exc)
        print(traceback.format_exc())
        return {
            "total_symbols": 0,
            "symbols_with_data": 0,
            "latest_daily_date": None,
            "latest_daily_count": 0,
            "latest_pit_date": None,
            "trade_cal_days": 0,
        }


def _load_dashboard_counts_legacy() -> dict:
    """从 Tushare 拉取各品类标的数量(保留旧逻辑)"""
    import tushare as ts
    from config import config as cfg

    api = ts.pro_api(cfg.TS_TOKEN)
    cache = {"astock": 0, "etf": 0, "future": 0, "bond": 0, "fund": 0, "total": 0}

    try:
        cache["astock"] = _count_all(api, api.stock_basic, exchange="", list_status="L", fields="ts_code")
    except Exception:
        pass

    try:
        cache["etf"] = _count_all(api, api.fund_basic, market="E", fields="ts_code")
    except Exception:
        pass

    try:
        cache["fund"] = _count_all(api, api.fund_basic, market="O", fields="ts_code")
    except Exception:
        pass

    try:
        cache["future"] = _count_all(api, api.fut_basic, fields="ts_code")
    except Exception:
        pass

    try:
        cache["bond"] = _count_all(api, api.cb_basic, fields="ts_code")
    except Exception:
        pass

    cache["total"] = cache["astock"] + cache["etf"] + cache["future"] + cache["bond"] + cache["fund"]
    return cache


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page(request: Request):
    return templates.TemplateResponse(request, "dashboard.html", {
        "active_page": "dashboard",
        "cache": _load_dashboard_counts(),
        "stats": {"completed_tasks": 0},
        "recent_analyses": [],
        "cfg": {"MODEL": getattr(config, "MODEL", "")},
    })


@app.get("/single-analysis", response_class=HTMLResponse)
async def single_analysis_page(request: Request):
    return templates.TemplateResponse(request, "single_analysis.html", {"active_page": "single-analysis"})


@app.get("/factor-analysis", response_class=HTMLResponse)
async def factor_analysis_page(request: Request):
    return templates.TemplateResponse(request, "factor_analysis.html", {"active_page": "factor-analysis"})


# ==================== 量化 Dashboard ====================

from backend.screening_service import ScreeningService
from backend.etf_screening_service import EtfScreeningService
from backend.fund_screening_service import FundScreeningService

screening_service = ScreeningService()
etf_screening_service = EtfScreeningService()
fund_screening_service = FundScreeningService()

class _SimplePortal:
    """简单的量化看板 portal，从本地宽表读取数据"""

    def __init__(self):
        from alphalab.data.storage import Storage
        from alphalab.lab.factors.storage import FactorStorage
        self.storage = Storage()
        self.factor_storage = FactorStorage()

    def summary(self):
        return {"total_symbols": 0, "symbols_with_data": 0, "latest_date": None}

    def momentum_top(self, *args, **kwargs):
        import pandas as pd
        return pd.DataFrame()

    def stock_detail(self, symbol: str, days: int | None = None, adjusted: str = "raw"):
        """读取个股时间序列：优先从 daily_bars 取原始价，再按 adjusted 复权"""
        import pandas as pd
        from alphalab.config import DATALAKE_DIR

        parquet_dir = DATALAKE_DIR / "parquet" / "daily_bars"
        parts = []
        for p in sorted(parquet_dir.glob("year=*.parquet")):
            try:
                df = pd.read_parquet(p)
                if "symbol" not in df.columns or "trade_date" not in df.columns:
                    continue
                df = df[df["symbol"] == symbol].copy()
                if not df.empty:
                    parts.append(df)
            except Exception:
                continue

        if not parts:
            return {"symbol": symbol, "error": "无数据"}

        df = pd.concat(parts, ignore_index=True)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df.sort_values("trade_date").reset_index(drop=True)

        # 复权
        if "factor" in df.columns and "close" in df.columns:
            if adjusted == "raw":
                df["close_adj"] = df["close"]
            elif adjusted == "qfq":
                latest = df["factor"].iloc[-1]
                df["close_adj"] = df["close"] * df["factor"] / latest
            elif adjusted == "hfq":
                df["close_adj"] = df["close"] * df["factor"]
            else:
                df["close_adj"] = df["close"]
        else:
            df["close_adj"] = df.get("close")

        if days:
            df = df.tail(days)

        # 基础信息
        basic = self.storage.read_stock_basic()
        name = industry = area = None
        if not basic.empty and "symbol" in basic.columns:
            row = basic[basic["symbol"] == symbol]
            if not row.empty:
                name = row.iloc[0].get("name")
                industry = row.iloc[0].get("industry")
                area = row.iloc[0].get("area")

        closes = []
        volumes = []
        dates = []
        day_pct = None
        for _, r in df.iterrows():
            dates.append(r["trade_date"].strftime("%Y-%m-%d"))
            close = r.get("close_adj")
            closes.append(float(close) if pd.notna(close) else None)
            vol = r.get("volume")
            volumes.append(int(vol) if pd.notna(vol) else None)

        # 日涨跌幅
        if len(closes) >= 2 and closes[-1] is not None and closes[-2] is not None:
            day_pct = (closes[-1] - closes[-2]) / closes[-2]

        # 20日动量：优先从宽表读取 ret_20
        momentum_20 = None
        latest_ret_20 = self._latest_ret_20(symbol)
        if latest_ret_20 is not None:
            momentum_20 = latest_ret_20

        return {
            "symbol": symbol,
            "name": name,
            "industry": industry,
            "area": area,
            "latest_date": dates[-1] if dates else None,
            "latest_close": closes[-1] if closes else None,
            "day_pct": day_pct,
            "momentum_20": momentum_20,
            "dates": dates,
            "closes": closes,
            "volumes": volumes,
            "fina": [],
        }

    def _latest_ret_20(self, symbol: str):
        """从宽表读取最新的 ret_20"""
        import pandas as pd
        from alphalab.config import DATALAKE_DIR

        parquet_dir = DATALAKE_DIR / "parquet" / "factors"
        for p in sorted(parquet_dir.glob("year=*.parquet"), reverse=True):
            try:
                df = pd.read_parquet(p)
                if "symbol" not in df.columns or "trade_date" not in df.columns or "ret_20" not in df.columns:
                    continue
                df = df[df["symbol"] == symbol].copy()
                if df.empty:
                    continue
                df["trade_date"] = pd.to_datetime(df["trade_date"])
                latest = df.sort_values("trade_date").iloc[-1]
                ret = latest.get("ret_20")
                return float(ret) if pd.notna(ret) else None
            except Exception:
                continue
        return None


# 兼容旧版量化看板：若 portal_ext 不存在则提供占位实现
try:
    from backend.portal_ext import DashboardPortal
    n_quant = DashboardPortal()
except Exception:
    n_quant = _SimplePortal()


@app.get("/quant", response_class=HTMLResponse)
async def quant_dashboard_page(request: Request):
    return templates.TemplateResponse(request, "quant/index.html", {"active_page": "quant"})


@app.get("/quant/screen", response_class=HTMLResponse)
async def quant_screen_page(request: Request):
    return templates.TemplateResponse(request, "quant/screen.html", {})


@app.get("/quant/etf-screen", response_class=HTMLResponse)
async def quant_etf_screen_page(request: Request):
    return templates.TemplateResponse(request, "quant/etf_screen.html", {})


@app.get("/quant/strategy-backtest", response_class=HTMLResponse)
async def quant_strategy_backtest_page(request: Request):
    return templates.TemplateResponse(request, "quant/strategy_backtest.html", {"active_page": "quant/strategy-backtest"})


@app.get("/quant/etf/{symbol}", response_class=HTMLResponse)
async def quant_etf_detail_page(request: Request, symbol: str):
    return templates.TemplateResponse(request, "quant/etf_detail.html", {"symbol": symbol})


@app.get("/quant/fund-screen", response_class=HTMLResponse)
async def quant_fund_screen_page(request: Request):
    return templates.TemplateResponse(request, "quant/fund_screen.html", {})


@app.get("/quant/fund/{symbol}", response_class=HTMLResponse)
async def quant_fund_detail_page(request: Request, symbol: str):
    return templates.TemplateResponse(request, "quant/fund_detail.html", {"symbol": symbol})


# ==================== 场外基金筛选 API ====================

from pydantic import BaseModel  # noqa: E402

class FundScreenRequest(BaseModel):
    category: str | None = None
    sort_by: str = "ret_3y"
    limit: int = 50


@app.get("/api/fund-screen/categories")
def api_fund_screen_categories():
    """返回可选场外基金类别及数量"""
    try:
        return {"categories": fund_screening_service.get_categories()}
    except Exception as exc:  # noqa: BLE001
        import traceback
        return {"error": str(exc), "traceback": traceback.format_exc()}


@app.post("/api/fund-screen")
def api_fund_screen(req: FundScreenRequest):
    """执行场外基金筛选（年化收益倒序）"""
    try:
        return fund_screening_service.screen(
            category=req.category,
            sort_by=req.sort_by,
            limit=req.limit,
        )
    except Exception as exc:  # noqa: BLE001
        import traceback
        return {"error": str(exc), "traceback": traceback.format_exc()}


@app.get("/api/fund/{symbol}")
def api_fund_detail(symbol: str):
    """单只场外基金净值序列详情"""
    try:
        return fund_screening_service.detail(symbol)
    except Exception as exc:  # noqa: BLE001
        import traceback
        return {"error": str(exc), "traceback": traceback.format_exc()}


# ==================== ETF 筛选 API ====================

from pydantic import BaseModel  # noqa: E402

class EtfScreenRequest(BaseModel):
    category: str | None = None
    sort_by: str = "roc_20"
    limit: int = 50
    trade_date: str | None = None


@app.get("/api/etf-screen/categories")
def api_etf_screen_categories():
    """返回可选 ETF 类别及数量"""
    try:
        return {"categories": etf_screening_service.get_categories()}
    except Exception as exc:  # noqa: BLE001
        import traceback
        return {"error": str(exc), "traceback": traceback.format_exc()}


@app.post("/api/etf-screen")
def api_etf_screen(req: EtfScreenRequest):
    """执行 ETF 筛选"""
    try:
        return etf_screening_service.screen(
            category=req.category,
            sort_by=req.sort_by,
            limit=req.limit,
            trade_date=req.trade_date,
        )
    except Exception as exc:  # noqa: BLE001
        import traceback
        return {"error": str(exc), "traceback": traceback.format_exc()}


@app.get("/api/etf/{symbol}")
def api_etf_detail(symbol: str, adjusted: str = "raw"):
    """单只 ETF 时间序列详情"""
    try:
        return etf_screening_service.detail(symbol, adjusted=adjusted)
    except Exception as exc:  # noqa: BLE001
        import traceback
        return {"error": str(exc), "traceback": traceback.format_exc()}


# ==================== 策略回测 API ====================

from backend.strategy_backtest_service import StrategyBacktestService  # noqa: E402

strategy_backtest_service = StrategyBacktestService()


class StrategyBacktestRequest(BaseModel):
    strategy: str = "etf_trend_rotation_rsrs_v2"
    force: bool = False


@app.get("/api/strategy-backtest/list")
def api_strategy_list():
    """列出内置策略"""
    try:
        return {"strategies": strategy_backtest_service.list_strategies()}
    except Exception as exc:  # noqa: BLE001
        import traceback
        return {"error": str(exc), "traceback": traceback.format_exc()}


@app.post("/api/strategy-backtest/run")
async def api_strategy_run(req: StrategyBacktestRequest):
    """运行策略回测（结果缓存，force=true 强制重跑）

    重计算（个股策略 4-6 分钟、因子宽表 ~3GB 内存峰值）必须放线程池：
    在 uvicorn 请求线程直接跑长计算会触发原生层崩溃（pandas/pyarrow
    在事件循环线程的已知问题——实测 3 次进程无日志死亡）。
    """
    import asyncio
    loop = asyncio.get_event_loop()
    try:
        return await loop.run_in_executor(
            None,
            lambda: strategy_backtest_service.run_backtest(req.strategy, force=req.force),
        )
    except FileNotFoundError as exc:
        return {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        import traceback
        return {"error": str(exc), "traceback": traceback.format_exc()}


@app.get("/dashboard/stock/{symbol}", response_class=HTMLResponse)
async def quant_stock_page(request: Request, symbol: str):
    return templates.TemplateResponse(request, "quant/detail.html", {"symbol": symbol})


@app.get("/api/summary")
def api_summary():
    return n_quant.summary()


@app.get("/api/momentum")
def api_momentum(n: int = 30, sort_by: str = "ytd_return", ascending: bool = False):
    try:
        df = n_quant.momentum_top(n=n, sort_by=sort_by, ascending=ascending)
        return {"data": df.to_dict(orient="records"), "count": int(len(df)), "sort_by": sort_by, "ascending": ascending}
    except Exception as exc:
        import traceback
        return {"error": str(exc), "traceback": traceback.format_exc()}


@app.get("/api/stock/{symbol}")
def api_stock(symbol: str, days: int | None = None, adjusted: str = "qfq"):
    return n_quant.stock_detail(symbol, days=days, adjusted=adjusted)


try:
    from backend.factor_analysis_api import run_single_factor_analysis
except Exception:
    def run_single_factor_analysis(*args, **kwargs):
        return {"error": "factor_analysis_api 暂不可用"}


@app.get("/api/factor/analyze")
def api_factor_analyze(
    expression: str,
    start: str = "20220101",
    end: str | None = None,
    quantiles: int = 5,
    pool: str | None = None,
):
    try:
        result = run_single_factor_analysis(
            expression=expression,
            start=start,
            end=end,
            quantiles=quantiles,
            pool=pool,
        )
        return result
    except Exception as exc:
        import traceback
        return {"error": str(exc), "traceback": traceback.format_exc()}


# ==================== 指标选股 API ====================

@app.get("/api/screen/fields")
def api_screen_fields():
    """返回所有可筛选字段"""
    try:
        return screening_service.get_available_fields()
    except Exception as exc:
        import traceback
        return {"error": str(exc), "traceback": traceback.format_exc()}


from pydantic import BaseModel


class ScreenCondition(BaseModel):
    field: str
    op: str
    value: float


class ScreenRequest(BaseModel):
    conditions: list[ScreenCondition]
    sort_by: str | None = None
    sort_asc: bool = True
    trade_date: str | None = None
    page: int = 1
    page_size: int = 20
    pool: str | None = None


@app.get("/api/screen/pools")
def api_screen_pools():
    """返回可选的指数池"""
    from alphalab.data.index_weight import DEFAULT_INDEX_CODES
    return {"pools": [{"code": k, "name": v} for k, v in DEFAULT_INDEX_CODES.items()]}


@app.post("/api/screen")
def api_screen(req: ScreenRequest):
    """执行指标选股"""
    try:
        conditions = [c.model_dump() for c in req.conditions]
        return screening_service.screen(
            conditions=conditions,
            sort_by=req.sort_by,
            sort_asc=req.sort_asc,
            trade_date=req.trade_date,
            page=req.page,
            page_size=req.page_size,
            pool=req.pool,
        )
    except Exception as exc:
        import traceback
        return {"error": str(exc), "traceback": traceback.format_exc()}


@app.get("/queue", response_class=HTMLResponse)
async def queue_page(request: Request):
    return templates.TemplateResponse(request, "queue.html", {"active_page": "queue"})


@app.get("/settings", response_class=HTMLResponse)
async def settings_page(request: Request):
    return templates.TemplateResponse(
        request,
        "settings.html",
        {
            "active_page": "settings",
            "saved": False,
            "saved_fields": [],
            "config_path": str(Path(__file__).resolve().parent.parent / "config" / "config.py"),
            "cfg": {"MODEL": "", "BASE_URL": "", "KEY": "", "TS_TOKEN": ""},
        },
    )


# ==================== 流式问答接口 ====================

from agno.run.agent import (
    RunContentEvent,
    ToolCallStartedEvent,
    ToolCallCompletedEvent,
    ReasoningContentDeltaEvent,
    ReasoningStepEvent,
    RunCompletedEvent,
)

from backend.data_summary import DataSummary

data_summary = DataSummary()


def _event_to_sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _run_agent_stream(message: str, session_id: str):
    """在后台线程运行 Agent 并 yield SSE 事件"""
    q: queue.Queue = queue.Queue()

    def _target():
        try:
            agent = create_router_agent()
            for event in agent.run(message, stream=True, stream_events=True, session_id=session_id):
                q.put(event)
            q.put(None)
        except Exception as e:
            q.put(e)

    threading.Thread(target=_target, daemon=True).start()

    while True:
        item = q.get()
        if item is None:
            break
        if isinstance(item, Exception):
            yield _event_to_sse({"type": "error", "content": str(item)})
            break

        event_type = type(item).__name__
        payload: dict = {"type": event_type}

        if isinstance(item, RunContentEvent):
            payload["content"] = item.content
            payload["reasoning_content"] = item.reasoning_content
        elif isinstance(item, ToolCallStartedEvent):
            tool = item.tool
            payload["tool"] = tool.tool_name if tool else None
            payload["input"] = tool.tool_args if tool else None
        elif isinstance(item, ToolCallCompletedEvent):
            tool = item.tool
            payload["tool"] = tool.tool_name if tool else None
            payload["output"] = item.content
        elif isinstance(item, (ReasoningContentDeltaEvent, ReasoningStepEvent)):
            payload["content"] = getattr(item, "reasoning_content", None) or getattr(item, "content", None)
        elif isinstance(item, RunCompletedEvent):
            payload["content"] = item.content
        else:
            payload["content"] = getattr(item, "content", None)

        yield _event_to_sse({**payload, "event": getattr(item, "event", event_type)})


@app.get("/chat/stream")
async def chat_stream(message: str, session_id: str = "default"):
    """SSE 流式接口"""
    return StreamingResponse(
        _run_agent_stream(message, session_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8765)))
    args = parser.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=args.port)

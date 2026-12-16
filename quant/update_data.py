"""增量数据更新（GitHub Actions 友好）

与 daily_update.update_data() 的差别：
- ETF 日线：从本地最新日期 +1 天开始增量拉取（原实现每次从 20200101 全量重下）
- 复权因子：全量拉一次后重算 adj_close，保证分红除权后历史复权价连续一致
- 份额 / SW 估值：从本地最新日期（含当日）增量
- 任何一步失败只记录到 status["steps"]，不抛异常，让回测继续用仓库里已有的数据

对外只暴露一个入口：
    update_all(needs, start="20200101") -> dict  # 写入 state/update_status.json
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import pandas as pd

from tushare_utils import (
    DATA_DIR,
    BENCHMARK_OF_UNIVERSE,
    ETF_POOL,
    FUND_POOL,
    INDUSTRY_ETF_POOL,
    download_all,
    save_nav,
    set_token,
)

TZ_CN = timezone(timedelta(hours=8))
STATE_DIR = Path(__file__).parent / "state"
STATE_DIR.mkdir(parents=True, exist_ok=True)
STATUS_FILE = STATE_DIR / "update_status.json"

START_DEFAULT = "20200101"
SLEEP = 0.25  # tushare 接口间隔，避免触发频控


def _now_cn() -> datetime:
    return datetime.now(TZ_CN)


def _today() -> str:
    return _now_cn().strftime("%Y%m%d")


def _next_day(d: str) -> str:
    return (datetime.strptime(d, "%Y%m%d") + timedelta(days=1)).strftime("%Y%m%d")


def _dedupe(seq: Iterable[str]) -> List[str]:
    seen: set = set()
    out: List[str] = []
    for s in seq:
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _last_date(path: Path, col: str = "date") -> Optional[str]:
    """读取本地 CSV 某日期列的最大值，返回 YYYYMMDD"""
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, usecols=[col])
    except Exception:
        return None
    if df.empty:
        return None
    s = str(df[col].max()).strip()
    if s in ("", "nan", "NaT"):
        return None
    return s.replace("-", "")[:8]


def _first_date(path: Path, col: str = "date") -> Optional[str]:
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, usecols=[col])
    except Exception:
        return None
    if df.empty:
        return None
    s = str(df[col].min()).strip().replace("-", "")[:8]
    return s


# ---------------------------------------------------------------------------
# Token / pro
# ---------------------------------------------------------------------------

def _pro():
    import tushare as ts

    set_token()  # TUSHARE_TOKEN 环境变量 > ~/.agilab/config.toml > ~/.tushare/token.txt
    return ts.pro_api()


# ---------------------------------------------------------------------------
# ETF 日线（增量）+ 复权因子（全量重算）
# ---------------------------------------------------------------------------

def _fetch_etf_daily(pro, code: str, start: str, end: str, sleep: float = SLEEP) -> pd.DataFrame:
    """按年分批拉 fund_daily（规避单次返回上限）"""
    parts: List[pd.DataFrame] = []
    for year in range(int(start[:4]), int(end[:4]) + 1):
        ys = max(f"{year}0101", start)
        ye = min(f"{year}1231", end)
        if ys > ye:
            continue
        df = pro.fund_daily(
            ts_code=code,
            start_date=ys,
            end_date=ye,
            fields="ts_code,trade_date,open,high,low,close,vol",
        )
        time.sleep(sleep)
        if df is not None and not df.empty:
            parts.append(df)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def update_etf(symbols: Sequence[str], start: str = START_DEFAULT, sleep: float = SLEEP) -> Dict[str, Any]:
    """增量更新 ETF 日线并重算后复权价 adj_close = close × adj_factor"""
    pro = _pro()
    today = _today()
    result: Dict[str, Any] = {"symbols": len(symbols), "new_rows": {}, "failed": []}

    for code in symbols:
        try:
            path = DATA_DIR / f"{code}.csv"
            old = pd.read_csv(path, parse_dates=["date"]) if path.exists() else None
            if old is not None and old.empty:
                old = None

            first = _first_date(path, "date") or start
            last = _last_date(path, "date")
            fetch_start = _next_day(last) if last else start

            new_rows = 0
            if fetch_start <= today:
                daily = _fetch_etf_daily(pro, code, fetch_start, today, sleep=sleep)
                if not daily.empty:
                    daily = daily.rename(columns={"ts_code": "symbol", "trade_date": "date"})
                    daily["date"] = pd.to_datetime(daily["date"], format="%Y%m%d")
                    for c in ("open", "high", "low", "close"):
                        daily[c] = pd.to_numeric(daily[c], errors="coerce")
                    daily["volume"] = pd.to_numeric(daily["vol"], errors="coerce").fillna(0)
                    cols = ["symbol", "date", "volume", "open", "high", "low", "close"]
                    daily = daily[cols]
                    new_rows = len(daily)
                    df = pd.concat([old, daily], ignore_index=True) if old is not None else daily

            if new_rows == 0:
                if old is None:
                    result["failed"].append(f"{code}: 无任何数据")
                else:
                    result["new_rows"][code] = 0
                continue

            df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date")

            # 复权因子全量拉取（因子本身只有千余行，一次调用即可），随后整体重算
            adj = pro.fund_adj(ts_code=code, start_date=first, end_date=today, fields="trade_date,adj_factor")
            time.sleep(sleep)
            if adj is not None and not adj.empty:
                adj["date"] = pd.to_datetime(adj["trade_date"], format="%Y%m%d")
                adj["adj_factor"] = pd.to_numeric(adj["adj_factor"], errors="coerce")
                df = df.merge(adj[["date", "adj_factor"]], on="date", how="left")
                df["adj_factor"] = df["adj_factor"].ffill().bfill().fillna(1.0)
            else:
                df["adj_factor"] = 1.0

            df["adj_close"] = (df["close"] * df["adj_factor"]).round(6)
            df["symbol"] = code
            df = df[["symbol", "date", "volume", "open", "high", "low", "close", "adj_close"]]
            df = df.sort_values("date").reset_index(drop=True)
            df.to_csv(path, index=False, date_format="%Y-%m-%d")
            result["new_rows"][code] = new_rows
        except Exception as exc:  # 单只失败不影响整体
            result["failed"].append(f"{code}: {exc}")
    return result


# ---------------------------------------------------------------------------
# 场外基金净值（复用 tushare_utils 的自动增量）
# ---------------------------------------------------------------------------

def update_funds(symbols: Sequence[str], start: str = START_DEFAULT) -> Dict[str, Any]:
    """场外基金净值增量更新：每只从本地最新日期次日拉起到今天"""
    from tushare_utils import download_fund_nav

    _pro()  # 提前校验 token
    today = _today()
    parts: List[pd.DataFrame] = []
    failed: List[str] = []
    for code in symbols:
        try:
            path = DATA_DIR / f"{code}.csv"
            last = _last_date(path, "date")
            if last:
                fetch_start = _next_day(last)
                if fetch_start > today:
                    continue
                df = download_fund_nav(code, fetch_start, today)
            else:
                df = download_fund_nav(code, start, today)
            if df is None or df.empty:
                continue
            df = df.rename(columns={"ts_code": "symbol"})
            parts.append(df)
        except Exception as exc:
            failed.append(f"{code}: {exc}")

    new_rows = 0
    if parts:
        data = pd.concat(parts, ignore_index=True)
        data = data[["trade_date", "symbol", "unit_nav", "ann_nav", "adj_nav"]].sort_values(
            ["trade_date", "symbol"]
        )
        new_rows = len(data)
        save_nav(data.reset_index(drop=True))
    return {"symbols": len(symbols), "new_rows": new_rows, "failed": failed}


# ---------------------------------------------------------------------------
# ETF 份额（fund_share）与 SW 行业估值（sw_daily）
# ---------------------------------------------------------------------------

def _update_snapshot(
    codes: Sequence[str],
    file_fmt: str,
    date_col: str,
    fetcher,
    default_start: str,
    sleep: float = SLEEP,
) -> Dict[str, Any]:
    pro = _pro()
    today = _today()
    res: Dict[str, Any] = {"symbols": len(codes), "new_rows": 0, "failed": []}
    for code in codes:
        try:
            path = DATA_DIR / file_fmt.format(code)
            last = _last_date(path, date_col) or default_start
            df = fetcher(pro, code, last, today)
            time.sleep(sleep)
            if df is None or df.empty:
                continue
            res["new_rows"] += len(df)
            if path.exists():
                old = pd.read_csv(path, dtype={date_col: str})
                df = pd.concat([old, df.astype({date_col: str})], ignore_index=True)
            df = df.drop_duplicates(subset=[date_col], keep="last").sort_values(date_col)
            df.to_csv(path, index=False)
        except Exception as exc:
            res["failed"].append(f"{code}: {exc}")
    return res


def update_share(symbols: Sequence[str], sleep: float = SLEEP) -> Dict[str, Any]:
    def fetch(pro, code, start, end):
        return pro.fund_share(ts_code=code, start_date=start, end_date=end, fields="ts_code,trade_date,fd_share")

    return _update_snapshot(symbols, "share_{}.csv", "trade_date", fetch, "20190101", sleep=sleep)


def update_sw(codes: Sequence[str], sleep: float = SLEEP) -> Dict[str, Any]:
    def fetch(pro, code, start, end):
        return pro.sw_daily(ts_code=code, start_date=start, end_date=end, fields="ts_code,trade_date,close,pe,pb")

    return _update_snapshot(codes, "sw_val_{}.csv", "trade_date", fetch, "20170101", sleep=sleep)


# ---------------------------------------------------------------------------
# 总入口
# ---------------------------------------------------------------------------

def update_all(needs: Dict[str, List[str]], start: str = START_DEFAULT) -> Dict[str, Any]:
    """按策略数据需求增量更新全部数据；永不抛异常，返回状态字典并写入 state/"""
    started = _now_cn()
    status: Dict[str, Any] = {
        "ok": True,
        "started_at": started.strftime("%Y-%m-%d %H:%M:%S"),
        "finished_at": None,
        "today": _today(),
        "steps": {},
    }

    etfs = _dedupe(
        list(needs.get("etfs", []))
        + list(ETF_POOL.keys())
        + list(INDUSTRY_ETF_POOL.keys())
        + [BENCHMARK_OF_UNIVERSE]
    )
    funds = _dedupe(list(needs.get("funds", [])) + list(FUND_POOL.keys()))
    shares = _dedupe(needs.get("share", []))
    sw_codes = _dedupe(needs.get("sw_pe", []))

    try:
        _pro()
    except Exception as exc:
        status["ok"] = False
        status["error"] = f"Tushare 初始化失败: {exc}"
        status["finished_at"] = _now_cn().strftime("%Y-%m-%d %H:%M:%S")
        STATUS_FILE.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        return status

    # 1. ETF 日线
    try:
        r = update_etf(etfs, start=start)
        status["steps"]["etf_daily"] = {
            "symbols": r["symbols"],
            "new_rows": sum(r["new_rows"].values()),
            "failed": r["failed"][:20],
        }
        status["ok"] = status["ok"] and not r["failed"]
    except Exception as exc:
        status["ok"] = False
        status["steps"]["etf_daily"] = {"error": str(exc)}

    # 2. 场外基金
    try:
        r = update_funds(funds, start=start)
        status["steps"]["fund_nav"] = {"symbols": r["symbols"], "new_rows": r["new_rows"], "failed": r["failed"][:10]}
        status["ok"] = status["ok"] and not r["failed"]
    except Exception as exc:
        status["ok"] = False
        status["steps"]["fund_nav"] = {"error": str(exc)}

    # 3. 份额
    if shares:
        try:
            r = update_share(shares)
            status["steps"]["share"] = {"symbols": r["symbols"], "new_rows": r["new_rows"], "failed": r["failed"][:10]}
        except Exception as exc:
            status["ok"] = False
            status["steps"]["share"] = {"error": str(exc)}

    # 4. SW 估值
    if sw_codes:
        try:
            r = update_sw(sw_codes)
            status["steps"]["sw_val"] = {"symbols": r["symbols"], "new_rows": r["new_rows"], "failed": r["failed"][:10]}
        except Exception as exc:
            status["ok"] = False
            status["steps"]["sw_val"] = {"error": str(exc)}

    status["finished_at"] = _now_cn().strftime("%Y-%m-%d %H:%M:%S")
    STATUS_FILE.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    return status

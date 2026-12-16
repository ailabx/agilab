"""Tushare 场外基金数据获取工具

封装 fund_nav 接口，支持批量下载多只场外基金的净值数据，
并按日期对齐保存为本地 parquet，供回测引擎使用。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

# 优先使用项目 venv 中的 tushare
try:
    import tushare as ts
except ImportError:
    ts = None

# 兼容本项目的配置读取
try:
    from config import config
except ImportError:
    config = None


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# 场外基金目标池（9 只）
FUND_POOL: Dict[str, str] = {
    "110017.OF": "易方达增强回报债券-A",
    "000191.OF": "富国信用债债券-A/B",
    "110020.OF": "易方达沪深300ETF联接-A",
    "161022.OF": "富国创业板ETF联接-A",
    "110026.OF": "易方达创业板ETF联接-A",
    "040046.OF": "华安纳斯达克100ETF联接-A-CNY",
    "050025.OF": "博时标普500ETF联接-A-CNY",
    "016128.OF": "景顺长城中证红利低波动100ETF联接-A",
    "014661.OF": "天弘上海金ETF联接-A",
    "007844.OF": "华宝标普油气上游股票指数-C-CNY",
}

# ETF 轮动池（v11 策略，13 只）
ETF_POOL: Dict[str, str] = {
    "510300.SH": "华泰柏瑞沪深300ETF",
    "588000.SH": "华夏上证科创板50成份ETF",
    "159980.SZ": "大成有色金属期货ETF",
    "159985.SZ": "华夏饲料豆粕期货ETF",
    "513100.SH": "国泰纳斯达克100ETF(QDII)",
    "513520.SH": "华夏野村日经225ETF(QDII)",
    "513500.SH": "博时标普500ETF(QDII)",
    "513030.SH": "华安国际龙头(DAX)ETF(QDII)",
    "501018.SH": "南方原油(QDII-LOF-FOF)-A",
    "159915.SZ": "易方达创业板ETF",
    "511090.SH": "鹏扬中债-30年期国债ETF",
    "515880.SH": "国泰中证全指通信ETF",
    "512800.SH": "华宝中证银行ETF",
}

# 行业 ETF 池（RRG 策略，15 只，基准 510300.SH 另算）
INDUSTRY_ETF_POOL: Dict[str, str] = {
    "512880.SH": "证券ETF",
    "512800.SH": "银行ETF",
    "512690.SH": "酒ETF",
    "515170.SH": "食品饮料ETF",
    "512010.SH": "医药ETF",
    "512170.SH": "医疗ETF",
    "512980.SH": "传媒ETF",
    "512480.SH": "半导体ETF",
    "515790.SH": "光伏ETF",
    "515030.SH": "新能源车ETF",
    "512400.SH": "有色金属ETF",
    "515220.SH": "煤炭ETF",
    "512660.SH": "军工ETF",
    "515880.SH": "通信ETF",
    "512200.SH": "房地产ETF",
}

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

BENCHMARK_OF_UNIVERSE = "510300.SH"  # 沪深300（RRG 基准 / 通用基准）


# ---------------------------------------------------------------------------
# Token 管理
# ---------------------------------------------------------------------------

def _get_token() -> str:
    """读取 Tushare token，优先级：环境变量 > 项目配置 > 本地 token 文件"""
    import os

    token = os.environ.get("TUSHARE_TOKEN", "")
    if not token and config is not None:
        token = getattr(config, "TS_TOKEN", "")
    token_file = Path.home() / ".tushare" / "token.txt"
    if not token and token_file.exists():
        token = token_file.read_text(encoding="utf-8").strip()
    return token


def set_token(token: Optional[str] = None) -> None:
    """初始化 tushare pro 接口"""
    if token is None:
        token = _get_token()
    if not token:
        raise RuntimeError(
            "未找到 Tushare token。请在 https://tushare.pro/register 免费注册后，\n"
            "用以下任一方式配置（二者取其一即可）：\n"
            "  1) 环境变量：export TUSHARE_TOKEN=你的token"
            "（Windows: set TUSHARE_TOKEN=你的token）\n"
            "  2) 配置文件：运行 python config.py 生成 ~/.agilab/config.toml，"
            "再填 TS_TOKEN = \"你的token\"\n"
            "注意：纯回测不需要 token（仓库自带历史数据），只有更新数据时才需要。"
        )
    ts.set_token(token)


# ---------------------------------------------------------------------------
# 数据下载
# ---------------------------------------------------------------------------

def download_fund_nav(
    ts_code: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    sleep: float = 0.2,
) -> pd.DataFrame:
    """下载单只场外基金净值（按年分批，规避接口单次返回上限）

    Args:
        ts_code: 基金代码，例如 "110017.OF"
        start_date: 起始日期 "YYYYMMDD"，为空则不限
        end_date: 结束日期 "YYYYMMDD"，为空则取最新
        sleep: 请求间隔秒数

    Returns:
        DataFrame 列: ts_code, nav_date, unit_nav, ann_nav, adj_nav
    """
    pro = ts.pro_api()

    if not start_date:
        start_date = "20100101"
    if not end_date:
        end_date = pd.Timestamp.now().strftime("%Y%m%d")

    parts: List[pd.DataFrame] = []
    for year in range(int(start_date[:4]), int(end_date[:4]) + 1):
        y_start = max(f"{year}0101", start_date)
        y_end = min(f"{year}1231", end_date)
        kwargs = {
            "ts_code": ts_code,
            "fields": "ts_code,nav_date,unit_nav,ann_nav,adj_nav",
            "start_date": y_start,
            "end_date": y_end,
        }
        df = pro.fund_nav(**kwargs)
        time.sleep(sleep)
        if df is not None and not df.empty:
            parts.append(df)

    if not parts:
        return pd.DataFrame(columns=["ts_code", "nav_date", "unit_nav", "ann_nav", "adj_nav"])

    df = pd.concat(parts, ignore_index=True)
    df = df.rename(columns={"nav_date": "trade_date"})
    for col in ("unit_nav", "ann_nav", "adj_nav"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce").dt.strftime("%Y%m%d")
    return df.sort_values("trade_date").reset_index(drop=True)


def download_all(
    symbols: Optional[Sequence[str]] = None,
    start_date: str = "20220101",
    end_date: Optional[str] = None,
    sleep: float = 0.35,
    auto_incremental: bool = True,
) -> pd.DataFrame:
    """批量下载场外基金净值并合并，默认自动增量

    Args:
        symbols: 基金代码列表，默认 FUND_POOL.keys()
        start_date: 起始日期
        end_date: 结束日期
        sleep: 请求间隔秒数
        auto_incremental: 是否根据本地最新日期自动调整 start_date

    Returns:
        长表 DataFrame, 列: trade_date, symbol, unit_nav, ann_nav, adj_nav
    """
    if symbols is None:
        symbols = list(FUND_POOL.keys())

    if auto_incremental:
        # 自动增量：本地最早日期晚于请求 start_date 时说明历史缺失，强制全量补齐；
        # 否则按每只基金的本地最新日期从次日继续
        need_full = any(
            (f := _get_first_date(code)) and start_date < f for code in symbols
        )
        if need_full:
            print("[tushare] 检测到本地历史数据缺失，将全量补齐")

    pro = ts.pro_api()

    parts: List[pd.DataFrame] = []
    for code in symbols:
        code_start = start_date
        if auto_incremental:
            first = _get_first_date(code)
            last = _get_last_date(code)
            if first and code_start < first:
                # 历史缺失，用请求起始日全量
                pass
            elif last:
                # 本地已有数据，从次日继续
                from datetime import datetime, timedelta
                next_day = datetime.strptime(last, "%Y%m%d") + timedelta(days=1)
                code_start = next_day.strftime("%Y%m%d")
                if code_start > (end_date or datetime.now().strftime("%Y%m%d")):
                    print(f"[tushare] {code} 本地最新 {last}，无需更新")
                    continue
                print(f"[tushare] {code} 本地最新 {last}，将从 {code_start} 继续下载")
        print(f"[tushare] 下载 {code} 从 {code_start} 开始 ...")
        df = download_fund_nav(code, code_start, end_date, sleep=sleep)
        if df.empty:
            print(f"[tushare] 警告: {code} 无数据")
            continue
        df = df.rename(columns={"ts_code": "symbol"})
        parts.append(df)

    if not parts:
        return pd.DataFrame(columns=["trade_date", "symbol", "unit_nav", "ann_nav", "adj_nav"])

    all_df = pd.concat(parts, ignore_index=True)
    all_df = all_df[["trade_date", "symbol", "unit_nav", "ann_nav", "adj_nav"]].sort_values(
        ["trade_date", "symbol"]
    )
    return all_df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 本地存储（CSV 格式：symbol, date, volume, open, high, low, close, adj_close）
# ---------------------------------------------------------------------------

def _symbol_file(symbol: str) -> Path:
    return DATA_DIR / f"{symbol}.csv"


def _get_last_date(symbol: str) -> Optional[str]:
    """读取某基金本地 CSV 的最后日期，返回 YYYYMMDD"""
    path = _symbol_file(symbol)
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["date"], usecols=["date"])
    if df.empty:
        return None
    return df["date"].max().strftime("%Y%m%d")


def _get_first_date(symbol: str) -> Optional[str]:
    """读取某基金本地 CSV 的最早日期，返回 YYYYMMDD"""
    path = _symbol_file(symbol)
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["date"], usecols=["date"])
    if df.empty:
        return None
    return df["date"].min().strftime("%Y%m%d")


def _rename_fields(df: pd.DataFrame) -> pd.DataFrame:
    """统一字段命名"""
    df = df.copy()
    df["date"] = pd.to_datetime(df["trade_date"], format="%Y%m%d")
    # 基金没有 OHLC，用净值作为 close / adj_close
    df["close"] = df["unit_nav"]
    df["adj_close"] = df["adj_nav"]
    # 基金没有成交量，以 0 填充
    df["volume"] = 0
    df["open"] = df["close"]
    df["high"] = df["close"]
    df["low"] = df["close"]
    return df[["symbol", "date", "volume", "open", "high", "low", "close", "adj_close"]]


def save_nav(df: pd.DataFrame) -> None:
    """将净值长表拆分为每只基金的 CSV，自动增量合并"""
    for sym, sub in df.groupby("symbol"):
        path = _symbol_file(sym)
        out = _rename_fields(sub)
        if path.exists():
            old = pd.read_csv(path, parse_dates=["date"])
            out = pd.concat([old, out], ignore_index=True)
            out = out.drop_duplicates(subset=["date"], keep="last")
        out = out.sort_values("date").reset_index(drop=True)
        out.to_csv(path, index=False)


def load_symbol(symbol: str) -> pd.DataFrame:
    """加载单只基金 CSV"""
    path = _symbol_file(symbol)
    if not path.exists():
        raise FileNotFoundError(f"{symbol} 数据不存在: {path}")
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def load_nav(start: str = "20220101", end: str = "20991231") -> pd.DataFrame:
    """加载所有本地基金数据为长表"""
    parts: List[pd.DataFrame] = []
    for csv in DATA_DIR.glob("*.OF.csv"):
        df = pd.read_csv(csv, parse_dates=["date"])
        df["symbol"] = csv.stem
        parts.append(df)
    if not parts:
        return pd.DataFrame(columns=["date", "symbol", "adj_close"])
    df = pd.concat(parts, ignore_index=True)
    df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]
    return df.sort_values(["date", "symbol"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# ETF 日线数据（fund_daily + fund_adj → 后复权）
# ---------------------------------------------------------------------------

def download_etf_daily(
    ts_code: str,
    start_date: str = "20200101",
    end_date: Optional[str] = None,
    sleep: float = 0.2,
) -> pd.DataFrame:
    """下载单只 ETF 日线（按年分批）+ 复权因子，计算后复权价

    Returns:
        DataFrame 列: symbol, date, volume, open, high, low, close, adj_close
        其中 adj_close = close × adj_factor（后复权）
    """
    pro = ts.pro_api()
    if not end_date:
        end_date = pd.Timestamp.now().strftime("%Y%m%d")

    daily_parts = []
    for year in range(int(start_date[:4]), int(end_date[:4]) + 1):
        y_start = max(f"{year}0101", start_date)
        y_end = min(f"{year}1231", end_date)
        df = pro.fund_daily(
            ts_code=ts_code,
            start_date=y_start,
            end_date=y_end,
            fields="ts_code,trade_date,open,high,low,close,vol",
        )
        time.sleep(sleep)
        if df is not None and not df.empty:
            daily_parts.append(df)

    if not daily_parts:
        return pd.DataFrame(
            columns=["symbol", "date", "volume", "open", "high", "low", "close", "adj_close"]
        )

    daily = pd.concat(daily_parts, ignore_index=True)

    # 复权因子
    adj = pro.fund_adj(ts_code=ts_code, start_date=start_date, end_date=end_date,
                       fields="ts_code,trade_date,adj_factor")
    time.sleep(sleep)
    if adj is None or adj.empty:
        daily["adj_factor"] = 1.0
    else:
        adj = adj.sort_values("trade_date")
        merged = daily.sort_values("trade_date").merge(
            adj[["trade_date", "adj_factor"]], on="trade_date", how="left"
        )
        merged["adj_factor"] = merged["adj_factor"].ffill().bfill().fillna(1.0)
        daily = merged

    for col in ("open", "high", "low", "close"):
        daily[col] = pd.to_numeric(daily[col], errors="coerce")
    daily["volume"] = pd.to_numeric(daily["vol"], errors="coerce").fillna(0)
    daily["adj_close"] = daily["close"] * daily["adj_factor"]
    daily = daily.rename(columns={"ts_code": "symbol", "trade_date": "date"})
    daily["date"] = pd.to_datetime(daily["date"], format="%Y%m%d")

    return (
        daily[["symbol", "date", "volume", "open", "high", "low", "close", "adj_close"]]
        .sort_values("date")
        .reset_index(drop=True)
    )


def download_all_etf(
    symbols: Optional[Sequence[str]] = None,
    start_date: str = "20200101",
    end_date: Optional[str] = None,
    sleep: float = 0.3,
) -> None:
    """批量下载 ETF 日线并保存 CSV（自动增量：本地最早日期晚于请求则全量）"""
    if symbols is None:
        symbols = list(ETF_POOL.keys())

    for code in symbols:
        path = DATA_DIR / f"{code}.csv"
        first = None
        if path.exists():
            df = pd.read_csv(path, parse_dates=["date"])
            if not df.empty:
                first = df["date"].min().strftime("%Y%m%d")
        if first and start_date < first:
            print(f"[tushare] {code} 本地最早 {first}，历史缺失，全量重下")
        print(f"[tushare] ETF {code} 下载中 ...")
        df = download_etf_daily(code, start_date, end_date, sleep=sleep)
        if df.empty:
            print(f"[tushare] 警告: {code} 无数据")
            continue
        # 合并保存（按 date 去重）
        if path.exists():
            old = pd.read_csv(path, parse_dates=["date"])
            df = pd.concat([old, df], ignore_index=True)
            df = df.drop_duplicates(subset=["date"], keep="last")
        df = df.sort_values("date").reset_index(drop=True)
        df.to_csv(path, index=False)
        print(f"  {path.name}: {len(df)} 行")


def load_etf_daily(start: str = "20200101", end: str = "20991231") -> pd.DataFrame:
    """加载全部本地 ETF 日线为长表（v11 池 + 行业池 + 基准）"""
    all_symbols = set(ETF_POOL) | set(INDUSTRY_ETF_POOL) | {BENCHMARK_OF_UNIVERSE}
    parts: List[pd.DataFrame] = []
    for code in all_symbols:
        path = DATA_DIR / f"{code}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, parse_dates=["date"])
        parts.append(df)
    if not parts:
        return pd.DataFrame(columns=["date", "symbol", "close", "adj_close"])
    df = pd.concat(parts, ignore_index=True)
    df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]
    return df.sort_values(["date", "symbol"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# SW 行业估值（pe_pct / [valuation] 估值门控需要）
# ---------------------------------------------------------------------------

def download_sw_val(
    sw_codes: Optional[Sequence[str]] = None,
    start_date: str = "20170101",
    end_date: Optional[str] = None,
    sleep: float = 0.25,
) -> None:
    """下载 SW L1 行业指数日线估值（pe/pb），存 data/sw_val_<code>.csv

    indicators.load_sw_pe_pct() 读这些文件算 PE 滚动分位。缺文件时
    pe_pct 因子与 [valuation] 估值门控会自动降级（不报错，只是无增益）。
    """
    if sw_codes is None:
        # ETF_TO_SW 在 indicators 里，延迟导入避免循环依赖
        from indicators import ETF_TO_SW
        sw_codes = sorted(set(ETF_TO_SW.values()))

    pro = ts.pro_api()
    for code in sw_codes:
        path = DATA_DIR / f"sw_val_{code}.csv"
        df = pro.sw_daily(
            ts_code=code, start_date=start_date, end_date=end_date,
            fields="ts_code,trade_date,close,pe,pb",
        )
        time.sleep(sleep)
        if df is None or df.empty:
            print(f"[tushare] {code} 无估值数据")
            continue
        df = df.sort_values("trade_date").reset_index(drop=True)
        if path.exists():
            old = pd.read_csv(path, dtype={"trade_date": str})
            df = pd.concat([old, df], ignore_index=True)
            df = df.drop_duplicates(subset=["trade_date"], keep="last")
            df = df.sort_values("trade_date").reset_index(drop=True)
        df.to_csv(path, index=False)
        print(f"  {path.name}: {len(df)} 行")


# ---------------------------------------------------------------------------
# ETF 份额（flow_state / share_chg 资金流因子需要）
# ---------------------------------------------------------------------------

def download_all_share(
    symbols: Optional[Sequence[str]] = None,
    start_date: str = "20190101",
    end_date: Optional[str] = None,
    sleep: float = 0.25,
) -> None:
    """下载 ETF 份额（fd_share，万份），存 data/share_<symbol>.csv

    indicators.load_share_chg() 读这些文件算份额日变动率。
    缺文件的标的在资金流因子里保持 NaN（不报错）。
    """
    if symbols is None:
        symbols = list(ETF_POOL.keys())

    pro = ts.pro_api()
    for code in symbols:
        path = DATA_DIR / f"share_{code}.csv"
        df = pro.fund_share(
            ts_code=code, start_date=start_date, end_date=end_date,
            fields="ts_code,trade_date,fd_share",
        )
        time.sleep(sleep)
        if df is None or df.empty:
            print(f"[tushare] {code} 无份额数据")
            continue
        df = df.sort_values("trade_date").reset_index(drop=True)
        if path.exists():
            old = pd.read_csv(path, dtype={"trade_date": str})
            df = pd.concat([old, df], ignore_index=True)
            df = df.drop_duplicates(subset=["trade_date"], keep="last")
            df = df.sort_values("trade_date").reset_index(drop=True)
        df.to_csv(path, index=False)
        print(f"  {path.name}: {len(df)} 行")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="下载场外基金 / ETF / 行业 ETF / 份额 / SW 估值数据",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  python tushare_utils.py --all        # 首次全量（推荐）\n"
            "  python tushare_utils.py --etf        # 只更新 v11 ETF 池\n"
            "  python tushare_utils.py              # 只更新场外基金净值\n"
            "  python tushare_utils.py --sw --share # 补 SW 估值与份额\n"
        ),
    )
    parser.add_argument("--start", default="20200101", help="起始日期 YYYYMMDD")
    parser.add_argument("--end", default=None, help="结束日期 YYYYMMDD")
    parser.add_argument("--token", default=None, help="Tushare token（覆盖配置文件）")
    parser.add_argument("--etf", action="store_true", help="ETF 日线池（v11 的 13 只）")
    parser.add_argument("--industry", action="store_true", help="行业 ETF 池（RRG/资金流的 15 只）")
    parser.add_argument("--share", action="store_true", help="ETF 份额（资金流因子）")
    parser.add_argument("--sw", action="store_true", help="SW 行业估值（pe_pct 因子）")
    parser.add_argument("--all", action="store_true", help="以上全部（首次全量）")
    args = parser.parse_args()

    try:
        set_token(args.token)
    except RuntimeError as exc:
        # token 缺失是新手最常见的一步，不该甩一屏 traceback 吓人
        print(f"\n[错误] {exc}\n", file=sys.stderr)
        sys.exit(1)
    do_all = args.all

    # 1. 场外基金净值（无任何 flag 时的默认行为，保持向后兼容）
    if do_all or not (args.etf or args.industry or args.share or args.sw):
        data = download_all(start_date=args.start, end_date=args.end, auto_incremental=True)
        if data.empty:
            print("[tushare] 场外基金无新数据需要下载")
        else:
            save_nav(data)
            print(f"[tushare] 已保存 {len(data)} 条新记录到 {DATA_DIR}")
        for sym in FUND_POOL:
            path = _symbol_file(sym)
            if path.exists():
                print(f"  {path.name}: {len(pd.read_csv(path))} 行")

    # 2. ETF 日线（v11 池 + 行业池 + 基准，一次覆盖所有非场外标的）
    if do_all or args.etf or args.industry:
        symbols = list(dict.fromkeys(
            list(ETF_POOL.keys())
            + (list(INDUSTRY_ETF_POOL.keys()) if (do_all or args.industry) else [])
            + [BENCHMARK_OF_UNIVERSE]
        ))
        print(f"[tushare] 下载 {len(symbols)} 只 ETF 日线 ...")
        download_all_etf(symbols, start_date=args.start, end_date=args.end)

    # 3. ETF 份额
    if do_all or args.share:
        print("[tushare] 下载 ETF 份额 ...")
        download_all_share(start_date=args.start, end_date=args.end)

    # 4. SW 行业估值
    if do_all or args.sw:
        print("[tushare] 下载 SW 行业估值 ...")
        download_sw_val(start_date=max(args.start, "20170101"), end_date=args.end)

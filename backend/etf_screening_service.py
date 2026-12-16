"""ETF 筛选服务

从本地 etf_bars 读取最新截面，计算区间收益（按复权价），关联 etf_basic 的
fund_type 分类，支持按类别（宽基/行业/QDII 等）与收益指标倒序排列。
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from alphalab.config import DATALAKE_DIR

ETF_BARS_DIR = DATALAKE_DIR / "parquet" / "etf_bars"

# 收益指标定义: (字段名, 显示名, 交易日近似窗口)
# 近似窗口按 250 日/年换算，实际按最近交易日的区间对齐计算
PERIODS = [
    ("roc_5", "ROC(5日)", 5),
    ("roc_20", "ROC(20日)", 20),
    ("ret_120d", "近半年收益", 120),
    ("ret_250d", "近一年收益", 250),
]


class EtfScreeningService:
    """ETF 筛选服务"""

    def __init__(self):
        from alphalab.data.storage import Storage
        self._storage = Storage()

    # ------------------ 数据加载 ------------------

    def _load_recent(self, lookback_days: int = 300) -> pd.DataFrame:
        """加载近 lookback_days 个交易日（自然日近似）的 ETF 行情"""
        years = sorted(
            int(p.stem.split("=")[-1]) for p in ETF_BARS_DIR.glob("year=*.parquet")
            if p.stem.split("=")[-1].isdigit()
        )
        if not years:
            return pd.DataFrame()

        parts = []
        # 多读一年避免跨年时窗口不足
        for year in years[-(2 if lookback_days > 250 else 1):]:
            path = ETF_BARS_DIR / f"year={year}.parquet"
            if path.exists():
                parts.append(pd.read_parquet(path))
        if not parts:
            return pd.DataFrame()
        df = pd.concat(parts, ignore_index=True)
        if df.empty:
            return df

        # 只保留最近 lookback_days*2 自然日内的数据，控制内存
        cutoff = pd.to_datetime(df["trade_date"].max()) - pd.Timedelta(days=lookback_days * 2)
        df["trade_date"] = df["trade_date"].astype(str)
        df = df[df["trade_date"] >= cutoff.strftime("%Y%m%d")].copy()
        return df

    def _latest_trade_date(self, df: pd.DataFrame) -> Optional[str]:
        return df["trade_date"].max() if not df.empty else None

    # ------------------ 收益计算 ------------------

    def _compute_metrics(self, df: pd.DataFrame, latest: str) -> pd.DataFrame:
        """以最新交易日为截面，计算各期收益（复权口径）"""
        # 复权价：close × factor
        df = df.copy()
        df["adj_close"] = df["close"] * df["factor"]

        # 最新截面价格与名称
        snap = df[df["trade_date"] == latest][["symbol", "close", "adj_close", "volume", "amount"]].copy()

        # 各期收益：最新 adj_close / N 交易日前 adj_close - 1
        dates = sorted(df["trade_date"].unique())
        for field, _label, window in PERIODS:
            if len(dates) > window:
                base_date = dates[-(window + 1)]
                base = df[df["trade_date"] == base_date][["symbol", "adj_close"]].rename(
                    columns={"adj_close": f"base_{field}"}
                )
                snap = snap.merge(base, on="symbol", how="left")
                snap[field] = snap["adj_close"] / snap[f"base_{field}"] - 1
            else:
                snap[field] = float("nan")
            snap = snap.drop(columns=[c for c in [f"base_{field}"] if c in snap.columns], errors="ignore")

        # 剔除辅助列
        snap = snap.drop(columns=["adj_close"], errors="ignore")
        return snap

    def _attach_basic(self, snap: pd.DataFrame) -> pd.DataFrame:
        """关联 ETF 基础信息（名称、fund_type、分类）"""
        basic = self._storage.read_etf_basic()
        if basic.empty:
            return snap
        # symbol 后缀风格不同时直接按 symbol 对齐
        snap = snap.merge(basic[["symbol", "name", "fund_type"]], on="symbol", how="left")
        # fund_type 缺失的（如退市或未收录）标记为"其他"
        snap["fund_type"] = snap["fund_type"].fillna("其他")
        return snap

    # ------------------ 类别体系 ------------------

    @staticmethod
    def _classify(df: pd.DataFrame) -> pd.DataFrame:
        """按名称关键词把 ETF 归入大类（宽基/行业/主题/QDII/债券/商品/货币）"""
        import re

        def classify_one(row) -> str:
            name = str(row.get("name", "") or "")
            fund_type = str(row.get("fund_type", "") or "")
            if fund_type == "REITs":
                return "REITs"
            if fund_type == "货币型":
                return "货币"
            if fund_type == "债券型":
                return "债券"
            # QDII: 名称或类型线索
            if "QDII" in name or "海外" in name or (
                re.search(r"(纳指|标普|恒生|恒生科技|日经|德国|法国|亚太|美国|印度|越南|沙特|原油)", name)
            ):
                return "QDII/海外"
            # 商品: 黄金、白银、豆粕等
            if re.search(r"(黄金|白银|豆粕|有色金属|铜|原油|能源化工)", name):
                return "商品"
            # 宽基: 常见规模指数
            if re.search(
                r"(上证50|沪深300|中证500|中证800|中证1000|中证A500|中证A50|A500|创业板|科创50|科创板50|"
                r"北证50|深证100|中证全指|国证2000|中证2000|MSCI中国A50|上证180|上证380|红利|双创|"
                r"中证100|基本面50|央视50|上证指数|上证综指|深证成指|创业板指)",
                name,
            ) and not re.search(r"(科创主题|创主题)", name):
                return "宽基"
            # 其余股票型按名称细分行业/主题
            if fund_type in ("股票型", "混合型"):
                return "行业/主题"
            return "其他"

        df = df.copy()
        df["category"] = df.apply(classify_one, axis=1)
        return df

    # ------------------ 详情查询 ------------------

    def detail(self, symbol: str, adjusted: str = "raw") -> Dict[str, Any]:
        """
        单只 ETF 时间序列详情

        Args:
            symbol: ETF 代码，如 510300.SH
            adjusted: "raw" 不复权 / "qfq" 前复权 / "hfq" 后复权
        """
        parts = []
        for p in sorted(ETF_BARS_DIR.glob("year=*.parquet")):
            try:
                df = pd.read_parquet(p)
                if "symbol" not in df.columns or "trade_date" not in df.columns:
                    continue
                df = df[df["symbol"] == symbol].copy()
                if not df.empty:
                    parts.append(df)
            except Exception:  # noqa: BLE001
                continue

        if not parts:
            return {"symbol": symbol, "error": "无数据"}

        df = pd.concat(parts, ignore_index=True)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df.sort_values("trade_date").reset_index(drop=True)

        # 复权
        if adjusted == "qfq":
            latest_factor = df["factor"].iloc[-1]
            df["close_adj"] = df["close"] * df["factor"] / latest_factor
        elif adjusted == "hfq":
            df["close_adj"] = df["close"] * df["factor"]
        else:
            df["close_adj"] = df["close"]

        dates = df["trade_date"].dt.strftime("%Y-%m-%d").tolist()
        closes = [float(v) if pd.notna(v) else None for v in df["close_adj"]]
        volumes = [float(v) if pd.notna(v) else None for v in df["volume"]]
        amounts = [float(v) if pd.notna(v) else None for v in df["amount"]]

        # 日涨跌幅（复权口径）
        day_pct = None
        if len(closes) >= 2 and closes[-1] is not None and closes[-2] is not None:
            day_pct = closes[-1] / closes[-2] - 1

        # 区间收益（复权口径，按交易日窗口）
        rets: Dict[str, Any] = {}
        adj = df["close_adj"]
        for field, _label, window in PERIODS:
            rets[field] = (
                float(adj.iloc[-1] / adj.iloc[-(window + 1)] - 1)
                if len(adj) > window
                else None
            )

        # 基础信息
        basic = self._storage.read_etf_basic()
        name = fund_type = None
        if not basic.empty and "symbol" in basic.columns:
            row = basic[basic["symbol"] == symbol]
            if not row.empty:
                name = row.iloc[0].get("name")
                fund_type = row.iloc[0].get("fund_type")

        # 起始日期与最新因子
        first_date = dates[0] if dates else None
        latest_factor = float(df["factor"].iloc[-1]) if pd.notna(df["factor"].iloc[-1]) else None

        return {
            "symbol": symbol,
            "name": name,
            "fund_type": fund_type,
            "latest_date": dates[-1] if dates else None,
            "latest_close": closes[-1] if closes else None,
            "latest_factor": latest_factor,
            "first_date": first_date,
            "day_pct": day_pct,
            "rets": rets,
            "dates": dates,
            "closes": closes,
            "volumes": volumes,
            "amounts": amounts,
        }

    # ------------------ 查询入口 ------------------

    def get_categories(self) -> List[Dict[str, Any]]:
        """返回可选类别及 ETF 数量（按最新截面）"""
        df = self._load_recent(30)
        if df.empty:
            return []
        latest = self._latest_trade_date(df)
        snap = self._compute_metrics(df, latest)
        snap = self._attach_basic(snap)
        snap = self._classify(snap)
        counts = snap["category"].value_counts()
        return [
            {"code": cat, "name": cat, "count": int(n)}
            for cat, n in counts.items()
        ]

    def screen(
        self,
        category: Optional[str] = None,
        sort_by: str = "roc_20",
        limit: int = 50,
        trade_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        ETF 筛选

        Args:
            category: 类别过滤（宽基/行业/主题/QDII/海外/债券/商品/货币），None=全部
            sort_by: 排序字段（roc_5/roc_20/ret_120d/ret_250d/volume/amount）
            limit: 返回条数
            trade_date: 截面日期，默认最新
        """
        df = self._load_recent(300)
        if df.empty:
            return {"trade_date": None, "total": 0, "data": []}

        latest = trade_date or self._latest_trade_date(df)
        snap = self._compute_metrics(df, latest)
        snap = self._attach_basic(snap)
        snap = snap[["symbol", "name", "fund_type", "close", "volume", "amount"] + [p[0] for p in PERIODS]]
        snap = self._classify(snap)

        if category:
            snap = snap[snap["category"] == category]

        if sort_by not in snap.columns:
            sort_by = "roc_20"
        snap = snap.sort_values(by=sort_by, ascending=False)

        snap = snap.head(limit)
        data = snap.replace([float("inf"), float("-inf")], float("nan")).fillna("").to_dict(orient="records")
        return {
            "trade_date": latest,
            "total": int(len(snap)),
            "data": data,
        }

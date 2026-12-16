"""场外基金筛选服务

从本地 fund_nav 读取净值序列，计算多区间年化收益（复权净值口径），
关联 fund_basic 的 invest_type/fund_type，支持按分类筛选与详情跳转。
面向长期大类资产配置。
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from alphalab.config import DATALAKE_DIR

FUND_NAV_DIR = DATALAKE_DIR / "parquet" / "fund_nav"

# 年化区间定义: (字段名, 显示名, 折算年数)
PERIODS = [
    ("ret_1y", "近1年年化", 1),
    ("ret_3y", "近3年年化", 3),
    ("ret_5y", "近5年年化", 5),
    ("ret_inception", "成立至今年化", None),  # None = 全历史
]


class FundScreeningService:
    """场外基金筛选服务"""

    def __init__(self):
        from alphalab.data.storage import Storage
        self._storage = Storage()

    # ------------------ 数据加载 ------------------

    def _load_nav(self, years: Optional[List[int]] = None) -> pd.DataFrame:
        """加载净值序列（默认近 6 年，5 年年化 + 成立至今需要全历史时另拉）"""
        all_years = sorted(
            int(p.stem.split("=")[-1]) for p in FUND_NAV_DIR.glob("year=*.parquet")
            if p.stem.split("=")[-1].isdigit()
        )
        if not all_years:
            return pd.DataFrame(columns=["symbol", "trade_date", "adj_nav"])
        if years is None:
            # 成立至今年化需要全历史
            years = all_years
        parts = []
        for year in years:
            path = FUND_NAV_DIR / f"year={year}.parquet"
            if path.exists():
                try:
                    parts.append(pd.read_parquet(path, columns=["symbol", "trade_date", "adj_nav"]))
                except Exception:  # noqa: BLE001
                    continue
        if not parts:
            return pd.DataFrame(columns=["symbol", "trade_date", "adj_nav"])
        return pd.concat(parts, ignore_index=True)

    # ------------------ 年化收益计算 ------------------

    def _compute_annualized(self, nav: pd.DataFrame) -> pd.DataFrame:
        """
        计算各区间年化收益（复权净值口径）

        年化公式: (末值/首值)^(365.25/自然日天数) - 1
        成立至今用首条净值日期；1/3/5 年按自然日窗口截取。
        历史不足区间的为 NaN（前端显示 '-'）。
        """
        if nav.empty:
            return pd.DataFrame(columns=["symbol"] + [p[0] for p in PERIODS])

        nav = nav.copy()
        nav["trade_date"] = pd.to_datetime(nav["trade_date"])
        nav = nav.dropna(subset=["adj_nav"])
        nav = nav.sort_values(["symbol", "trade_date"])

        latest_dt = nav["trade_date"].max()

        rows = []
        for symbol, g in nav.groupby("symbol"):
            g = g.drop_duplicates("trade_date")
            if len(g) < 30:  # 样本太少无意义
                continue
            end_nav = g["adj_nav"].iloc[-1]
            end_dt = g["trade_date"].iloc[-1]
            row = {"symbol": symbol}

            for field, _label, years in PERIODS:
                if years is None:
                    # 成立至今: 全历史
                    start_dt = g["trade_date"].iloc[0]
                    start_nav = g["adj_nav"].iloc[0]
                else:
                    start_dt = end_dt - pd.Timedelta(days=365.25 * years)
                    # 若成立晚于窗口起点（历史不足），该区间为 NaN
                    if g["trade_date"].iloc[0] > start_dt + pd.Timedelta(days=60):
                        row[field] = None
                        continue
                    window = g[g["trade_date"] >= start_dt]
                    if window.empty:
                        row[field] = None
                        continue
                    start_nav = window["adj_nav"].iloc[0]
                days = (end_dt - start_dt).days
                if days < 60 or start_nav <= 0 or end_nav <= 0:
                    row[field] = None
                    continue
                row[field] = (end_nav / start_nav) ** (365.25 / days) - 1

            rows.append(row)

        return pd.DataFrame(rows, columns=["symbol"] + [p[0] for p in PERIODS])

    # ------------------ 分类体系 ------------------

    def _attach_basic(self, snap: pd.DataFrame) -> pd.DataFrame:
        """关联基础信息并给出大类标签"""
        basic = self._storage.read_fund_basic()
        if basic.empty:
            snap = snap.copy()
            snap["name"] = None
            snap["category"] = "其他"
            snap["fund_type"] = None
            snap["invest_type"] = None
            return snap
        snap = snap.merge(basic[["symbol", "name", "fund_type", "invest_type"]], on="symbol", how="left")

        import re

        def classify(row) -> str:
            name = str(row.get("name") or "")
            fund_type = str(row.get("fund_type") or "")
            invest_type = str(row.get("invest_type") or "")
            if fund_type == "债券型":
                return "债券主动"
            if "QDII" in name or re.search(r"(恒生|港股|标普|纳斯|纳指|日经|印度|越南|德国|法国|海外|全球)", name):
                return "QDII/海外指数"
            if invest_type in ("被动指数型", "增强指数型"):
                # 宽基/行业主题/商品细分
                if re.search(r"(黄金|白银|原油|豆粕|有色|铜|商品)", name):
                    return "商品指数"
                if re.search(
                    r"(沪深300|中证500|中证800|中证1000|中证A500|中证A50|A500|上证50|上证180|上证380|"
                    r"创业板|科创|北证50|深证100|国证2000|中证2000|中证100|中证全指|上证指数|上证综指|"
                    r"深证成指|红利|双创|MSCI)",
                    name,
                ):
                    return "宽基指数"
                return "行业/主题指数"
            if fund_type == "混合型":
                return "偏债混合" if re.search(r"(偏债|稳健|双债|添利|增强收益)", name) else "混合(池外)"
            return "其他"

        snap["category"] = snap.apply(classify, axis=1)
        return snap

    # ------------------ 查询入口 ------------------

    def get_categories(self) -> List[Dict[str, Any]]:
        """返回可选类别及数量"""
        snap = self._snapshot()
        if snap.empty:
            return []
        counts = snap["category"].value_counts()
        return [{"code": c, "name": c, "count": int(n)} for c, n in counts.items()]

    def screen(
        self,
        category: Optional[str] = None,
        sort_by: str = "ret_3y",
        limit: int = 50,
    ) -> Dict[str, Any]:
        """场外基金筛选（年化收益倒序）"""
        snap = self._snapshot()
        if snap.empty:
            return {"data_date": None, "total": 0, "data": []}

        if category:
            snap = snap[snap["category"] == category]

        if sort_by not in snap.columns:
            sort_by = "ret_3y"
        snap = snap.sort_values(by=sort_by, ascending=False, na_position="last")

        snap = snap.head(limit)
        data = snap.replace([float("inf"), float("-inf")], float("nan")).fillna("").to_dict(orient="records")
        return {
            "data_date": str(self._latest_date()),
            "total": int(len(snap)),
            "data": data,
        }

    def _latest_date(self) -> Optional[str]:
        years = sorted(
            int(p.stem.split("=")[-1]) for p in FUND_NAV_DIR.glob("year=*.parquet")
            if p.stem.split("=")[-1].isdigit()
        )
        if not years:
            return None
        path = FUND_NAV_DIR / f"year={years[-1]}.parquet"
        try:
            df = pd.read_parquet(path, columns=["trade_date"])
            return str(df["trade_date"].max())
        except Exception:  # noqa: BLE001
            return None

    def _snapshot(self) -> pd.DataFrame:
        """净值 → 年化 → 基础信息 → 分类的完整截面（供 get_categories/screen 共用）"""
        nav = self._load_nav()
        if nav.empty:
            return pd.DataFrame()
        rets = self._compute_annualized(nav)
        if rets.empty:
            return pd.DataFrame()
        snap = self._attach_basic(rets)
        return snap

    # ------------------ 详情查询 ------------------

    def detail(self, symbol: str) -> Dict[str, Any]:
        """单只场外基金净值序列详情（复权净值口径）"""
        parts = []
        for p in sorted(FUND_NAV_DIR.glob("year=*.parquet")):
            try:
                df = pd.read_parquet(p)
                if "symbol" not in df.columns:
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

        dates = df["trade_date"].dt.strftime("%Y-%m-%d").tolist()
        adj_navs = [float(v) if pd.notna(v) else None for v in df["adj_nav"]]
        unit_navs = [float(v) if pd.notna(v) else None for v in df.get("unit_nav")]

        # 基础信息
        basic = self._storage.read_fund_basic()
        name = fund_type = invest_type = management = None
        if not basic.empty and "symbol" in basic.columns:
            row = basic[basic["symbol"] == symbol]
            if not row.empty:
                name = row.iloc[0].get("name")
                fund_type = row.iloc[0].get("fund_type")
                invest_type = row.iloc[0].get("invest_type")
                management = row.iloc[0].get("management")

        # 最新与历史净值
        latest_nav = adj_navs[-1] if adj_navs else None
        latest_unit = unit_navs[-1] if unit_navs else None
        first_date = dates[0] if dates else None
        latest_date = dates[-1] if dates else None
        day_pct = None
        if len(adj_navs) >= 2 and adj_navs[-1] and adj_navs[-2]:
            day_pct = adj_navs[-1] / adj_navs[-2] - 1

        # 区间年化
        rets = self._compute_annualized(df.rename(columns={"adj_nav": "adj_nav"})[["symbol", "trade_date", "adj_nav"]])
        ret_row = rets.iloc[0].to_dict() if not rets.empty else {}

        return {
            "symbol": symbol,
            "name": name,
            "fund_type": fund_type,
            "invest_type": invest_type,
            "management": management,
            "first_date": first_date,
            "latest_date": latest_date,
            "latest_nav": latest_nav,
            "latest_unit_nav": latest_unit,
            "day_pct": day_pct,
            "rets": {k: ret_row.get(k) for k in [p[0] for p in PERIODS]},
            "dates": dates,
            "adj_navs": adj_navs,
            "unit_navs": unit_navs,
        }

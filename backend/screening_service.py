"""指标选股服务

仅读取本地因子宽表（factors/year=*.parquet），支持多条件筛选、排序、分页。
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from alphalab.config import DATALAKE_DIR
from alphalab.data.storage import Storage
from alphalab.lab.factors.registry import get_builtin_fields, get_builtin_factors


PARQUET_DIR = DATALAKE_DIR / "parquet" / "factors"


class ScreeningService:
    """指标选股服务"""

    INDEX_COLS = ["symbol", "trade_date"]

    def __init__(self):
        self.storage = Storage()

    def _path(self, year: int) -> Path:
        return PARQUET_DIR / f"year={year}.parquet"

    def load(self, year: int) -> pd.DataFrame:
        path = self._path(year)
        if not path.exists():
            return pd.DataFrame(columns=self.INDEX_COLS)
        return pd.read_parquet(path)

    def _latest_trade_date(self) -> Optional[str]:
        """获取宽表最新交易日期"""
        years = sorted(
            [int(p.stem.split("=")[-1]) for p in PARQUET_DIR.glob("year=*.parquet") if p.stem.split("=")[-1].isdigit()]
        )
        if not years:
            return None
        for year in reversed(years):
            df = self.load(year)
            if df.empty or "trade_date" not in df.columns:
                continue
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            return df["trade_date"].max().strftime("%Y%m%d")
        return None

    def _load_snapshot(self, trade_date: Optional[str] = None, pool: Optional[str] = None) -> pd.DataFrame:
        """加载最新一天的截面数据（仅读宽表 + 股票基础信息）"""
        if trade_date is None:
            trade_date = self._latest_trade_date()
            if trade_date is None:
                return pd.DataFrame()
        else:
            trade_date = pd.to_datetime(trade_date).strftime("%Y%m%d")

        year = int(trade_date[:4])
        df = self.load(year)
        if df.empty:
            return pd.DataFrame()

        df["trade_date"] = pd.to_datetime(df["trade_date"])
        target = pd.to_datetime(trade_date)
        df = df[df["trade_date"] == target].copy()

        # 合并股票名称、行业等基础信息
        df_basic = self.storage.read_stock_basic()
        if not df_basic.empty:
            df = df.merge(df_basic, on="symbol", how="left")

        if pool:
            df = self._apply_pool(df, trade_date, pool)

        return df

    def _apply_pool(self, df: pd.DataFrame, trade_date: str, pool: str) -> pd.DataFrame:
        """按指数成分股过滤截面"""
        from alphalab.data.index_weight import IndexWeightStore

        dt = pd.to_datetime(trade_date)
        year = dt.year
        members = IndexWeightStore().load(pool, year)
        if members.empty:
            return df

        members["trade_date"] = pd.to_datetime(members["trade_date"])
        members = members.sort_values("trade_date")
        snapshot = members[members["trade_date"] <= dt]
        if snapshot.empty:
            return df
        latest_date = snapshot["trade_date"].max()
        members_t = snapshot[snapshot["trade_date"] == latest_date]["con_code"].unique()
        return df[df["symbol"].isin(members_t)].copy()

    def get_available_fields(self) -> List[Dict[str, Any]]:
        """返回所有可用字段（基础字段 + 衍生因子）"""
        fields = get_builtin_fields()
        factors = get_builtin_factors()
        result = []
        for f in fields:
            result.append({
                "name": f["name"],
                "display_name": f"{f['display_name']} ({f['name']})",
                "group": f["group"],
                "type": "field",
            })
        for f in factors:
            result.append({
                "name": f["name"],
                "display_name": f"{f['display_name']} ({f['name']})",
                "group": f"{f['group']}",
                "type": "factor",
            })
        return result

    def screen(
        self,
        conditions: List[Dict[str, Any]],
        sort_by: Optional[str] = None,
        sort_asc: bool = True,
        trade_date: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
        pool: Optional[str] = None,
    ) -> Dict[str, Any]:
        """执行指标选股"""
        df = self._load_snapshot(trade_date, pool=pool)
        if df.empty:
            return {"total": 0, "page": page, "page_size": page_size, "data": []}

        for cond in conditions:
            df = self._apply_condition(df, cond)

        if sort_by and sort_by in df.columns:
            df = df.sort_values(by=sort_by, ascending=sort_asc)
        else:
            df = df.sort_values(by="symbol", ascending=True)

        total = len(df)

        start = (page - 1) * page_size
        end = start + page_size
        df_page = df.iloc[start:end]

        data = df_page.replace([float("inf"), float("-inf")], float("nan")).fillna("").to_dict(orient="records")

        return {
            "total": int(total),
            "page": int(page),
            "page_size": int(page_size),
            "data": data,
        }

    def _apply_condition(self, df: pd.DataFrame, cond: Dict[str, Any]) -> pd.DataFrame:
        field = cond.get("field")
        op = cond.get("op")
        value = cond.get("value")

        if not field or not op or field not in df.columns:
            return df

        s = df[field]

        if op == ">":
            df = df[s > value]
        elif op == ">=":
            df = df[s >= value]
        elif op == "<":
            df = df[s < value]
        elif op == "<=":
            df = df[s <= value]
        elif op == "==":
            df = df[s == value]
        elif op == "!=":
            df = df[s != value]
        elif op == "between":
            min_v, max_v = value
            df = df[(s >= min_v) & (s <= max_v)]
        elif op == "in":
            df = df[s.isin(value)]

        return df

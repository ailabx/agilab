"""数据查询统一入口

封装 Storage、IndexWeightStore、PITSnapshot，
提供日线行情（个股/ETF）、交易日历、基础信息、指数成分股、PIT 财务截面的统一查询。

资产类型统一用 asset 参数区分，取值 "stock"（个股，默认）或 "etf"（场内基金）。

使用示例:
    from alphalab.data import DataQueryUtils

    query = DataQueryUtils()

    # 读取 2024 年个股/ETF 日线
    df = query.load_daily(2024)
    df = query.load_daily(2024, asset="etf")

    # 日期范围 + 标的过滤
    df = query.load_daily_range("20240101", "20241231", symbols=["510300.SH"], asset="etf")

    # 基础信息（etf 含 fund_type，支持 pandas query 表达式筛选）
    df = query.read_basic(asset="etf", query="fund_type == '股票型'")

    # 指数成分股 / PIT 财务截面
    df = query.load_index_weight("000300.SH", 2024)
    df = query.pit_at_trade_date("20240101")
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal, Optional, Sequence

import pandas as pd

from alphalab.data.index_weight import IndexWeightStore, build_index_membership_matrix
from alphalab.data.pit_financials import PITSnapshot
from alphalab.data.schema import AssetType
from alphalab.data.storage import Storage

# asset → Parquet 存储分区
_ASSET_CATEGORY = {
    "stock": "daily_bars",
    "etf": "etf_bars",
    "fund": "fund_nav",
    "future": "fut_bars",
    "cb": "cb_bars",
}


class DataQueryUtils:
    """数据查询统一入口"""

    def __init__(self) -> None:
        self.storage = Storage()
        self.index_store = IndexWeightStore()
        self.pit_snapshot = PITSnapshot()

    @staticmethod
    def _category(asset: AssetType) -> str:
        """asset → 存储分区名，未知类型报错"""
        try:
            return _ASSET_CATEGORY[asset]
        except KeyError:
            raise ValueError(f"未知资产类型: {asset}（可选 stock / etf）")

    # ------------------ 行情/元数据查询 ------------------

    def load_daily(self, year: int, asset: AssetType = "stock") -> pd.DataFrame:
        """读取某年日线数据

        Args:
            year: 年份
            asset: "stock" 个股 / "etf" 场内基金
        """
        return self.storage.load_daily(year, category=self._category(asset))

    def load_daily_range(
        self,
        start: str,
        end: str,
        symbols: Optional[Sequence[str]] = None,
        asset: AssetType = "stock",
    ) -> pd.DataFrame:
        """读取指定日期范围的日线数据，可过滤标的

        Args:
            start: 开始日期，如 20240101
            end: 结束日期，如 20241231
            symbols: 标的列表，None 表示不过滤
            asset: "stock" 个股 / "etf" 场内基金
        """
        category = self._category(asset)
        start_year = int(start[:4])
        end_year = int(end[:4])
        parts = []
        for year in range(start_year, end_year + 1):
            df = self.storage.load_daily(year, category)
            if not df.empty:
                parts.append(df)
        if not parts:
            return pd.DataFrame()
        df = pd.concat(parts, ignore_index=True)
        df["trade_date"] = df["trade_date"].astype(str)
        df = df[(df["trade_date"] >= start) & (df["trade_date"] <= end)]
        if symbols is not None:
            df = df[df["symbol"].isin(symbols)]
        return df.reset_index(drop=True)

    def read_trade_cal(self) -> pd.DataFrame:
        """读取交易日历"""
        return self.storage.read_trade_cal()

    def read_basic(self, asset: AssetType = "stock", query: Optional[str] = None) -> pd.DataFrame:
        """读取基础信息

        Args:
            asset: "stock" 个股（industry 等） / "etf" 场内基金（fund_type） /
                   "fund" 场外基金（invest_type / benchmark 等）
            query: pandas query 表达式，如 "fund_type == '股票型'"，默认全量
        """
        if asset == "stock":
            df = self.storage.read_stock_basic()
        elif asset == "fund":
            df = self.storage.read_fund_basic()
        elif asset == "future":
            df = self.storage.read_fut_basic()
        elif asset == "cb":
            df = self.storage.read_cb_basic()
        else:
            df = self.storage.read_etf_basic()
        if query and not df.empty:
            df = df.query(query)
        return df

    # ------------------ 期货主连查询 ------------------

    def load_main(self, ts_code: str) -> pd.DataFrame:
        """读取期货品种主连复权序列（如 CU.SHF，需先构建 fut_main）"""
        from alphalab.data.future_downloader import FUT_MAIN_DIR

        path = FUT_MAIN_DIR / f"{ts_code.replace('.', '_')}.parquet"
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(path)

    def list_main_symbols(self) -> list:
        """列出已构建主连的期货品种"""
        from alphalab.data.future_downloader import FUT_MAIN_DIR

        return sorted(p.stem.replace("_", ".") for p in FUT_MAIN_DIR.glob("*.parquet"))

    # ------------------ 可转债截面查询 ------------------

    def cb_snapshot(self, trade_date: Optional[str] = None) -> pd.DataFrame:
        """
        可转债策略截面: 转债行情 + PIT 转股价 + 转股价值/溢价率/双低

        衍生指标（正股用不复权价，转股价条款按不复权价格约定）:
            转股价值 = 正股close × 100 / 转股价
            转股溢价率 = 转债close / 转股价值 - 1
            双低 = 转债close + 溢价率 × 100

        转股价 PIT 对齐: cb_share 取交易日前最近发布值（无历史记录时退回
        cb_basic 的 first_conv_price 初始转股价），避免未来函数。

        Args:
            trade_date: 截面日期，默认最新
        """
        from alphalab.data.cb_downloader import CB_SHARE_PARQUET_DIR

        # 1. 找最新截面日期
        if trade_date is None:
            years = sorted(
                int(p.stem.split("=")[-1]) for p in
                (self.storage._yearly_parquet_path(2020, "cb_bars").parent.glob("year=*.parquet"))
                if p.stem.split("=")[-1].isdigit()
            )
            if not years:
                return pd.DataFrame()
            trade_date = pd.read_parquet(
                self.storage._yearly_parquet_path(years[-1], "cb_bars"), columns=["trade_date"]
            )["trade_date"].max()

        year = int(str(trade_date)[:4])
        bars = self.storage.load_daily(year, category="cb_bars")
        if bars.empty:
            return pd.DataFrame()
        bars["trade_date"] = bars["trade_date"].astype(str)
        snap = bars[bars["trade_date"] == str(trade_date)].copy()
        if snap.empty:
            return pd.DataFrame()

        # 2. 元数据（正股代码、简称）
        basic = self.storage.read_cb_basic()
        if not basic.empty:
            snap = snap.merge(
                basic[["symbol", "bond_short_name", "stk_code", "conv_price", "first_conv_price", "delist_date"]],
                on="symbol", how="left",
            )

        # 3. PIT 转股价（cb_share 截面日前最近发布值）
        share_parts = []
        for y in range(2010, year + 1):
            p = CB_SHARE_PARQUET_DIR / f"year={y}.parquet"
            if p.exists():
                share_parts.append(pd.read_parquet(p))
        if share_parts:
            share = pd.concat(share_parts, ignore_index=True)
            share["end_date"] = share["end_date"].astype(str)
            share = share[share["end_date"] <= str(trade_date)]
            share = share.sort_values(["symbol", "end_date"])
            # 每只取最近一条
            latest = share.drop_duplicates("symbol", keep="last")[["symbol", "convert_price"]]
            latest = latest.rename(columns={"convert_price": "pit_conv_price"})
            snap = snap.merge(latest, on="symbol", how="left")

        # 合成生效转股价: 优先 cb_share 的 PIT 值，缺失退回当前/初始转股价
        snap["effective_conv_price"] = snap.get("pit_conv_price")
        fallback = snap["conv_price"].fillna(snap["first_conv_price"])
        snap["effective_conv_price"] = snap["effective_conv_price"].fillna(fallback)

        # 4. 正股收盘价（不复权）→ 衍生指标
        stk = snap.dropna(subset=["stk_code"])
        if not stk.empty:
            stock_close = self._stock_close_lookup(set(stk["stk_code"]), str(trade_date))
            snap = snap.assign(stk_close=snap["stk_code"].map(stock_close))
        else:
            snap["stk_close"] = None

        valid = snap["effective_conv_price"].notna() & snap["stk_close"].notna() & (snap["effective_conv_price"] > 0)
        snap["conv_value"] = None
        snap.loc[valid, "conv_value"] = snap.loc[valid, "stk_close"] * 100.0 / snap.loc[valid, "effective_conv_price"]
        snap["premium_rate"] = None
        m = valid & (snap["conv_value"] > 0)
        snap.loc[m, "premium_rate"] = snap.loc[m, "close"] / snap.loc[m, "conv_value"] - 1
        snap["double_low"] = None
        snap.loc[m, "double_low"] = snap.loc[m, "close"] + snap.loc[m, "premium_rate"] * 100

        return snap.sort_values("double_low", na_position="last").reset_index(drop=True)

    def _stock_close_lookup(self, stk_codes, trade_date: str) -> dict:
        """批量查正股某日不复权收盘价（只用当日行,跨年边界按需多读一年）"""
        out = {}
        year = int(trade_date[:4])
        for y in (year,):
            df = self.storage.load_daily(y)
            if df.empty:
                continue
            df["trade_date"] = df["trade_date"].astype(str)
            day = df[df["trade_date"] == trade_date]
            if day.empty:
                continue
            out.update(dict(zip(day["symbol"], day["close"])))
        return {k: v for k, v in out.items() if k in stk_codes}

    # ------------------ 指数成分股查询 ------------------

    def load_index_weight(self, index_code: str, year: int) -> pd.DataFrame:
        """读取某指数某年成分股数据"""
        return self.index_store.load(index_code, year)

    def load_index_weight_range(self, index_code: str, years: Sequence[int]) -> pd.DataFrame:
        """读取某指数多年成分股数据"""
        return self.index_store.load_range(index_code, years)

    def get_index_membership_matrix(
        self,
        index_code: str,
        years: Sequence[int],
        trade_dates: pd.DatetimeIndex,
        all_symbols: Sequence[str],
    ) -> pd.DataFrame:
        """构造 date × symbol 的成分股布尔矩阵"""
        return build_index_membership_matrix(index_code, years, trade_dates, all_symbols)

    # ------------------ PIT 财务查询 ------------------

    def pit_at(self, cutoff: datetime) -> pd.DataFrame:
        """返回 cutoff 时刻可见的最新财务截面"""
        return self.pit_snapshot.at(cutoff)

    def pit_at_trade_date(self, trade_date: str | date) -> pd.DataFrame:
        """返回某交易日收盘后可用的财务截面"""
        return self.pit_snapshot.at_trade_date(trade_date)

    def pit_at_trade_dates(self, trade_dates: pd.DatetimeIndex) -> pd.DataFrame:
        """批量返回多个交易日的财务截面"""
        return self.pit_snapshot.at_trade_dates(trade_dates)


# 兼容命令行查询入口
def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="AlphaLab 数据查询统一入口")
    parser.add_argument("--daily", type=int, help="查询某年日线数据，如 --daily 2024")
    parser.add_argument("--asset", choices=["stock", "etf"], default="stock", help="资产类型")
    parser.add_argument("--basic", action="store_true", help="查询基础信息")
    parser.add_argument("--trade-cal", action="store_true", help="查询交易日历")
    parser.add_argument("--index-weight", type=str, help="查询指数成分股，格式: index_code,year，如 000300.SH,2024")
    args = parser.parse_args()

    query = DataQueryUtils()
    if args.daily:
        print(query.load_daily(args.daily, asset=args.asset))
    elif args.basic:
        print(query.read_basic(args.asset))
    elif args.trade_cal:
        print(query.read_trade_cal())
    elif args.index_weight:
        index_code, year = args.index_weight.split(",")
        print(query.load_index_weight(index_code, int(year)))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

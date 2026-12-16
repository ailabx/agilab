"""
可转债策略数据提供器（lab 回测引擎数据层）

职责：把三份数据拼成引擎可消费的行情长表，并预计算衍生因子列：
  1. cb_bars          转债日线（价格本身就是净值形态，不复权）
  2. cb_share         转股价历史（PIT: 截面前最近发布值，防未来函数）
  3. daily_bars       正股日线（不复权价算转股价值；复权价算动量因子）

衍生因子（注入列，ExpressionEvaluator 命中列名直接跳过重算）:
  - conv_value      转股价值 = stk_close × 100 / effective_conv_price
  - premium_rate    转股溢价率 = close / conv_value - 1
  - double_low      双低 = close + premium_rate × 100
  - double_low_rank 双低截面百分位（低=优）
  - stk_mom20       正股 20 日动量（后复权价，跨除权连续）
  - stk_rank20      正股 20 日动量截面百分位
  - cb_turnover     转债 20 日日均成交额（元）
  - cb_vol_rank     成交额 20 日均值截面百分位
  - bond_age        距上市天数（新券定价不稳定，供表达式过滤）

口径说明:
  - PIT 转股价: cb_share 按发布日（end_date）取截面前最近一条；
    无记录时退回 cb_basic.conv_price（当前值）/ first_conv_price（初始值）
  - 转股价值用不复权正股价: 转股价条款按不复权价格约定
  - stk_mom20 用后复权价: 除权不影响动量连续性
  - cb_daily.amount 单位为千元（元 = amount × 1000）
  - 流动性/价格过滤用 drop 行实现（引擎把缺失 bar 视为停牌:
    以最后已知价估值、不参与调仓），避免 NaN 污染持仓估值
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from alphalab.backtest.data_provider import DataProvider

# cb_share 独立分区目录（与 cb_downloader.CB_SHARE_PARQUET_DIR 同路径）
CB_SHARE_DIR = Path.home() / ".agilab" / "datalake" / "parquet" / "cb_share"


class CBDataProvider(DataProvider):
    """可转债策略数据提供器（lab 引擎兼容）"""

    def __init__(self, min_price: float = 60.0, min_amount_wan: float = 500.0,
                 warmup_days: int = 40):
        """
        Args:
            min_price: 剔除深度违约风险券的价格下限（全程生效）
            min_amount_wan: 20 日日均成交额下限（万元），0 表示不过滤
            warmup_days: 滚动因子预热交易日数（mom20/amt20，含缓冲）
        """
        self.min_price = min_price
        self.min_amount_wan = min_amount_wan
        self.warmup_days = warmup_days
        self._name_map: Optional[dict] = None
        self._cache: Optional[pd.DataFrame] = None
        self._cache_key: Optional[tuple] = None

    # ------------------------------------------------------------------
    # 行情加载 + 因子预计算
    # ------------------------------------------------------------------
    def load_bars(self, symbols: List[str], start_date: str,
                  end_date: Optional[str] = None) -> pd.DataFrame:
        if not end_date:
            end_date = datetime.now().strftime("%Y%m%d")

        key = (start_date, end_date, self.min_price, self.min_amount_wan)
        if self._cache is None or self._cache_key != key:
            df = self._build(start_date, end_date)
            self._cache = df
            self._cache_key = key

        df = self._cache
        if symbols:
            df = df[df["symbol"].isin(symbols)]
        return df

    def _build(self, start_date: str, end_date: str) -> pd.DataFrame:
        from alphalab.data.storage import Storage

        storage = Storage()
        start_year = int(start_date[:4])
        end_year = int(end_date[:4])
        years = range(start_year, end_year + 1)

        # ---------- 1. 转债日线（回测区间） ----------
        parts = [storage.load_daily(y, category="cb_bars") for y in years]
        parts = [p for p in parts if not p.empty]
        if not parts:
            raise RuntimeError(
                f"cb_bars 无 {start_date}~{end_date} 数据，请先运行 "
                "python alphalab/data/cb_downloader.py --build"
            )
        bars = pd.concat(parts, ignore_index=True)
        bars["trade_date"] = bars["trade_date"].astype(str)
        bars = bars[(bars["trade_date"] >= start_date) & (bars["trade_date"] <= end_date)]

        # ---------- 2. 元数据 ----------
        basic = storage.read_cb_basic()
        if basic.empty:
            raise RuntimeError("cb_basic 为空，请先构建可转债基础信息")
        universe = sorted(bars["symbol"].unique().tolist())

        # ---------- 3. 全历史窗口（含预热） ----------
        first_dt = bars["trade_date"].min()
        last_dt = bars["trade_date"].max()
        all_years = range(int(first_dt[:4]), int(last_dt[:4]) + 1)
        all_parts = [storage.load_daily(y, category="cb_bars") for y in all_years]
        all_parts = [p for p in all_parts if not p.empty]
        bars_all = pd.concat(all_parts, ignore_index=True)
        bars_all["trade_date"] = bars_all["trade_date"].astype(str)
        all_dates = np.array(sorted(bars_all["trade_date"].unique()))
        idx = int(np.searchsorted(all_dates, first_dt))
        warm_idx = max(0, idx - self.warmup_days)
        warm_start = str(all_dates[warm_idx])
        bars_warm = bars_all[bars_all["trade_date"] >= warm_start].copy()

        # ---------- 4. PIT 转股价宽表 ----------
        # PIT 纪律: cb_share 取截面前最近发布值; 首条记录之前的空窗用
        # cb_basic.first_conv_price（初始转股价，发行时静态已知）填充;
        # 绝不用 conv_price（当前值，含未来下修信息 → 前视偏差）
        share = self._load_share_history()
        cp = self._pit_conv_price(share, universe, sorted(bars_warm["trade_date"].unique()))
        cp = cp.reindex(columns=universe)
        first_cp = pd.to_numeric(
            basic.set_index("symbol").reindex(universe)["first_conv_price"], errors="coerce")
        cp = cp.apply(lambda col: col.fillna(first_cp.get(col.name, np.nan)))

        # ---------- 5. 正股行情（复权 + 不复权双口径） ----------
        basic_sub = basic[basic["symbol"].isin(universe)]
        stk_codes = sorted(set(basic_sub["stk_code"].dropna()))
        # 正股预热: 从 warm_start 前一个自然年开始加载，保证 mom20 满窗
        stock_start_year = int(str(warm_start)[:4]) - 1
        stock_years = range(stock_start_year, int(last_dt[:4]) + 1)
        stk_raw_all, stk_adj_all = self._load_stock_matrices(stk_codes, stock_years)
        # 转债列 → 正股列映射（注意: 两只转债可能共享同一正股，
        # 逐券取列避免 rename 产生重复列标签）
        stk_code_map = basic_sub.set_index("symbol")["stk_code"].to_dict()

        def _map_stk(mat: pd.DataFrame) -> pd.DataFrame:
            if mat.empty:
                return pd.DataFrame(columns=universe)
            data = {}
            for sym in universe:
                sc = stk_code_map.get(sym)
                if sc is not None and sc in mat.columns:
                    data[sym] = mat[sc]
                else:
                    data[sym] = pd.Series(np.nan, index=mat.index)
            return pd.DataFrame(data, index=mat.index)

        # ---------- 6. 转债宽表与因子 ----------
        px = bars_warm.pivot(index="trade_date", columns="symbol", values="close")
        amount_w = bars_warm.pivot(index="trade_date", columns="symbol", values="amount")

        px_cols = px.columns
        cp = cp.reindex(index=px.index, columns=px_cols)
        stk_raw = _map_stk(stk_raw_all)
        stk_adj = _map_stk(stk_adj_all)

        conv_value = stk_raw * 100.0 / cp.replace(0.0, np.nan)
        premium = px / conv_value - 1.0
        double_low = px + premium * 100.0
        stk_mom20 = stk_adj.pct_change(20)
        amt20 = amount_w.rolling(20, min_periods=5).mean() * 1000.0  # 千元 → 元

        # 上市天数
        list_map = basic.set_index("symbol")["list_date"].astype(str).to_dict()
        dts = pd.to_datetime(px.index, format="%Y%m%d")
        age = {
            sym: (dts - pd.Timestamp(ld)).days
            for sym, ld in list_map.items()
            if ld and ld != "nan" and sym in px.columns
        }
        bond_age = pd.DataFrame(age, index=px.index) if age else pd.DataFrame(
            np.nan, index=px.index, columns=px.columns)

        factor_mats = {
            "conv_value": conv_value,
            "premium_rate": premium,
            "double_low": double_low,
            "double_low_rank": double_low.rank(axis=1, pct=True),
            "stk_mom20": stk_mom20,
            "stk_rank20": stk_mom20.rank(axis=1, pct=True),
            "cb_turnover": amt20,
            "cb_vol_rank": amt20.rank(axis=1, pct=True),
            "bond_age": bond_age,
        }

        # ---------- 7. 长表合成（只输出回测区间） ----------
        start_d, end_d = start_date, end_date

        def _long(mat: pd.DataFrame, col: str) -> pd.DataFrame:
            # 各矩阵索引可能不同（含/不含预热段），按自身索引过滤回测区间
            m = mat[(mat.index >= start_d) & (mat.index <= end_d)]
            out = m.stack(future_stack=True).reset_index()
            out.columns = ["date", "symbol", col]
            return out

        ohlc_parts = []
        for f in ("open", "high", "low", "close", "volume", "amount"):
            m = bars_warm.pivot(index="trade_date", columns="symbol", values=f)
            ohlc_parts.append(_long(m, f))
        df = ohlc_parts[0]
        for p in ohlc_parts[1:]:
            df = df.merge(p, on=["date", "symbol"], how="outer")

        for col, mat in factor_mats.items():
            df = df.merge(_long(mat, col), on=["date", "symbol"], how="left")

        # ---------- 8. 质量过滤（drop 行 = 引擎停牌语义） ----------
        n0 = len(df)
        # 未上市/无行情的 NaN 行（stack future_stack 保留的空格子）必须剔除
        df = df[df["close"].notna()]
        if self.min_price > 0:
            df = df[~(df["close"] < self.min_price)]
        if self.min_amount_wan > 0:
            df = df[~(df["cb_turnover"] < self.min_amount_wan * 1e4)]
        dropped = n0 - len(df)

        df["vwap"] = df["close"]
        df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
        print(f"[CBDataProvider] 回测区间 {start_date}~{end_date}，券池 {len(universe)} 只，"
              f"过滤 {dropped} 行（min_price={self.min_price}, "
              f"min_amount={self.min_amount_wan}万）")
        return df

    # ------------------------------------------------------------------
    # 基准
    # ------------------------------------------------------------------
    def load_benchmark(self, benchmark: str, start_date: str,
                       end_date: Optional[str] = None) -> pd.Series:
        """基准: 默认 511380.SH（转债ETF）；其历史早于 2020 时回退 510300.SH"""
        from alphalab.data.storage import Storage

        if not end_date:
            end_date = datetime.now().strftime("%Y%m%d")
        storage = Storage()

        def _load(sym: str) -> pd.Series:
            parts = []
            for year in range(int(start_date[:4]), int(end_date[:4]) + 1):
                d = storage.load_daily(year, category="etf_bars")
                if not d.empty:
                    parts.append(d)
            if not parts:
                return pd.Series(dtype=float)
            df = pd.concat(parts, ignore_index=True)
            df = df[df["symbol"] == sym]
            if df.empty:
                return pd.Series(dtype=float)
            df["date"] = pd.to_datetime(df["trade_date"], format="%Y%m%d")
            df = df.sort_values("date").set_index("date")
            px = df["close"] * df["factor"] if "factor" in df.columns else df["close"]
            return px.pct_change().fillna(0)

        s = _load(benchmark)
        if s.empty and benchmark == "511380.SH":
            s = _load("510300.SH")
        return s

    def query_symbol_name(self, symbol: str) -> str:
        if self._name_map is None:
            self._name_map = {}
            from alphalab.data.storage import Storage
            basic = Storage().read_cb_basic()
            if not basic.empty:
                sub = basic[["symbol", "bond_short_name"]].dropna()
                self._name_map = dict(zip(sub["symbol"], sub["bond_short_name"]))
        return self._name_map.get(symbol, symbol)

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _load_share_history(self) -> pd.DataFrame:
        """合并全部 cb_share 年分区（含 PIT 转股价）"""
        parts = []
        for p in sorted(CB_SHARE_DIR.glob("year=*.parquet")):
            parts.append(pd.read_parquet(p))
        if not parts:
            return pd.DataFrame(columns=["symbol", "end_date", "convert_price"])
        share = pd.concat(parts, ignore_index=True)
        share["end_date"] = share["end_date"].astype(str)
        # 同日多条去重（保留最后一条）
        share = share.drop_duplicates(["symbol", "end_date"], keep="last")
        return share.sort_values(["symbol", "end_date"])

    @staticmethod
    def _pit_conv_price(share: pd.DataFrame, universe: list,
                        trade_dates: list) -> pd.DataFrame:
        """转股价 PIT 宽表: 每个 (交易日, 转债) 取截面前最近发布值"""
        if share.empty:
            return pd.DataFrame()
        share = share[share["symbol"].isin(universe)]
        trade_idx = pd.to_datetime(pd.Index(trade_dates), format="%Y%m%d")
        out = {}
        for sym, g in share.groupby("symbol"):
            s = pd.to_numeric(g["convert_price"], errors="coerce")
            s.index = pd.to_datetime(g["end_date"], format="%Y%m%d")
            s = s[~s.index.duplicated(keep="last")].sort_index().dropna()
            if s.empty:
                continue
            aligned = s.reindex(trade_idx, method="ffill")
            aligned.index = trade_dates
            out[sym] = aligned
        return pd.DataFrame(out) if out else pd.DataFrame()

    @staticmethod
    def _load_stock_matrices(stk_codes: List[str], years) -> tuple:
        """正股收盘宽表: (不复权, 后复权)"""
        from alphalab.data.storage import Storage

        storage = Storage()
        parts = []
        for y in years:
            df = storage.load_daily(y, category="daily_bars")
            if not df.empty:
                parts.append(df)
        if not parts:
            return pd.DataFrame(), pd.DataFrame()
        stock = pd.concat(parts, ignore_index=True)
        stock["trade_date"] = stock["trade_date"].astype(str)
        stock = stock[stock["symbol"].isin(stk_codes)]
        raw = stock.pivot(index="trade_date", columns="symbol", values="close").sort_index()
        if "factor" in stock.columns:
            adj = stock.assign(adj_close=stock["close"] * stock["factor"])
            adj = adj.pivot(index="trade_date", columns="symbol", values="adj_close").sort_index()
        else:
            adj = raw.copy()
        return raw, adj

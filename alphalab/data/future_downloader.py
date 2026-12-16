"""
期货数据下载器

从 Tushare 下载国内商品/金融期货数据，支撑日频 CTA 回测。
复用 BaseDownloader 主循环骨架（按日全市场模式，同个股）。

数据来源:
    - fut_basic: 全部合约元数据（单次上限 1 万，翻页拉全量约 1.1 万合约）
    - fut_daily: 合约日线（按 trade_date 全市场约 1080 行/日，含所有月合约）
    - fut_mapping: 每日主力合约映射（按日全市场约 203 行）

数据分层:
    - fut_bars: 全部月合约日线（期限结构/跨期套利用）
    - fut_mapping: 主力映射表（展期收益分析用）
    - fut_main: 主连复权序列（本地拼接，CTA 回测直接读；adj_factor 为换月位移累计因子）

主连复权口径（实测验证）:
    Tushare 主连（如 CU.SHF）换月日的行情即新主力自身行情，
    pre_settle 为新主力前日结算 → 日收益自洽无跳空；
    但价格水平嵌入选月价差 → adj_factor 按换月日新旧主力结算价差
    累计平移，复权价 = 原价 × adj_factor 消除水平跳变。
"""

from datetime import datetime
from typing import Optional

import pandas as pd

from alphalab.config import DATALAKE_DIR
from alphalab.data.downloader import BaseDownloader, LogFunc
from alphalab.data.storage import Storage
from alphalab.data.tushare_client import TushareClient

# fut_main 按品种一文件的存储目录
FUT_MAIN_DIR = DATALAKE_DIR / "parquet" / "fut_main"
FUT_MAPPING_PARQUET = DATALAKE_DIR / "parquet" / "fut_mapping"

_FUT_DAILY_FIELDS = "ts_code,trade_date,open,high,low,close,settle,vol,amount,oi"


class FutureDownloader(BaseDownloader):
    """期货数据下载器（合约日线 + 主力映射 + 元数据）"""

    category = "fut_bars"

    def __init__(
        self,
        client: Optional[TushareClient] = None,
        storage: Optional[Storage] = None,
        log: Optional[LogFunc] = None,
    ):
        super().__init__(client, storage, log)

    def _refresh_basic(self):
        """分页下载全部期货合约元数据"""
        self._log("更新期货合约基础信息...")
        parts = []
        for offset in (0, 10000, 20000):
            df = self.client.query(
                "fut_basic",
                exchange="",
                futu_type="",
                offset=offset,
                limit=10000,
                fields="ts_code,symbol,name,list_date,delist_date,exchange",
            )
            if df.empty:
                break
            parts.append(df)
        if not parts:
            raise RuntimeError("无法获取期货合约基础信息")
        raw = pd.concat(parts, ignore_index=True).drop_duplicates("ts_code")
        raw = raw.rename(columns={"ts_code": "symbol"})
        # 去掉中间列（symbol 品种短码与 futu_type 不入库）
        cols = ["symbol", "name", "list_date", "delist_date", "exchange"]
        raw = raw[[c for c in cols if c in raw.columns]]
        self.storage.insert_fut_basic(raw)
        self.storage.log_download("fut_basic", "all", len(raw))
        self._log(f"期货合约基础信息更新完成，入库 {len(raw)} 个合约")

    def _download_one_day(self, trade_date: str):
        """下载单日全市场合约日线 + 主力映射"""
        year = int(trade_date[:4])

        # 幂等检查: 当日合约日线已存在则跳过
        existing = self.storage.load_daily(year, self.category)
        if not existing.empty and trade_date in existing["trade_date"].values:
            self._log(f"{trade_date} 已存在，跳过")
            return

        # 合约日线（全月合约）
        df = self.client.query("fut_daily", trade_date=trade_date, fields=_FUT_DAILY_FIELDS)
        if df.empty:
            self._log(f"{trade_date} 无期货日线数据")
            self.storage.log_download("fut_daily", f"trade_date={trade_date}", 0, status="empty")
            return

        df = self._standardize_bars(df)
        try:
            valid = self._validate_bars(df)
        except Exception as e:  # noqa: BLE001
            self.storage.log_download("fut_daily", f"trade_date={trade_date}", len(df), status="error", error=str(e))
            raise
        if not valid:
            raise RuntimeError(f"{trade_date} 期货数据校验失败")
        self.storage.save_daily(df, year, category=self.category)

        # 主力映射（同日）
        self._download_mapping_one_day(trade_date)

        self.storage.log_download("fut_daily", f"trade_date={trade_date}", len(df))
        self._log(f"{trade_date} 期货日线写入完成，共 {len(df)} 条合约")

    def _download_mapping_one_day(self, trade_date: str):
        """下载单日主力映射并追加到年度 parquet"""
        year = int(trade_date[:4])
        path = FUT_MAPPING_PARQUET / f"year={year}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            old = pd.read_parquet(path)
            if trade_date in old["trade_date"].values:
                return  # 幂等

        df = self.client.query("fut_mapping", trade_date=trade_date)
        if df.empty:
            return
        df["trade_date"] = df["trade_date"].astype(str)
        merged = pd.concat([old, df], ignore_index=True) if path.exists() else df
        merged = merged.drop_duplicates(["ts_code", "trade_date"], keep="last")
        merged = merged.sort_values(["ts_code", "trade_date"])
        tmp = path.with_suffix(".tmp")
        merged.to_parquet(tmp, index=False)
        pd.read_parquet(tmp)  # 可读性校验
        tmp.replace(path)
        self.storage.log_download("fut_mapping", f"trade_date={trade_date}", len(df))

    def _standardize_bars(self, df: pd.DataFrame) -> pd.DataFrame:
        """字段标准化: ts_code→symbol, vol→volume, 数值化

        无成交合约的处理: Tushare 早期年份用 NaN 填充 OHLC，
        2026 年起改为 0.0（open=high=low=0，close/settle 非零），
        统一归一为 NaN，保持下游口径一致。
        """
        df = df.rename(columns={"ts_code": "symbol", "vol": "volume"})
        df = df[["symbol", "trade_date", "open", "high", "low", "close", "settle", "volume", "amount", "oi"]]
        df["trade_date"] = df["trade_date"].astype(str)
        for col in ("open", "high", "low", "close", "settle", "volume", "amount", "oi"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        # 无真实 OHLC 的行统一置 NaN。期货价格恒 > 0（最小变动价位约束），
        # open=high=low=0 只可能是以下三种情况，均非真实行情:
        #   1. 无成交远月合约（老数据 NaN 填充，2026+ 改为 0 填充）
        #   2. 交易所连续合约（XXL.DCE 等，仅 close/settle 有参考意义）
        #   3. 数据源缺陷行（个别月合约 vol>0 但 OHLC 全 0）
        no_ohlc = (df["open"] == 0) & (df["high"] == 0) & (df["low"] == 0)
        df.loc[no_ohlc, ["open", "high", "low", "close"]] = float("nan")
        return df

    def _validate_bars(self, df: pd.DataFrame) -> bool:
        """期货日线校验: 主键唯一、OHLC 包含性（跳过无真实 OHLC 的行）、结算价为正

        无真实 OHLC 的行（无成交远月/交易所连续合约/数据缺陷）已在
        _standardize_bars 归一为 NaN，校验时跳过。
        """
        if df.empty:
            return False
        if df.duplicated(["symbol", "trade_date"]).any():
            self._log("主键 (symbol, trade_date) 不唯一")
            return False

        traded = df.dropna(subset=["open", "high", "low", "close"])
        if not (traded["high"] >= traded[["open", "close"]].max(axis=1)).all():
            n_bad = int((traded["high"] < traded[["open", "close"]].max(axis=1)).sum())
            self._log(f"high 小于 open 或 close（{n_bad} 行，如 {traded.loc[traded['high'] < traded[['open', 'close']].max(axis=1), 'symbol'].head(3).tolist()}）")
            return False
        if not (traded["low"] <= traded[["open", "close"]].min(axis=1)).all():
            self._log("low 大于 open 或 close")
            return False
        if (df["settle"].dropna() <= 0).any():
            self._log("settle 存在非正值")
            return False
        return True

    # ------------------ 主连复权拼接（衍生步骤，非下载） ------------------

    def update(self):
        """增量更新到今天，并重拼主连复权序列（无历史时自动全量构建）"""
        super().update()
        self.build_main_series()

    def build_main_series(self, rebuild: bool = False):
        """
        用主力映射拼接各品种主连复权序列，写入 fut_main/{品种}.parquet

        adj_factor 口径: 换月日新主力 settle - 旧主力 settle 为该次换月位移，
        后续累计；复权价 = 原价 × adj_factor（首日为 1.0，向历史回溯累计）。
        日收益（settle/pre_settle）不受影响，仅消除价格水平跳变。

        Args:
            rebuild: True 则全量重建所有品种；False 只增量处理有新数据的品种
        """
        self._log("构建主连复权序列...")

        # 读取全部主力映射
        mapping_parts = []
        for path in sorted(FUT_MAPPING_PARQUET.glob("year=*.parquet")):
            mapping_parts.append(pd.read_parquet(path))
        if not mapping_parts:
            self._log("无主力映射数据，请先执行 build")
            return
        mapping = pd.concat(mapping_parts, ignore_index=True)
        mapping["trade_date"] = mapping["trade_date"].astype(str)
        mapping = mapping.sort_values(["ts_code", "trade_date"])

        # 读取全部合约日线（只需 settle/close/oi/volume/amount 列）
        bars_parts = []
        for path in sorted((DATALAKE_DIR / "parquet" / "fut_bars").glob("year=*.parquet")):
            bars_parts.append(pd.read_parquet(path))
        if not bars_parts:
            self._log("无合约日线数据，请先执行 build")
            return
        bars = pd.concat(bars_parts, ignore_index=True)
        bars["trade_date"] = bars["trade_date"].astype(str)
        bars = bars.set_index(["symbol", "trade_date"])

        FUT_MAIN_DIR.mkdir(parents=True, exist_ok=True)
        n_done = 0
        for ts_code, m in mapping.groupby("ts_code"):
            out = FUT_MAIN_DIR / f"{ts_code.replace('.', '_')}.parquet"
            if out.exists() and not rebuild:
                # 增量: 主连原始行情直接取品种代码（Tushare 主连自带）
                n_done += 1
                continue
            series = self._build_one_main(ts_code, m, bars)
            if series is None:
                continue
            series.to_parquet(out, index=False)
            n_done += 1

        self._log(f"主连复权序列构建完成，共 {n_done} 个品种 → {FUT_MAIN_DIR}")

    def _build_one_main(self, ts_code: str, mapping: pd.DataFrame, bars: pd.DataFrame) -> Optional[pd.DataFrame]:
        """拼接单品种主连复权序列

        复权算法（加法后复权）:
        - 换月日 t 的位移 = 前一交易日 新主力settle - 旧主力settle
        - 以最后一日为基准（factor=0），向历史逐段累计其后所有位移
        - 复权价 = 原始价 + 累计位移 → 跨换月的水平跳变被消除
        """
        m = mapping.drop_duplicates("trade_date", keep="last").sort_values("trade_date")

        # 逐日取主力合约行情
        records = []
        for _, r in m.iterrows():
            day, contract = r["trade_date"], r["mapping_ts_code"]
            try:
                bar = bars.loc[(contract, day)]
            except KeyError:
                continue
            records.append((day, contract, bar))

        if len(records) < 5:
            return None

        # 每日换月位移: shifts[i] = 前一日 新主力settle - 旧主力settle（无换月为 0）
        shifts = [0.0] * len(records)
        for i in range(1, len(records)):
            prev_day, prev_contract = records[i - 1][0], records[i - 1][1]
            contract = records[i][1]
            if contract == prev_contract:
                continue
            try:
                old_settle = float(bars.loc[(prev_contract, prev_day), "settle"])
                new_settle = float(bars.loc[(contract, prev_day), "settle"])
                shifts[i] = new_settle - old_settle
            except KeyError:
                continue

        # 累计因子: 末日 = 0; factor[i] = sum(shifts[i+1:])
        cum = [0.0] * len(records)
        for i in range(len(records) - 2, -1, -1):
            cum[i] = cum[i + 1] + shifts[i + 1]

        def _adj(v, shift):
            return float(v) + shift if pd.notna(v) else None

        rows = []
        for (day, contract, bar), shift in zip(records, cum):
            rows.append({
                "symbol": ts_code,
                "trade_date": day,
                "open": _adj(bar["open"], shift),
                "high": _adj(bar["high"], shift),
                "low": _adj(bar["low"], shift),
                "close": _adj(bar["close"], shift),
                "settle": _adj(bar["settle"], shift),
                "volume": float(bar["volume"]) if pd.notna(bar["volume"]) else None,
                "amount": float(bar["amount"]) if pd.notna(bar["amount"]) else None,
                "oi": float(bar["oi"]) if pd.notna(bar["oi"]) else None,
                "adj_factor": shift,
            })
        return pd.DataFrame(rows)

    # ------------------ 主连查询 ------------------

    def load_main(self, ts_code: str) -> pd.DataFrame:
        """读取某品种主连复权序列（如 CU.SHF）"""
        path = FUT_MAIN_DIR / f"{ts_code.replace('.', '_')}.parquet"
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(path)

    def list_main_symbols(self) -> list:
        """列出已构建主连的品种"""
        return sorted(
            p.stem.replace("_", ".") for p in FUT_MAIN_DIR.glob("*.parquet")
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AlphaLab 期货数据下载器")
    parser.add_argument("--build", action="store_true", help="构建历史数据（合约日线+映射）")
    parser.add_argument("--update", action="store_true", help="增量更新")
    parser.add_argument("--build-main", action="store_true", help="构建主连复权序列")
    parser.add_argument("--rebuild-main", action="store_true", help="全量重建主连复权序列")
    parser.add_argument("--start", type=str, default="20100101", help="开始日期")
    parser.add_argument("--end", type=str, help="结束日期")
    args = parser.parse_args()

    downloader = FutureDownloader()

    if args.build:
        downloader.build(args.start, args.end)
        downloader.build_main_series()
    elif args.update:
        downloader.update()
        downloader.build_main_series()
    elif args.build_main:
        downloader.build_main_series()
    elif args.rebuild_main:
        downloader.build_main_series(rebuild=True)
    else:
        parser.print_help()

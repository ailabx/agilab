"""
可转债数据下载器

从 Tushare 下载可转债数据，支持双低/溢价率类策略研究。
复用 BaseDownloader 主循环骨架（按日全市场模式，同个股）。

数据来源:
    - cb_basic: 全部可转债元数据（含当前转股价、条款、正股代码，约 1180 只含退市）
    - cb_daily: 可转债日线（按 trade_date 全市场，约 320 只/日）
    - cb_share: 转股价历史与转股进度（按 end_date 不规律发布；按月区间拉取）

衍生层（查询时现算，见 DataQueryUtils.cb_snapshot）:
    转股价值 = 正股close × 100 / 转股价（正股用 daily_bars 不复权价）
    转股溢价率 = 转债价格 / 转股价值 - 1
    双低 = 转债价格 + 转股溢价率 × 100
    转股价 PIT 对齐: cb_share 按 end_date 取交易日前最近发布值
"""

from datetime import datetime
from typing import Optional

import pandas as pd

from alphalab.config import DATALAKE_DIR
from alphalab.data.downloader import BaseDownloader, LogFunc
from alphalab.data.storage import Storage
from alphalab.data.tushare_client import TushareClient

# cb_share 按月区间拉取（2010 → 今）
CB_SHARE_PARQUET_DIR = DATALAKE_DIR / "parquet" / "cb_share"

_CB_BASIC_FIELDS = (
    "ts_code,bond_short_name,stk_code,list_date,delist_date,conv_price,"
    "first_conv_price,conv_start_date,conv_end_date,coupon_rate,issue_size,"
    "maturity_date,exchange"
)


class CBDownloader(BaseDownloader):
    """可转债数据下载器（日线 + 元数据 + 转股价历史）"""

    category = "cb_bars"
    # 默认构建起点: 2020-01-01（2019 前市场规模小、条款不规范，无策略价值）
    DEFAULT_START = "20200101"

    def __init__(
        self,
        client: Optional[TushareClient] = None,
        storage: Optional[Storage] = None,
        log: Optional[LogFunc] = None,
    ):
        super().__init__(client, storage, log)

    def _refresh_basic(self):
        """下载全部可转债元数据（含退市，历史回测需要退市券）"""
        self._log("更新可转债基础信息...")
        df = self.client.query("cb_basic", fields=_CB_BASIC_FIELDS)
        if df.empty:
            raise RuntimeError("无法获取可转债基础信息")
        df = df.rename(columns={"ts_code": "symbol"})
        self.storage.insert_cb_basic(df)
        self.storage.log_download("cb_basic", "all", len(df))
        self._log(f"可转债基础信息更新完成，入库 {len(df)} 只（含退市）")

    def _download_one_day(self, trade_date: str):
        """下载单日全市场可转债日线"""
        year = int(trade_date[:4])

        existing = self.storage.load_daily(year, self.category)
        if not existing.empty and trade_date in existing["trade_date"].values:
            self._log(f"{trade_date} 已存在，跳过")
            return

        df = self.client.query("cb_daily", trade_date=trade_date)
        if df.empty:
            self._log(f"{trade_date} 无可转债日线数据")
            self.storage.log_download("cb_daily", f"trade_date={trade_date}", 0, status="empty")
            return

        df = self._standardize(df)
        if not self._validate_bars(df):
            raise RuntimeError(f"{trade_date} 可转债数据校验失败")

        self.storage.save_daily(df, year, category=self.category)
        self.storage.log_download("cb_daily", f"trade_date={trade_date}", len(df))
        self._log(f"{trade_date} 可转债日线写入完成，共 {len(df)} 只")

    def _standardize(self, df: pd.DataFrame) -> pd.DataFrame:
        """字段标准化: ts_code→symbol, vol→volume, 数值化"""
        df = df.rename(columns={"ts_code": "symbol", "vol": "volume"})
        df = df[["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount"]]
        df["trade_date"] = df["trade_date"].astype(str)
        for col in ("open", "high", "low", "close", "volume", "amount"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def _validate_bars(self, df: pd.DataFrame) -> bool:
        """可转债日线校验: 主键唯一、OHLC 包含性（跳过停牌券）

        停牌转债 open/high/low=0、close 保留昨收 —— 属正常数据，校验跳过。
        """
        if df.empty:
            return False
        if df.duplicated(["symbol", "trade_date"]).any():
            self._log("主键 (symbol, trade_date) 不唯一")
            return False

        traded = df[(df["open"] > 0) & (df["high"] > 0)]
        if not (traded["high"] >= traded[["open", "close"]].max(axis=1)).all():
            self._log("high 小于 open 或 close")
            return False
        if not (traded["low"] <= traded[["open", "close"]].min(axis=1)).all():
            self._log("low 大于 open 或 close")
            return False
        return True

    # ------------------ 转股价历史（cb_share，独立按月区间步骤） ------------------

    def update(self):
        """增量更新到今天（日线增量 + cb_share 补全 + 元数据刷新）

        重写 update 而非改 BaseDownloader: 本地无历史时自动全量构建的
        起点用 CB 自己的 DEFAULT_START（20200101），不影响其他资产
        （stock/etf/fund/future 仍为基类的 20100101）。
        """
        from datetime import datetime as _dt

        today = _dt.now().strftime("%Y%m%d")

        # 元数据
        self._refresh_trade_cal(self.DEFAULT_START, today)
        self._refresh_basic()

        # 无历史时自动从 DEFAULT_START 全量构建；有历史则增量
        latest = self._latest_downloaded_date()
        if latest is None:
            self._log(
                f"未找到 [{self.category}] 历史数据，"
                f"自动从 {self.DEFAULT_START} 开始全量构建..."
            )
            self.build(self.DEFAULT_START, today)
        else:
            self._log(f"从 {latest} 开始增量更新到 {today}")
            self.build(latest, today)

        self.download_share(self.DEFAULT_START)

    def download_share(self, start_date: str = "20200101", end_date: Optional[str] = None):
        """
        按月区间拉取 cb_share（转股价历史与转股进度），按 end_date 年份分区落盘

        cb_share 的记录按发布日（end_date）不规律更新（转股才发布），
        按月扫描区间保证完整覆盖。已存在的月跳过（幂等）。
        """
        if end_date is None:
            end_date = datetime.now().strftime("%Y%m%d")

        self._log("更新可转债转股价历史（cb_share）...")
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)

        months = pd.period_range(start=start, end=end, freq="M")
        n_new = 0
        for i, month in enumerate(months):
            m_start = month.start_time.strftime("%Y%m%d")
            m_end = month.end_time.strftime("%Y%m%d")

            # 幂等: 该月已有数据则跳过（末月例外，月末可能仍在增长）
            if not self._month_exists(month) or month == months[-1]:
                df = self.client.query("cb_share", start_date=m_start, end_date=m_end)
                if not df.empty:
                    df = df.rename(columns={"ts_code": "symbol"})
                    df["end_date"] = df["end_date"].astype(str)
                    self._save_share(df)
                    n_new += len(df)
            if (i + 1) % 50 == 0:
                self._log(f"cb_share 进度 {i + 1}/{len(months)} 月")

        self.storage.log_download("cb_share", f"{start_date}-{end_date}", n_new)
        self._log(f"cb_share 更新完成，新增 {n_new} 条记录")

    def _month_exists(self, month) -> bool:
        """检查某月是否已有 cb_share 数据"""
        year = month.year
        path = CB_SHARE_PARQUET_DIR / f"year={year}.parquet"
        if not path.exists():
            return False
        df = pd.read_parquet(path, columns=["end_date"])
        if df.empty:
            return False
        month_prefix = f"{month.year}{month.month:02d}"
        return (df["end_date"].astype(str).str.startswith(month_prefix)).any()

    def _save_share(self, df: pd.DataFrame):
        """cb_share 按 end_date 年份分区追加写入（去重幂等）"""
        df = df[["symbol", "end_date", "convert_price", "convert_ratio", "convert_vol", "acc_convert_vol"]]
        for col in ("convert_price", "convert_ratio", "convert_vol", "acc_convert_vol"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        for year, g in df.assign(_y=df["end_date"].str[:4]).groupby("_y"):
            path = CB_SHARE_PARQUET_DIR / f"year={year}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            old = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=df.columns[:-1])
            merged = pd.concat([old, g.drop(columns=["_y"])], ignore_index=True)
            merged = merged.drop_duplicates(subset=["symbol", "end_date"], keep="last")
            merged = merged.sort_values(["symbol", "end_date"])
            tmp = path.with_suffix(".tmp")
            merged.to_parquet(tmp, index=False)
            pd.read_parquet(tmp)
            tmp.replace(path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AlphaLab 可转债数据下载器")
    parser.add_argument("--build", action="store_true", help="构建历史数据（日线+转股价）")
    parser.add_argument("--update", action="store_true", help="增量更新")
    parser.add_argument("--share", action="store_true", help="仅更新转股价历史")
    parser.add_argument("--start", type=str, default=CBDownloader.DEFAULT_START, help="开始日期")
    parser.add_argument("--end", type=str, help="结束日期")
    args = parser.parse_args()

    downloader = CBDownloader()

    if args.build:
        downloader.build(args.start, args.end)
        downloader.download_share(args.start, args.end)
    elif args.update:
        downloader.update()
    elif args.share:
        downloader.download_share(args.start, args.end)
    else:
        parser.print_help()

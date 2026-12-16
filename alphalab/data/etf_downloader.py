"""
ETF 数据下载器

从 Tushare 下载场内基金（ETF/LOF 等）日线数据，按日全市场合并，按年存 Parquet。
复用 BaseDownloader 主循环骨架，与个股链路共用交易日历。

数据来源:
    - fund_basic (market='E'): 场内基金基础信息，含 fund_type
    - fund_daily: ETF 日线行情（单次上限 5000 条，按日全市场查约 1900 条）
    - fund_adj: ETF 复权因子（单次上限 2600 条；若场内基金扩容超限，
      需改为按 symbol 分片拉取）

裁剪规则（数据层唯一业务裁剪）:
    货币型基金仅保留银华日利（511880.SH），其余类型全部入库。
"""

from typing import Optional

import pandas as pd

from alphalab.data.downloader import BaseDownloader, LogFunc
from alphalab.data.storage import Storage
from alphalab.data.tushare_client import TushareClient

# 货币型基金白名单：只保留银华日利（价格型货基，~100 元，可作轮动现金仓）
MONEY_ETF_WHITELIST = {"511880.SH"}


class ETFDownloader(BaseDownloader):
    """场内基金数据下载器"""

    category = "etf_bars"

    def __init__(
        self,
        client: Optional[TushareClient] = None,
        storage: Optional[Storage] = None,
        log: Optional[LogFunc] = None,
    ):
        super().__init__(client, storage, log)
        # 完整类型映射（含全部货基），由 _refresh_basic 填充，用于日线货基过滤；
        # SQLite etf_basic 表按约定只存白名单货基
        self._basic_full = pd.DataFrame()

    def _refresh_basic(self):
        """下载或更新场内基金基础信息（入库时货基只保留白名单）"""
        self._log("更新场内基金基础信息...")
        df = self.client.query(
            "fund_basic",
            market="E",
            fields="ts_code,name,fund_type,list_date,delist_date,market",
        )
        if df.empty:
            raise RuntimeError("无法获取场内基金基础信息")
        df = df.rename(columns={"ts_code": "symbol"}).reset_index(drop=True)

        # 完整映射留内存，供日线下载时识别货基
        self._basic_full = df

        # 入库：货币型仅保留白名单
        money = df["fund_type"] == "货币型"
        filtered = df[~(money & ~df["symbol"].isin(MONEY_ETF_WHITELIST))]
        self.storage.insert_etf_basic(filtered)
        self.storage.log_download("fund_basic", "market=E", len(filtered))
        self._log(f"场内基金基础信息更新完成，入库 {len(filtered)} 条（货基只保留白名单）")

    def _download_one_day(self, trade_date: str):
        """下载单日 ETF 日线和复权因子，合并后写入"""
        year = int(trade_date[:4])

        # 检查是否已存在
        existing = self.storage.load_daily(year, self.category)
        if not existing.empty and trade_date in existing["trade_date"].values:
            self._log(f"{trade_date} 已存在，跳过")
            return

        self._log(f"下载 {trade_date} ETF 数据...")

        # 下载日线与复权因子
        df_daily = self.client.query("fund_daily", trade_date=trade_date)
        if df_daily.empty:
            self._log(f"{trade_date} 无 ETF 日线数据")
            self.storage.log_download("fund_daily", f"trade_date={trade_date}", 0, status="empty")
            return

        df_adj = self.client.query("fund_adj", trade_date=trade_date)
        if df_adj.empty:
            self._log(f"{trade_date} 无 ETF 复权因子数据")
            self.storage.log_download("fund_adj", f"trade_date={trade_date}", 0, status="empty")
            return

        # 合并并过滤货基
        df = self._merge_daily_adj(df_daily, df_adj)

        # 校验
        if not self._validate_bars(df):
            raise RuntimeError(f"{trade_date} ETF 数据校验失败")

        # 保存
        self.storage.save_daily(df, year, self.category)
        self.storage.log_download("fund_daily", f"trade_date={trade_date}", len(df))
        self._log(f"{trade_date} ETF 写入完成，共 {len(df)} 条")

    def _merge_daily_adj(self, df_daily: pd.DataFrame, df_adj: pd.DataFrame) -> pd.DataFrame:
        """合并日线与复权因子，按基础信息过滤货基"""
        df_daily = df_daily.rename(columns={"ts_code": "symbol", "vol": "volume"})
        df_adj = df_adj.rename(columns={"ts_code": "symbol", "adj_factor": "factor"})

        df = df_daily.merge(df_adj[["symbol", "trade_date", "factor"]], on=["symbol", "trade_date"], how="left")

        # 货基过滤：用完整类型映射（含未入库的货基），只保留白名单
        if not self._basic_full.empty:
            money = set(
                self._basic_full.loc[self._basic_full["fund_type"] == "货币型", "symbol"]
            ) - MONEY_ETF_WHITELIST
            df = df[~df["symbol"].isin(money)]

        # 选择字段与类型转换
        df = df[["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount", "factor"]]
        for col in ["open", "high", "low", "close", "volume", "amount", "factor"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        return df.reset_index(drop=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AlphaLab ETF 数据下载器")
    parser.add_argument("--build", action="store_true", help="构建历史数据")
    parser.add_argument("--update", action="store_true", help="增量更新")
    parser.add_argument("--start", type=str, default="20100101", help="开始日期")
    parser.add_argument("--end", type=str, help="结束日期")
    args = parser.parse_args()

    downloader = ETFDownloader()

    if args.build:
        downloader.build(args.start, args.end)
    elif args.update:
        downloader.update()
    else:
        parser.print_help()

"""数据构建统一入口

封装 Downloader、ETFDownloader、IndexWeightStore、PITDataDownloader、build_pit_events，
提供日线（个股/ETF）、指数成分股、PIT 财务数据构建的统一接口。

资产类型统一用 asset 参数区分，取值 "stock"（个股，默认）或 "etf"（场内基金，
货基只保留银华日利）。

使用示例:
    from alphalab.data import DataBuilderUtils

    builder = DataBuilderUtils()

    # 全量构建/增量更新（个股）
    builder.build("20100101")
    builder.update()

    # 全量构建/增量更新（ETF）
    builder.build("20100101", asset="etf")
    builder.update(asset="etf")

    # 一站式全量构建（日线 + 指数成分股 + PIT）
    builder.build_all("20100101")

    # 下载沪深300成分股
    builder.build_index_weight("000300.SH", [2023, 2024])
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

from alphalab.data.cb_downloader import CBDownloader
from alphalab.data.downloader import Downloader, LogFunc
from alphalab.data.etf_downloader import ETFDownloader
from alphalab.data.fund_downloader import FundDownloader
from alphalab.data.future_downloader import FutureDownloader
from alphalab.data.index_weight import IndexWeightStore
from alphalab.data.pit_financials import PITDataDownloader, PITStore, build_pit_events
from alphalab.data.schema import AssetType


class DataBuilderUtils:
    """数据构建统一入口"""

    def __init__(self, log: Optional[LogFunc] = None) -> None:
        self._downloaders = {
            "stock": Downloader(log=log),
            "etf": ETFDownloader(log=log),
            "fund": FundDownloader(log=log),
            "future": FutureDownloader(log=log),
            "cb": CBDownloader(log=log),
        }
        self.index_store = IndexWeightStore()
        self.pit_downloader = PITDataDownloader()

    def _downloader(self, asset: AssetType):
        """按资产类型取下载器"""
        try:
            return self._downloaders[asset]
        except KeyError:
            raise ValueError(f"未知资产类型: {asset}（可选 stock / etf / fund / future / cb）")

    # ------------------ 日线数据构建 ------------------

    def build(self, start_date: str, end_date: Optional[str] = None, asset: AssetType = "stock") -> None:
        """全量构建历史日线数据

        Args:
            start_date: 开始日期，如 20100101
            end_date: 结束日期，默认今天
            asset: "stock" 个股 / "etf" 场内基金（货基只保留银华日利）
        """
        self._downloader(asset).build(start_date, end_date)

    def update(self, asset: AssetType = "stock") -> None:
        """增量更新日线数据到今天"""
        self._downloader(asset).update()

    # ------------------ 指数成分股构建 ------------------

    def build_index_weight(self, index_code: str, years: Sequence[int]) -> None:
        """下载并保存指定指数在指定年份的成分股权重"""
        for year in years:
            df = self.index_store.download_year(index_code, year)
            if not df.empty:
                self.index_store.save(index_code, year, df)

    # ------------------ PIT 财务数据构建 ------------------

    def download_pit_year(self, year: int) -> None:
        """下载某一年 PIT 财务原始数据"""
        df = self.pit_downloader.download_year(year)
        if not df.empty:
            PITStore().save_raw(year, df)

    def build_pit_events(self, years: Optional[Sequence[int]] = None) -> None:
        """构建标准化 PIT 事件表"""
        build_pit_events(years)

    # ------------------ 全量构建 ------------------

    def build_all(
        self,
        start_date: str = "20100101",
        end_date: Optional[str] = None,
        pit_years: Optional[Sequence[int]] = None,
    ) -> None:
        """一站式全量构建：日线（个股+ETF）+ 指数成分股(默认) + PIT"""
        self.build(start_date, end_date)
        self.build(start_date, end_date, asset="etf")
        # 默认构建常见指数
        from alphalab.data.index_weight import DEFAULT_INDEX_CODES
        years = list(range(int(start_date[:4]), int((end_date or "20241231")[:4]) + 1))
        for index_code in DEFAULT_INDEX_CODES:
            self.build_index_weight(index_code, years)
        if pit_years:
            for year in pit_years:
                self.download_pit_year(year)
            self.build_pit_events(pit_years)


# 兼容旧脚本入口
def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="AlphaLab 数据构建统一入口")
    parser.add_argument("--build", action="store_true", help="全量构建日线数据")
    parser.add_argument("--update", action="store_true", help="增量更新日线数据")
    parser.add_argument("--build-pit", action="store_true", help="构建 PIT 事件表")
    parser.add_argument("--asset", choices=["stock", "etf"], default="stock", help="资产类型")
    parser.add_argument("--start", type=str, default="20100101", help="开始日期")
    parser.add_argument("--end", type=str, help="结束日期")
    args = parser.parse_args()

    builder = DataBuilderUtils()
    if args.build:
        builder.build(args.start, args.end, asset=args.asset)
    elif args.update:
        builder.update(asset=args.asset)
    elif args.build_pit:
        builder.build_pit_events()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

"""
数据接入与存储模块

提供 Tushare 数据下载、本地 Parquet/SQLite 存储的统一入口。

统一入口:
    - DataBuilderUtils: 数据构建统一入口 (alphalab.data.databuilder_utils)
    - DataQueryUtils: 数据查询统一入口 (alphalab.data.dataquery_utils)
"""

from .tushare_client import TushareClient
from .storage import Storage
from .downloader import BaseDownloader, Downloader
from .etf_downloader import ETFDownloader
from .fund_downloader import FundDownloader
from .future_downloader import FutureDownloader
from .cb_downloader import CBDownloader
from .schema import AssetType
from .databuilder_utils import DataBuilderUtils
from .dataquery_utils import DataQueryUtils

__all__ = [
    "TushareClient",
    "Storage",
    "BaseDownloader",
    "Downloader",
    "ETFDownloader",
    "FundDownloader",
    "FutureDownloader",
    "CBDownloader",
    "AssetType",
    "DataBuilderUtils",
    "DataQueryUtils",
]

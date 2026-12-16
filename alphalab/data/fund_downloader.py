"""
场外基金数据下载器

从 Tushare 下载场外基金净值序列，用于长期大类资产配置研究。
复用 BaseDownloader 主循环骨架（增量为按日全市场模式），
全量构建走独立的按标的循环（fund_nav 支持单只全历史一次拉取，更快）。

数据来源:
    - fund_basic (market='O'): 场外基金基础信息（分页翻取，共约 3 万只）
    - fund_nav: 基金净值（按 ts_code 单只全历史，或按 nav_date 全市场单日）

池过滤规则（面向大类资产配置，集中在 _filter_pool）:
    - 股票/混合: 仅指数型（被动指数/增强指数），剔除主动管理
    - 债券: 仅主动型，剔除短债/同业存单/短持有期等现金管理类
    - 债券指数型: 剔除（用户指定）
    - 货币/短期理财: 剔除
    - 份额: 同基金多份额只留 A；无 A 份额时保留唯一份额（E/I/H 等不误杀）
"""

import re
from typing import Optional

import pandas as pd

from alphalab.data.downloader import BaseDownloader, LogFunc
from alphalab.data.storage import Storage
from alphalab.data.tushare_client import TushareClient

# 短债/现金管理类关键词（名称匹配即剔除）
_SHORT_DEBT_PAT = re.compile(r"同业存单|短债|中短债|短期理财|超短|7天|30天|60天|90天持有")

# 货币份额后缀（如 -A-CNY / -A-USD-现汇 / -C类）
_CURRENCY_SUFFIX_PAT = re.compile(r"-(USD|CNY)-?(现汇|现钞)?$")


def _filter_pool(basic: pd.DataFrame) -> pd.DataFrame:
    """
    场外基金池硬规则过滤（大类资产配置口径）

    Args:
        basic: fund_basic(market='O') 原始表，含 ts_code/name/fund_type/invest_type/status
    Returns:
        过滤后的池（symbol 唯一）
    """
    df = basic.copy()
    df = df[df["symbol"].astype(str).str.endswith(".OF")]

    # 仅存续
    df = df[df["status"] == "L"]

    # 剔除美元计价份额（净值币种为 USD，与人民币净值不可比；QDII 一般有 CNY 份额可选）
    df = df[~df["name"].astype(str).str.contains(r"-USD")]

    # 剔除短债/现金管理类
    df = df[~df["name"].astype(str).str.contains(_SHORT_DEBT_PAT)]

    # 剔除货币与短期理财类型
    df = df[~df["fund_type"].isin(["货币型", "短期理财债券型"])]

    is_index = df["invest_type"].isin(["被动指数型", "增强指数型"])
    is_bond = df["fund_type"] == "债券型"

    # 债券: 只要主动型（剔除全部指数型债券）
    bond_active = is_bond & ~is_index

    # 股票/混合/其他: 只要指数型
    equity_index = ~is_bond & is_index

    df = df[bond_active | equity_index]

    # 份额去重: 剥离币种与份额后缀得到基名，同基名多份额时优先 A
    def _base_name(name: str) -> str:
        s = re.sub(r"-(USD|CNY)-?(现汇|现钞)?$", "", name)
        s = re.sub(r"-[A-Z](类)?$", "", s)
        return s

    def _share_class(name: str) -> str:
        """提取份额字母（剥离币种后缀后），无份额返回空"""
        s = re.sub(r"-(USD|CNY)-?(现汇|现钞)?$", "", name)
        m = re.search(r"-([A-Z])(类)?$", s)
        return m.group(1) if m else ""

    names = df["name"].astype(str)
    df = df.assign(
        _base_name=names.map(_base_name),
        _share=names.map(_share_class),
    )
    # C 类剔除（剥离币种后判定，如 -C-CNY）
    df = df[df["_share"] != "C"]
    # 优先级: A > 无份额 > 其他字母；同优先级取首个
    df = df.assign(_prio=df["_share"].map({"A": 0, "": 1}).fillna(2))
    df = df.sort_values(["_base_name", "_prio"])
    df = df.drop_duplicates(subset=["_base_name"], keep="first")
    return df.drop(columns=["_base_name", "_share", "_prio"]).reset_index(drop=True)


class FundDownloader(BaseDownloader):
    """场外基金净值下载器"""

    category = "fund_nav"

    def __init__(
        self,
        client: Optional[TushareClient] = None,
        storage: Optional[Storage] = None,
        log: Optional[LogFunc] = None,
    ):
        super().__init__(client, storage, log)
        # 池内 symbol 集合，_refresh_basic 后填充；增量按日拉全市场后取交集
        self._pool_symbols: set = set()

    def _refresh_basic(self):
        """分页下载场外基金基础信息，过滤后入库 fund_basic 表"""
        self._log("更新场外基金基础信息...")
        parts = []
        for offset in (0, 15000, 30000):
            df = self.client.query(
                "fund_basic",
                market="O",
                offset=offset,
                limit=15000,
                fields="ts_code,name,management,fund_type,invest_type,benchmark,status",
            )
            if df.empty:
                break
            parts.append(df)
        if not parts:
            raise RuntimeError("无法获取场外基金基础信息")
        raw = pd.concat(parts, ignore_index=True).drop_duplicates("ts_code")
        raw = raw.rename(columns={"ts_code": "symbol"})

        pool = _filter_pool(raw)
        # 入库字段对齐（缺列补空）
        for col in ("management", "invest_type", "benchmark", "status"):
            if col not in pool.columns:
                pool[col] = None
        self.storage.insert_fund_basic(
            pool[["symbol", "name", "management", "fund_type", "invest_type", "benchmark", "status"]]
        )
        self.storage.log_download("fund_basic", "market=O", len(pool))
        self._pool_symbols = set(pool["symbol"])
        self._log(f"场外基金基础信息更新完成，入库 {len(pool)} 只（配置池口径）")

    # ------------------ 全量构建: 按标的循环 ------------------

    def build(self, start_date: str, end_date: Optional[str] = None):
        """全量构建: 逐只拉取池内基金全历史净值

        覆盖 BaseDownloader.build 的按日循环——fund_nav 单次可返回
        单只基金全历史（上限 2 万行 > 任何一只基金），逐只更快。
        """
        from datetime import datetime

        if end_date is None:
            end_date = datetime.now().strftime("%Y%m%d")

        self._refresh_trade_cal(start_date, end_date)
        self._refresh_basic()
        if not self._pool_symbols:
            self._log("场外基金池为空，跳过")
            return

        symbols = sorted(self._pool_symbols)
        self._log(f"共 {len(symbols)} 只场外基金需要下载净值")

        n_done = 0
        for symbol in symbols:
            try:
                self._download_one_symbol(symbol, start_date)
            except Exception as e:  # noqa: BLE001
                self._log(f"{symbol} 下载失败: {e}")
            n_done += 1
            if n_done % 200 == 0:
                self._log(f"进度 {n_done}/{len(symbols)}")

        self._log(f"[{self.category}] 历史数据构建完成，共 {n_done} 只")

    def _download_one_symbol(self, symbol: str, start_date: str):
        """拉取单只基金全历史净值并写入年度 Parquet"""
        df = self.client.query(
            "fund_nav",
            ts_code=symbol,
            start_date=start_date,
            fields="ts_code,nav_date,unit_nav,ann_nav,adj_nav",
        )
        if df.empty:
            self.storage.log_download("fund_nav", f"ts_code={symbol}", 0, status="empty")
            return

        df = self._standardize(df)

        # 按年份分桶写入
        df["_year"] = df["trade_date"].str[:4]
        for year, g in df.groupby("_year"):
            self.storage.save_daily(g.drop(columns=["_year"]), int(year), category=self.category)
        self.storage.log_download("fund_nav", f"ts_code={symbol}", len(df))

    # ------------------ 增量更新: 按日全市场 ------------------

    def _download_one_day(self, trade_date: str):
        """下载单日全市场净值，过滤池内 symbol 后写入"""
        year = int(trade_date[:4])

        existing = self.storage.load_daily(year, self.category)
        if not existing.empty and trade_date in existing["trade_date"].values:
            self._log(f"{trade_date} 已存在，跳过")
            return

        df = self.client.query(
            "fund_nav",
            nav_date=trade_date,
            fields="ts_code,nav_date,unit_nav,ann_nav,adj_nav",
        )
        if df.empty:
            self._log(f"{trade_date} 无净值数据")
            self.storage.log_download("fund_nav", f"nav_date={trade_date}", 0, status="empty")
            return

        df = self._standardize(df)
        # 只留池内 symbol（全市场返回含场内代码，池集合天然过滤）
        if self._pool_symbols:
            df = df[df["symbol"].isin(self._pool_symbols)]

        if df.empty:
            self._log(f"{trade_date} 池内无净值数据")
            return

        if not self._validate_nav(df):
            raise RuntimeError(f"{trade_date} 场外基金净值校验失败")

        self.storage.save_daily(df, year, category=self.category)
        self.storage.log_download("fund_nav", f"nav_date={trade_date}", len(df))
        self._log(f"{trade_date} 场外基金净值写入完成，共 {len(df)} 条")

    def _standardize(self, df: pd.DataFrame) -> pd.DataFrame:
        """字段标准化: ts_code→symbol, nav_date→trade_date, 数值化（缺列补空）"""
        df = df.rename(columns={"ts_code": "symbol", "nav_date": "trade_date"})
        for col in ("unit_nav", "ann_nav", "adj_nav"):
            if col not in df.columns:
                df[col] = None
        df = df[["symbol", "trade_date", "unit_nav", "ann_nav", "adj_nav"]]
        for col in ("unit_nav", "ann_nav", "adj_nav"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["trade_date"] = df["trade_date"].astype(str)
        return df

    def _validate_nav(self, df: pd.DataFrame) -> bool:
        """净值校验: 主键唯一、复权净值为正"""
        if df.empty:
            return False
        if df.duplicated(["symbol", "trade_date"]).any():
            self._log("主键 (symbol, trade_date) 不唯一")
            return False
        if (df["adj_nav"] <= 0).any():
            self._log("adj_nav 存在非正值")
            return False
        return True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AlphaLab 场外基金数据下载器")
    parser.add_argument("--build", action="store_true", help="全量构建净值数据")
    parser.add_argument("--update", action="store_true", help="增量更新净值数据")
    parser.add_argument("--start", type=str, default="20100101", help="开始日期")
    parser.add_argument("--end", type=str, help="结束日期")
    args = parser.parse_args()

    downloader = FundDownloader()

    if args.build:
        downloader.build(args.start, args.end)
    elif args.update:
        downloader.update()
    else:
        parser.print_help()

"""
数据表结构定义

定义 AlphaLab 中使用的核心数据表结构，用于统一数据契约。
"""

from typing import Literal

# 资产类型: "stock" 个股 / "etf" 场内基金 / "fund" 场外基金 / "future" 期货 / "cb" 可转债
AssetType = Literal["stock", "etf", "fund", "future", "cb"]

# 日线行情表字段（含估值指标）
DAILY_COLUMNS = [
    "symbol",
    "trade_date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "factor",
    # 估值指标
    "turnover_rate",
    "turnover_rate_f",
    "volume_ratio",
    "pe",
    "pe_ttm",
    "pb",
    "ps",
    "ps_ttm",
    "dv_ratio",
    "dv_ttm",
    "total_share",
    "float_share",
    "free_share",
    "total_mv",
    "circ_mv",
    "limit_status",
]

# ETF 日线行情表字段（fund_daily + fund_adj 合并后）
ETF_DAILY_COLUMNS = [
    "symbol",
    "trade_date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "factor",
]

# 场外基金净值表字段（fund_nav）
FUND_NAV_COLUMNS = [
    "symbol",
    "trade_date",
    "unit_nav",
    "ann_nav",
    "adj_nav",
]

# 期货合约日线表字段（fut_daily，含结算价与持仓量）
FUT_DAILY_COLUMNS = [
    "symbol",        # 合约代码，如 CU2612.SHF；主连如 CU.SHF
    "trade_date",
    "open",
    "high",
    "low",
    "close",
    "settle",        # 结算价（CTA 回测的正确价格基准）
    "volume",
    "amount",
    "oi",            # 持仓量
]

# 期货主力映射表字段（fut_mapping）
FUT_MAPPING_COLUMNS = [
    "ts_code",           # 品种主连代码，如 CU.SHF
    "trade_date",
    "mapping_ts_code",   # 当日主力合约，如 CU2402.SHF
]

# 主连复权序列字段（本地拼接，含换月位移因子）
FUT_MAIN_COLUMNS = [
    "symbol",        # 品种主连代码，如 CU.SHF
    "trade_date",
    "open",
    "high",
    "low",
    "close",
    "settle",
    "volume",
    "amount",
    "oi",
    "adj_factor",    # 换月位移累计因子（后复权: 价格×factor 消除换月跳空）
]

# 可转债日线表字段（cb_daily）
CB_DAILY_COLUMNS = [
    "symbol",
    "trade_date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
]

# 可转债转股价与转股进度表字段（cb_share，按 end_date 发布的不规律记录）
CB_SHARE_COLUMNS = [
    "symbol",
    "end_date",           # 发布日期（转股价历史对齐基准）
    "convert_price",      # 转股价（分红/下修后变化）
    "convert_ratio",      # 转股比例
    "convert_vol",        # 转股数量
    "acc_convert_vol",    # 累计转股数量
]

# SQLite 元数据表建表语句
SQLITE_SCHEMA = {
    "trade_cal": """
        CREATE TABLE IF NOT EXISTS trade_cal (
            trade_date TEXT PRIMARY KEY,
            is_open INTEGER NOT NULL
        )
    """,
    "stock_basic": """
        CREATE TABLE IF NOT EXISTS stock_basic (
            symbol TEXT PRIMARY KEY,
            name TEXT,
            list_date TEXT,
            delist_date TEXT,
            industry TEXT,
            exchange TEXT
        )
    """,
    "etf_basic": """
        CREATE TABLE IF NOT EXISTS etf_basic (
            symbol TEXT PRIMARY KEY,
            name TEXT,
            fund_type TEXT,
            list_date TEXT,
            delist_date TEXT,
            market TEXT
        )
    """,
    "fund_basic": """
        CREATE TABLE IF NOT EXISTS fund_basic (
            symbol TEXT PRIMARY KEY,
            name TEXT,
            management TEXT,
            fund_type TEXT,
            invest_type TEXT,
            benchmark TEXT,
            status TEXT
        )
    """,
    "fut_basic": """
        CREATE TABLE IF NOT EXISTS fut_basic (
            symbol TEXT PRIMARY KEY,
            name TEXT,
            list_date TEXT,
            delist_date TEXT,
            exchange TEXT
        )
    """,
    "cb_basic": """
        CREATE TABLE IF NOT EXISTS cb_basic (
            symbol TEXT PRIMARY KEY,
            bond_short_name TEXT,
            stk_code TEXT,
            list_date TEXT,
            delist_date TEXT,
            conv_price REAL,
            first_conv_price REAL,
            conv_start_date TEXT,
            conv_end_date TEXT,
            coupon_rate REAL,
            issue_size REAL,
            maturity_date TEXT,
            exchange TEXT
        )
    """,
    "download_log": """
        CREATE TABLE IF NOT EXISTS download_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            api_name TEXT NOT NULL,
            params TEXT,
            record_count INTEGER,
            status TEXT DEFAULT 'pending',
            error TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """,
}

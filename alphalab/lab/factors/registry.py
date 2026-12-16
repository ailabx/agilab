"""
因子配置管理

提供字段池和因子定义的集中管理。
字段 (fields) 来自 daily_bars，可直接用于表达式。
因子 (factors) 由表达式计算得到，需要预计算后存入 Parquet。
"""

from pathlib import Path
from typing import Any, Dict, List

try:
    import yaml
except ImportError:
    yaml = None


# 内置基础字段（来自 daily_bars）
BUILTIN_FIELDS: List[Dict[str, Any]] = [
    {"name": "open", "display_name": "开盘价", "group": "行情"},
    {"name": "high", "display_name": "最高价", "group": "行情"},
    {"name": "low", "display_name": "最低价", "group": "行情"},
    {"name": "close", "display_name": "收盘价", "group": "行情"},
    {"name": "volume", "display_name": "成交量", "group": "行情"},
    {"name": "amount", "display_name": "成交额", "group": "行情"},
    {"name": "turnover_rate", "display_name": "换手率", "group": "行情"},
    {"name": "turnover_rate_f", "display_name": "自由流通股换手率", "group": "行情"},
    {"name": "volume_ratio", "display_name": "量比", "group": "行情"},
    {"name": "pe", "display_name": "市盈率", "group": "估值"},
    {"name": "pe_ttm", "display_name": "滚动市盈率", "group": "估值"},
    {"name": "pb", "display_name": "市净率", "group": "估值"},
    {"name": "ps", "display_name": "市销率", "group": "估值"},
    {"name": "ps_ttm", "display_name": "滚动市销率", "group": "估值"},
    {"name": "dv_ratio", "display_name": "股息率", "group": "估值"},
    {"name": "dv_ttm", "display_name": "滚动股息率", "group": "估值"},
    {"name": "total_share", "display_name": "总股本", "group": "股本"},
    {"name": "float_share", "display_name": "流通股本", "group": "股本"},
    {"name": "free_share", "display_name": "自由流通股本", "group": "股本"},
    {"name": "total_mv", "display_name": "总市值", "group": "估值"},
    {"name": "circ_mv", "display_name": "流通市值", "group": "估值"},
    {"name": "limit_status", "display_name": "涨跌停状态", "group": "行情"},
    # 财务指标
    {"name": "roe", "display_name": "净资产收益率", "group": "财务"},
    {"name": "roe_yoy", "display_name": "ROE同比", "group": "财务"},
    {"name": "eps", "display_name": "每股收益", "group": "财务"},
    {"name": "bps", "display_name": "每股净资产", "group": "财务"},
    {"name": "netprofit_yoy", "display_name": "净利润同比增长率", "group": "财务"},
    {"name": "revenue_yoy", "display_name": "营业收入同比增长率", "group": "财务"},
    {"name": "profit_dedt_yoy", "display_name": "扣非净利润同比增长率", "group": "财务"},
    {"name": "op_yoy", "display_name": "营业利润同比增长率", "group": "财务"},
    {"name": "grossprofit", "display_name": "毛利", "group": "财务"},
    {"name": "debt_to_assets", "display_name": "资产负债率", "group": "财务"},
]


# 内置衍生因子
BUILTIN_FACTORS: List[Dict[str, Any]] = [
    # 均线
    {"name": "ma_5", "display_name": "5日均线", "group": "技术", "expr": "ts_mean(close, 5)"},
    {"name": "ma_10", "display_name": "10日均线", "group": "技术", "expr": "ts_mean(close, 10)"},
    {"name": "ma_20", "display_name": "20日均线", "group": "技术", "expr": "ts_mean(close, 20)"},
    {"name": "ma_60", "display_name": "60日均线", "group": "技术", "expr": "ts_mean(close, 60)"},
    # 收益/反转
    {"name": "ret_1", "display_name": "1日收益率", "group": "技术", "expr": "ts_return(close, 1)"},
    {"name": "ret_5", "display_name": "5日收益率", "group": "技术", "expr": "ts_return(close, 5)"},
    {"name": "ret_20", "display_name": "20日收益率", "group": "技术", "expr": "ts_return(close, 20)"},
    {"name": "rev_5", "display_name": "5日反转", "group": "技术", "expr": "-ts_return(close, 5)"},
    {"name": "rev_20", "display_name": "20日反转", "group": "技术", "expr": "-ts_return(close, 20)"},
    # 波动率
    {"name": "volatility_20", "display_name": "20日波动率", "group": "技术", "expr": "ts_std(ts_return(close, 1), 20)"},
    {"name": "atr_14", "display_name": "14日ATR", "group": "技术", "expr": "ts_atr(high, low, close, 14)"},
    # RSI
    {"name": "rsi_14", "display_name": "RSI14", "group": "技术", "expr": "ts_rsi(close, 14)"},
    # 成交量
    {"name": "turnover_ma_5", "display_name": "5日平均换手率", "group": "技术", "expr": "ts_mean(turnover_rate, 5)"},
    {"name": "turnover_ma_20", "display_name": "20日平均换手率", "group": "技术", "expr": "ts_mean(turnover_rate, 20)"},
    {"name": "volume_ma_20", "display_name": "20日平均成交量", "group": "技术", "expr": "ts_mean(volume, 20)"},
    # 估值排名
    {"name": "pe_ttm_rank", "display_name": "PE_TTM排名", "group": "排名", "expr": "cs_rank(pe_ttm)"},
    {"name": "pb_rank", "display_name": "PB排名", "group": "排名", "expr": "cs_rank(pb)"},
    {"name": "total_mv_rank", "display_name": "总市值排名", "group": "排名", "expr": "cs_rank(total_mv)"},
]


def get_builtin_fields() -> List[Dict[str, Any]]:
    """返回内置基础字段定义"""
    return [f.copy() for f in BUILTIN_FIELDS]


def get_builtin_factors() -> List[Dict[str, Any]]:
    """返回内置衍生因子定义"""
    return [f.copy() for f in BUILTIN_FACTORS]


def get_field_names() -> List[str]:
    """返回所有基础字段名"""
    return [f["name"] for f in BUILTIN_FIELDS]


def get_factor_names() -> List[str]:
    """返回所有内置因子名"""
    return [f["name"] for f in BUILTIN_FACTORS]


def load_user_factors(path: str) -> List[Dict[str, Any]]:
    """
    从 YAML 文件加载用户自定义因子

    Args:
        path: YAML 文件路径

    Returns:
        因子定义列表
    """
    if yaml is None:
        raise ImportError("请先安装 PyYAML: pip install pyyaml")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("factors", [])


if __name__ == "__main__":
    print("内置字段数:", len(BUILTIN_FIELDS))
    print("内置因子数:", len(BUILTIN_FACTORS))
    print("字段:", get_field_names())
    print("因子:", get_factor_names())

"""策略配置解析"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import tomllib  # Python 3.11+
except ImportError:
    tomllib = None  # type: ignore

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore


@dataclass
class UniverseConfig:
    """股票池配置"""

    index_code: Optional[str] = None  # e.g., "000300.SH"
    symbols: List[str] = field(default_factory=list)
    all_stocks: bool = False
    exclude_st: bool = True
    min_price: float = 1.0


@dataclass
class SignalConfig:
    """信号配置"""

    type: str = "quantile"  # top_n / quantile / threshold / zscore
    factor: Optional[str] = None  # 单因子名
    expression: Optional[str] = None  # 多因子表达式，如 "ts_zscore(close, 20)"
    direction: str = "long"  # long / short / long_short
    top_n: int = 50
    quantile: float = 0.2  # 选前 20%
    threshold: float = 0.0
    group_neutral: Optional[str] = None  # 行业中性等，暂预留


@dataclass
class WeightConfig:
    """权重配置"""

    method: str = "equal"  # equal / factor / market_cap / risk_parity / target_vol
    factor: Optional[str] = None  # factor 加权时使用的因子
    target_vol: Optional[float] = None
    max_weight: Optional[float] = None
    min_weight: Optional[float] = None


@dataclass
class RebalanceConfig:
    """调仓配置"""

    frequency: str = "daily"  # daily / weekly / monthly
    day_of_week: Optional[str] = None  # Mon/Tue/...
    day_of_month: int = 1
    time: str = "close"  # open / close


@dataclass
class RiskConfig:
    """风控配置"""

    max_positions: Optional[int] = None
    max_turnover: Optional[float] = None  # 单日最大换手率
    stop_loss: Optional[float] = None  # 止损比例
    max_drawdown: Optional[float] = None  # 最大回撤
    industry_neutral: bool = False


@dataclass
class BacktestConfig:
    """回测参数"""

    start_date: str = "20220101"
    end_date: str = "20241231"
    initial_cash: float = 1_000_000.0
    commission: float = 0.001  # 手续费
    slippage: float = 0.001  # 滑点
    benchmark: Optional[str] = None  # 基准代码，如 "000300.SH"


@dataclass
class StrategyConfig:
    """策略总配置"""

    name: str = "未命名策略"
    description: str = ""
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
    weight: WeightConfig = field(default_factory=WeightConfig)
    rebalance: RebalanceConfig = field(default_factory=RebalanceConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    extra: Dict[str, Any] = field(default_factory=dict)


def load_strategy_config(path: str | Path) -> StrategyConfig:
    """加载 TOML/YAML/JSON 策略配置"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"策略文件不存在: {path}")

    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix in (".toml",):
        if tomllib is None:
            raise ImportError("Python<3.11 不支持 tomllib，请使用 yaml/json")
        data = tomllib.loads(text)
    elif suffix in (".yaml", ".yml"):
        if yaml is None:
            raise ImportError("请先安装 PyYAML")
        data = yaml.safe_load(text)
    elif suffix == ".json":
        import json as _json
        data = _json.loads(text)
    else:
        # 默认按 TOML 处理
        if tomllib is None:
            raise ImportError("Python<3.11 不支持 tomllib，请使用 yaml/json")
        data = tomllib.loads(text)

    return StrategyConfig(
        name=data.get("name", "未命名策略"),
        description=data.get("description", ""),
        universe=UniverseConfig(**data.get("universe", {})),
        signal=SignalConfig(**data.get("signal", {})),
        weight=WeightConfig(**data.get("weight", {})),
        rebalance=RebalanceConfig(**data.get("rebalance", {})),
        risk=RiskConfig(**data.get("risk", {})),
        backtest=BacktestConfig(**data.get("backtest", {})),
        extra=data.get("extra", {}),
    )


def to_toml(config: StrategyConfig) -> str:
    """将策略配置导出为 TOML 字符串（简化版）"""
    lines = [f"name = {config.name!r}", f"description = {config.description!r}", ""]

    lines.append("[universe]")
    for k, v in config.universe.__dict__.items():
        if v is not None:
            lines.append(f"{k} = {v!r}")
    lines.append("")

    lines.append("[signal]")
    for k, v in config.signal.__dict__.items():
        if v is not None:
            lines.append(f"{k} = {v!r}")
    lines.append("")

    lines.append("[weight]")
    for k, v in config.weight.__dict__.items():
        if v is not None:
            lines.append(f"{k} = {v!r}")
    lines.append("")

    lines.append("[rebalance]")
    for k, v in config.rebalance.__dict__.items():
        if v is not None:
            lines.append(f"{k} = {v!r}")
    lines.append("")

    lines.append("[risk]")
    for k, v in config.risk.__dict__.items():
        if v is not None:
            lines.append(f"{k} = {v!r}")
    lines.append("")

    lines.append("[backtest]")
    for k, v in config.backtest.__dict__.items():
        if v is not None:
            lines.append(f"{k} = {v!r}")

    return "\n".join(lines)

"""
策略配置与策略基类
"""

from dataclasses import dataclass, field
from datetime import datetime

from alphalab.backtest.utils import BarData


try:
    from loguru import logger as _logger
except ImportError:
    import logging

    _logger = logging.getLogger(__name__)


@dataclass
class StrategyConfig:
    id: str = "strategy_id"
    name: str = "strategy_name"
    description: str = "strategy_description"
    symbols: list = field(default_factory=list)
    start_date: str = "20200101"
    end_date: str = ""
    benchmark: str = "510300.SH"

    buy_rules: list = field(default_factory=list)
    sell_rules: list = field(default_factory=list)
    buy_at_least_count: int = 1
    sell_at_least_count: int = 1

    order_by: str = ""
    order_by_topk: int = 1
    order_by_topk_buffer: int = 1
    order_by_topk_strict: bool = True

    order_by_signal = None
    filter_signal = None

    factors: list = field(default_factory=list)
    filters: list = field(default_factory=list)
    optimize_params: list = field(default_factory=list)

    period: str = "RunDaily"
    weight: str = "WeightEqually"
    weight_params: dict = field(default_factory=dict)

    capital: float = 1000000.0
    commission: float = 0.0001

    optimize_target: str = ""

    is_combined: bool = False
    strategies: list = field(default_factory=list)

    _BUILTIN_ATTRS = {
        "id", "name", "description", "symbols", "start_date", "end_date",
        "benchmark", "order_by", "order_by_topk", "order_by_topk_buffer",
        "order_by_topk_strict", "period", "weight", "weight_params",
        "buy_rules", "sell_rules", "buy_at_least_count", "sell_at_least_count",
        "capital", "commission", "optimize_target", "optimize_params",
        "is_combined", "strategies",
    }

    def __post_init__(self):
        if not self.end_date:
            self.end_date = datetime.now().strftime("%Y%m%d")

    def add_parameter(self, name: str, value):
        if name in self._BUILTIN_ATTRS:
            raise ValueError(f"优化参数名 '{name}' 与 StrategyConfig 内置属性重名")
        self.__dict__[name] = value

    def _get_param_values(self) -> dict:
        vals = {}
        for p in self.optimize_params:
            name = p["name"]
            vals[name] = getattr(self, name, p.get("default"))
        return vals

    def resolve_exprs(self):
        pass

    def to_dict(self) -> dict:
        return {k: v for k, v in vars(self).items() if v is not None}


class StrategyBase:
    def __init__(self, config: StrategyConfig, engine):
        self.config = config
        self.engine = engine
        self.temp = {}

    def write_log(self, msg: str):
        _logger.info(msg)

    def on_bar(self, dt: str, bars: dict[str, BarData]):
        pass

    def order_target_percent(self, symbol: str, percent: float, price: float):
        self.engine.portfolio_account.order_target_percent(symbol, percent, price)


class StrategyAlgo(StrategyBase):
    def __init__(self, config: StrategyConfig, engine):
        super().__init__(config, engine)
        self.algos = []
        self._parse_algos()

    def _parse_algos(self):
        import importlib
        from alphalab.backtest.algos import SelectAll, SelectWhere, SelectTopK, Rebalance

        algos_module = importlib.import_module("alphalab.backtest.algos")
        if self.config.period == "RunEveryNdays":
            n_days = getattr(self.config, "n_days", 5)
            self.algos.append(algos_module.RunEveryNdays(n=n_days))
        else:
            self.algos.append(getattr(algos_module, self.config.period)())

        if self.config.filter_signal is not None:
            self.algos.append(SelectWhere(signal=self.config.filter_signal))
        else:
            self.algos.append(SelectAll())

        if self.config.order_by_signal is not None:
            self.algos.append(
                SelectTopK(
                    signal=self.config.order_by_signal,
                    K=self.config.order_by_topk,
                    X=getattr(self.config, "order_by_topk_buffer", 1),
                    strict=getattr(self.config, "order_by_topk_strict", True),
                )
            )

        weight_params = getattr(self.config, "weight_params", {}) or {}
        self.algos.append(getattr(algos_module, self.config.weight)(**weight_params))
        self.algos.append(Rebalance())

    def on_bar(self, dt: str, bars: dict[str, BarData]):
        self.temp = {}
        self.current_dt = dt
        for algo in self.algos:
            if algo(self, bars) is False:
                return

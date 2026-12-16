"""
AlphaMiner 自进化因子挖掘 - 配置模块

按 horizon 和 pool 组合配置进化参数。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------

ALPHA_MINER_DIR = Path.home() / ".agilab" / "alphaminer"
ALPHA_MINER_DIR.mkdir(parents=True, exist_ok=True)

# 种群持久化目录
POPULATION_DIR = ALPHA_MINER_DIR / "population"
POPULATION_DIR.mkdir(parents=True, exist_ok=True)

# 进化日志
EVOLUTION_LOG_PATH = ALPHA_MINER_DIR / "evolution_log.jsonl"

# Checkpoint 目录
CHECKPOINT_DIR = ALPHA_MINER_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 默认字段和算子（与 ExpressionEngine 对齐）
# ---------------------------------------------------------------------------

DEFAULT_FIELDS: List[str] = [
    # 行情
    "open", "high", "low", "close", "volume", "amount",
    # 量价衍生
    "turnover_rate", "turnover_rate_f", "volume_ratio",
    # 估值
    "pe", "pe_ttm", "pb", "ps", "ps_ttm", "dv_ratio", "dv_ttm",
    # 市值
    "total_share", "float_share", "free_share", "total_mv", "circ_mv",
    # 涨跌停
    "limit_status",
    # PIT 财务
    "roe", "roe_yoy", "eps", "bps", "netprofit_yoy", "revenue_yoy",
    "profit_dedt_yoy", "op_yoy", "grossprofit", "debt_to_assets",
]

DEFAULT_OPERATORS: List[Dict[str, str]] = [
    # 时序
    {"name": "ts_mean", "desc": "ts_mean(field, window)"},
    {"name": "ts_std", "desc": "ts_std(field, window)"},
    {"name": "ts_max", "desc": "ts_max(field, window)"},
    {"name": "ts_min", "desc": "ts_min(field, window)"},
    {"name": "ts_sum", "desc": "ts_sum(field, window)"},
    {"name": "ts_return", "desc": "ts_return(field, window)"},
    {"name": "ts_delay", "desc": "ts_delay(field, n)"},
    {"name": "ts_delta", "desc": "ts_delta(field, n)"},
    {"name": "ts_corr", "desc": "ts_corr(a, b, window)"},
    {"name": "ts_cov", "desc": "ts_cov(a, b, window)"},
    {"name": "ts_rank", "desc": "ts_rank(field, window)"},
    {"name": "ts_zscore", "desc": "ts_zscore(field, window)"},
    {"name": "ts_rsi", "desc": "ts_rsi(field, window)"},
    {"name": "ts_atr", "desc": "ts_atr(high, low, close, window)"},
    {"name": "ts_argmax", "desc": "ts_argmax(field, window)"},
    {"name": "ts_argmin", "desc": "ts_argmin(field, window)"},
    {"name": "ts_skew", "desc": "ts_skew(field, window)"},
    {"name": "ts_kurt", "desc": "ts_kurt(field, window)"},
    {"name": "ts_ema", "desc": "ts_ema(field, window)"},
    {"name": "ts_wma", "desc": "ts_wma(field, window)"},
    {"name": "ts_decay_linear", "desc": "ts_decay_linear(field, window)"},
    {"name": "ts_slope", "desc": "ts_slope(field, window)"},
    {"name": "ts_resi", "desc": "ts_resi(field, window)"},
    {"name": "ts_max_drawdown", "desc": "ts_max_drawdown(field, window)"},
    # 截面
    {"name": "cs_rank", "desc": "cs_rank(field)"},
    {"name": "cs_zscore", "desc": "cs_zscore(field)"},
    {"name": "cs_demean", "desc": "cs_demean(field)"},
    {"name": "cs_scale", "desc": "cs_scale(field)"},
    # 数学
    {"name": "abs", "desc": "abs(x)"},
    {"name": "log", "desc": "log(x)  x>0"},
    {"name": "sign", "desc": "sign(x)"},
    {"name": "sqrt", "desc": "sqrt(x)"},
    {"name": "power", "desc": "power(x, n)"},
    {"name": "signedpower", "desc": "signedpower(x, n)"},
    {"name": "clip", "desc": "clip(x, lower, upper)"},
    # 技术指标
    {"name": "macd", "desc": "macd(close, short, long, signal)"},
    {"name": "boll_upper", "desc": "boll_upper(close, window, width)"},
    {"name": "boll_lower", "desc": "boll_lower(close, window, width)"},
    {"name": "wr", "desc": "wr(close, window)"},
    {"name": "cci", "desc": "cci(close, window)"},
    {"name": "obv", "desc": "obv(close, volume)"},
]

# 结构变异用的窗口候选
STRUCTURAL_WINDOWS = [3, 5, 10, 15, 20, 30, 40, 60]

# 结构变异用的字段替换映射
STRUCTURAL_FIELD_SWAPS = {
    "close": ["vwap", "amount"],
    "volume": ["amount", "turnover_rate"],
    "open": ["close", "vwap"],
}

# 结构变异用的算子替换映射
STRUCTURAL_OP_SWAPS = {
    "ts_mean": ["ts_ema", "ts_wma", "ts_decay_linear"],
    "ts_std": ["ts_var", "ts_mad"],
    "ts_return": ["ts_delta", "ts_zscore"],
    "ts_rank": ["ts_zscore"],
    "cs_rank": ["cs_zscore", "cs_scale"],
    "cs_zscore": ["cs_rank", "cs_demean"],
}

# LLM 默认模型
DEFAULT_LLM_MODEL = "glm-5.2"

# 评分归一化锚点：各分量先归一到 [0,1] 再加权，避免量纲失衡
# （tradability ~1.2 量级 vs ortho_ic ~0.05 量级，不归一会碾压核心指标）
NORM_ORTHO_IC = 0.05        # 独立 IC 达到 0.05 视为该分量满分
NORM_ORTHO_ICIR = 0.5       # 独立 ICIR 达到 0.5 视为满分
NORM_TRADABILITY = 0.5      # 多空年化净成本达 50% 视为满分


# ---------------------------------------------------------------------------
# Fitness 权重配置（按 horizon 分档）
# ---------------------------------------------------------------------------

@dataclass
class FitnessWeights:
    """多目标适应度权重（v2：以正交化独立 IC 为核心）

    核心思想：
    - ortho_ic:      正交化后的独立 IC，衡量因子对组合的增量信息（核心）
    - tradability:   多空年化 - 换手成本，可交易性代理（不用真回测）
    - ortho_icir:    正交化后的独立 ICIR，稳定性
    - novelty:       1 - max_corr，低相关奖励
    - monotonicity:  分层单调性
    """
    ortho_ic: float = 0.40
    tradability: float = 0.20
    ortho_icir: float = 0.15
    novelty: float = 0.15
    monotonicity: float = 0.10

    @staticmethod
    def for_horizon(horizon: int) -> "FitnessWeights":
        """按 horizon 调整权重"""
        if horizon <= 5:
            # 短周期：换手成本敏感，可交易性权重更高
            return FitnessWeights(
                ortho_ic=0.35,
                tradability=0.25,
                ortho_icir=0.15,
                novelty=0.15,
                monotonicity=0.10,
            )
        elif horizon <= 20:
            return FitnessWeights()
        else:
            # 长周期：独立信息优先，换手不敏感
            return FitnessWeights(
                ortho_ic=0.45,
                tradability=0.10,
                ortho_icir=0.20,
                novelty=0.20,
                monotonicity=0.05,
            )


# ---------------------------------------------------------------------------
# 进化参数配置
# ---------------------------------------------------------------------------

@dataclass
class EvolutionConfig:
    """进化引擎配置"""
    # 基本参数
    horizon: int = 5
    pool: str = "000905.SH"
    start_date: str = "20200101"
    end_date: str = "20240101"

    # Holdout 验证门（防 in-sample 过拟合入池）：
    # 评估在 in-sample（start~end）做，入池前在 holdout（holdout_start~holdout_end）
    # 复测 ortho IC 与相关性。留空则退化为无 holdout（旧行为）。
    holdout_start_date: str = ""
    holdout_end_date: str = ""
    min_holdout_ortho_ic: float = 0.0   # holdout 独立 IC 须同号且高于此值
    holdout_corr_threshold: float = 0.6 # holdout 上与基线池最大相关

    # 种群
    population_size: int = 200
    elite_size: int = 30
    breeding_size: int = 60
    novelty_size: int = 30
    candidate_size: int = 80

    # 进化
    generations: int = 50
    immigration_interval: int = 10        # 每 N 代注入 LLM 新因子
    immigration_count: int = 20           # 每次注入数量

    # 子代生成
    structural_ratio: float = 0.6         # 结构变异占比
    llm_ratio: float = 0.4                # LLM 变异/交叉占比
    max_repair_attempts: int = 2          # 校验失败后最大修复次数

    # 去相关
    corr_threshold: float = 0.7           # 入池相关性阈值
    corr_eval_sample: int = 500           # 去相关评估采样数
    elite_corr_gate: float = 0.8          # 精英池门控：与已选精英相关高于此值不入选
    breeding_corr_gate: float = 0.85      # 繁殖池聚类淘汰：与已保留因子相关高于此值淘汰

    # LLM
    llm_model: str = DEFAULT_LLM_MODEL
    temperature: float = 0.7

    # Fitness
    fitness_weights: FitnessWeights = field(default_factory=lambda: FitnessWeights.for_horizon(5))
    min_ic_threshold: float = 0.005       # 原始 IC 绝对值低于此值直接淘汰（粗筛）
    min_ortho_ic_threshold: float = 0.01  # 正交化后独立 IC 低于此值淘汰（核心门槛）
    min_icir_threshold: float = 0.15      # 原始 ICIR 低于此值直接淘汰（粗筛）
    max_turnover: float = 2.0             # 换手率高于此值直接淘汰
    max_nan_ratio: float = 0.3            # NaN 比例高于此值直接淘汰
    # 可交易性：多空年化 - 换手 × 单位成本；低于此值说明成本吃光 alpha
    tradability_cost: float = 0.006       # 单次换仓单位成本（双边约 0.6%）
    min_tradability: float = -0.10        # 低于此值淘汰
    ortho_corr_threshold: float = 0.85    # 与精英池相关性高于此值，独立信息过少，淘汰

    # 评估加速
    eval_cache_forward_returns: bool = True
    eval_batch_size: int = 50

    # 持久化
    checkpoint_interval: int = 5          # 每 N 代存 checkpoint
    experiment_name: str = "default"

    @staticmethod
    def for_horizon_pool(
        horizon: int = 5,
        pool: str = "000905.SH",
        start_date: str = "20200101",
        end_date: str = "20240101",
        experiment_name: str = "default",
    ) -> "EvolutionConfig":
        """快速创建 horizon-pool specific 配置"""
        return EvolutionConfig(
            horizon=horizon,
            pool=pool,
            start_date=start_date,
            end_date=end_date,
            fitness_weights=FitnessWeights.for_horizon(horizon),
            experiment_name=experiment_name,
        )

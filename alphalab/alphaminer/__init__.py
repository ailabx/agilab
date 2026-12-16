"""
AlphaMiner 自进化因子挖掘模块

架构：
  genome.py         - 因子基因 (FactorGenome + FactorFitness)
  fitness.py        - 多目标适应度评估器 (FitnessEvaluator)
  direction.py      - 进化方向 + UCB 方向选择器
  generator.py      - 子代生成器 (结构变异 + LLM 变异/交叉)
  population.py     - 种群管理器 (精英/繁殖/新颖分层)
  decorrelation.py  - 去相关引擎
  engine.py         - 进化循环主引擎
  validator.py      - 表达式校验器
  prompts.py        - 方向感知 prompt 模板
  storage.py        - 因子库持久化
  config.py         - 配置 (按 horizon/pool 分档)
  code.py           - 代码因子沙箱执行器 (保留原有)
  llm.py            - LLM 客户端 (保留原有)

快速入口：
    from alphalab.alphaminer import EvolutionEngine, EvolutionConfig

    config = EvolutionConfig.for_horizon_pool(horizon=5, pool="000905.SH")
    engine = EvolutionEngine(config)
    summary = engine.run(generations=50)
"""

from alphalab.alphaminer.config import EvolutionConfig, FitnessWeights
from alphalab.alphaminer.decorrelation import DecorrelationEngine
from alphalab.alphaminer.direction import (
    DirectionSelector,
    DirectionStats,
    EvolutionDirection,
    default_direction_weights,
)
from alphalab.alphaminer.engine import EvolutionEngine
from alphalab.alphaminer.fitness import FitnessEvaluator
from alphalab.alphaminer.genome import FactorFitness, FactorGenome
from alphalab.alphaminer.generator import OffspringGenerator
from alphalab.alphaminer.population import PopulationManager, PopulationSnapshot
from alphalab.alphaminer.storage import FactorStorage
from alphalab.alphaminer.validator import ExpressionValidator

__all__ = [
    "EvolutionEngine",
    "EvolutionConfig",
    "FitnessWeights",
    "EvolutionDirection",
    "DirectionSelector",
    "DirectionStats",
    "default_direction_weights",
    "FactorGenome",
    "FactorFitness",
    "FitnessEvaluator",
    "OffspringGenerator",
    "PopulationManager",
    "PopulationSnapshot",
    "DecorrelationEngine",
    "FactorStorage",
    "ExpressionValidator",
]

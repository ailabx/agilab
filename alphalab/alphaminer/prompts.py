"""
方向感知 Prompt 模板

每个进化方向有专门的 prompt 模板，注入父代表现反馈和进化目标。
"""

from __future__ import annotations

from typing import List, Optional

from alphalab.alphaminer.direction import EvolutionDirection
from alphalab.alphaminer.genome import FactorGenome


# ---------------------------------------------------------------------------
# 系统级 prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """你是一名资深量化因子工程师，擅长从 A 股量价和财务数据中发现有效的 alpha 因子。

严格遵守以下规则：
1. 表达式使用 alphalab 表达式引擎语法（见算子说明）
2. 禁止使用任何未来函数（shift(-n)、提前使用未来数据等）
3. 每个因子只表达一个核心金融直觉，最多 5 个逻辑步骤
4. 因子应与已有因子不同，避免同质化
5. 输出纯文本表达式，每行一个，不要解释、编号、markdown

可用字段：
{fields}

可用算子：
{operators}
"""


CODE_SYSTEM_PROMPT = """你是一名资深量化因子工程师，擅长用 Python 编写 A 股 alpha 因子函数。

输入数据结构：
- 函数接收 pd.DataFrame，index=(date, symbol) MultiIndex
- 列包含可用字段：{fields}

输出要求：
- 函数返回 pd.Series，index=(date, symbol)
- Series.name 必须与函数名一致
- 函数名以 factor_ 开头

硬性限制：
1. 禁止未来函数
2. 禁止嵌套循环
3. 禁止网络/文件操作
4. 禁止 exec/eval/compile
5. 禁止 pd.concat/join/merge/pivot
6. 不要自行构造新索引，直接使用输入 df 的索引
"""


# ---------------------------------------------------------------------------
# 算子描述格式化
# ---------------------------------------------------------------------------

def format_operators(operators: List[dict]) -> str:
    return "\n".join(f"  - {op['name']}: {op['desc']}" for op in operators)


# ---------------------------------------------------------------------------
# 方向感知变异 prompt
# ---------------------------------------------------------------------------

def build_mutation_prompt(
    parent: FactorGenome,
    direction: EvolutionDirection,
    fields: List[str],
    operators: List[str],
) -> str:
    """方向感知变异 prompt，注入父代表现反馈"""
    f = parent.fitness

    # 构造表现反馈
    if f.evaluated:
        performance = f"""父代因子表现：
  - Rank IC: {f.mean_rank_ic:.4f}
  - ICIR: {f.rank_icir:.3f}
  - 单调性: {f.monotonicity:.3f}
  - 换手率: {f.turnover:.2f}
  - 与池最大相关性: {f.max_corr_with_pool:.3f}
  - IC一致性: {f.ic_consistency:.3f}"""
    else:
        performance = "父代因子尚未评估。"

    # 构造结构画像
    ops_used = ", ".join(parent.operators_used) if parent.operators_used else "无"
    fields_used = ", ".join(parent.fields_used) if parent.fields_used else "无"
    complexity = parent.complexity
    lookback = parent.lookback

    return f"""请对以下父代因子进行变异，生成一个新的因子。

父代因子：
{parent.expression}

{performance}

结构画像：
  - 使用算子: {ops_used}
  - 使用字段: {fields_used}
  - 嵌套深度: {complexity}
  - 回看天数: {lookback}

进化方向：{direction.value}
{direction.guidance_text}

变异要求：
1. 保留父代的核心金融直觉
2. 朝指定方向优化
3. 只使用允许的字段和算子
4. 禁止未来函数
5. 输出一个表达式，不要解释

变异后的表达式：
"""


# ---------------------------------------------------------------------------
# 方向感知交叉 prompt
# ---------------------------------------------------------------------------

def build_crossover_prompt(
    parent_a: FactorGenome,
    parent_b: FactorGenome,
    direction: EvolutionDirection,
    fields: List[str],
    operators: List[str],
) -> str:
    """方向感知交叉 prompt"""
    fa = parent_a.fitness
    fb = parent_b.fitness

    def _brief(fit, name):
        if not fit.evaluated:
            return f"  {name}: 未评估"
        return (f"  {name}: IC={fit.mean_rank_ic:.4f}, "
                f"ICIR={fit.rank_icir:.3f}, "
                f"换手={fit.turnover:.2f}, "
                f"相关={fit.max_corr_with_pool:.3f}")

    return f"""请结合以下两个父代因子，生成一个具有协同效应的新因子。

父代 A：
{parent_a.expression}
{_brief(fa, 'A')}

父代 B：
{parent_b.expression}
{_brief(fb, 'B')}

进化方向：{direction.value}
{direction.guidance_text}

交叉要求：
1. 融合两个父代的核心信号，产生非线性交互
2. 避免简单线性相加
3. 朝指定方向优化
4. 禁止未来函数
5. 输出一个表达式，不要解释

新因子表达式：
"""


# ---------------------------------------------------------------------------
# LLM 生成新因子 prompt（immigration）
# ---------------------------------------------------------------------------

def build_generation_prompt(
    fields: List[str],
    operators: List[str],
    theme: Optional[str] = None,
    n: int = 10,
    existing_factors: Optional[List[str]] = None,
    horizon: int = 5,
) -> str:
    """LLM 生成全新因子（immigration 用）"""
    fields_str = ", ".join(fields)
    ops_str = "\n".join(f"  - {op}" for op in operators)

    theme_part = ""
    if theme:
        theme_part = f"\n本次重点方向：{theme}\n"

    existing_part = ""
    if existing_factors:
        existing_str = "\n".join(f"  - {f}" for f in existing_factors[-20:])
        existing_part = f"\n已有因子（请避免相似）：\n{existing_str}\n"

    horizon_hint = ""
    if horizon <= 5:
        horizon_hint = "\n预测周期为 5 日，优先考虑短期反转、流动性冲击、量价背离等方向。"
    elif horizon <= 20:
        horizon_hint = "\n预测周期为 20 日，优先考虑动量、波动率、中期趋势等方向。"
    else:
        horizon_hint = "\n预测周期较长，优先考虑估值、质量、成长等基本面方向。"

    return (
        f"请生成 {n} 个有效的 alphalab 因子表达式。\n"
        f"{theme_part}"
        f"{horizon_hint}"
        f"{existing_part}\n"
        f"可用字段：\n{fields_str}\n\n"
        f"可用算子：\n{ops_str}\n"
    )


# ---------------------------------------------------------------------------
# 修复 prompt
# ---------------------------------------------------------------------------

def build_repair_prompt(
    expression: str,
    error: str,
    fields: List[str],
    operators: List[str],
) -> str:
    return f"""下面的因子表达式在执行时出错，请修复它。

原始表达式：
{expression}

错误信息：
{error}

可用字段：{', '.join(fields)}

修复要求：
1. 保持核心金融直觉不变
2. 只使用允许的字段和算子
3. 禁止未来函数
4. 输出一个修复后的表达式，不要解释

修复后的表达式：
"""


def build_code_repair_prompt(code: str, error: str) -> str:
    return f"""下面的 Python 因子代码执行时出错，请修复它。

原始代码：
{code}

错误信息：
{error}

修复要求：
1. 保持核心金融直觉不变
2. 禁止未来函数和嵌套循环
3. 输出完整函数代码，不要解释

修复后的代码：
"""

"""
因子挖掘模块

基于 LLM 生成候选因子表达式，并自动验证/入库。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class MinedFactor:
    """挖掘出的候选因子"""

    name: str
    display_name: str
    formula: str
    formula_type: str = "expression"
    category: str = "未分类"
    description: str = ""
    confidence: float = 0.0


def _sanitize_name(name: str) -> str:
    """生成合法因子代码"""
    name = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fa5]", "_", name)
    name = name.strip("_")
    return name


class FactorMiner:
    """因子挖掘器"""

    def __init__(self, llm_client=None):
        self.llm_client = llm_client

    def mine(self, prompt: str, field_pool: Optional[List[str]] = None, count: int = 5) -> List[MinedFactor]:
        """
        基于用户描述和字段池，生成候选因子

        Parameters
        ----------
        prompt: str
            用户意图描述，如"挖掘与反转相关的因子"
        field_pool: list[str]
            可用字段列表，默认使用 BUILTIN_FIELDS
        count: int
            生成数量

        Returns
        -------
        list[MinedFactor]
        """
        if field_pool is None:
            from alphalab.lab.factors.registry import BUILTIN_FIELDS
            field_pool = [f["name"] for f in BUILTIN_FIELDS]

        system_prompt = self._build_system_prompt(field_pool)
        user_prompt = self._build_user_prompt(prompt, count)

        if self.llm_client is not None:
            try:
                raw = self.llm_client.generate(system_prompt, user_prompt)
                return self._parse_output(raw)
            except Exception as e:
                # LLM 失败时返回模板示例
                return self._fallback_factors(field_pool)
        return self._fallback_factors(field_pool)

    def _build_system_prompt(self, field_pool: List[str]) -> str:
        return f"""你是一个量化因子挖掘专家。请根据用户描述，基于以下字段和算子生成候选因子表达式。

可用字段：
{', '.join(field_pool)}

可用算子（部分）：
- 时序算子：ts_mean, ts_std, ts_return, ts_delay, ts_delta, ts_corr, ts_rank, ts_zscore, ts_rsi, ts_atr, ts_argmax, ts_argmin, ts_max, ts_min, ts_sum, ts_ema, ts_wma
- 截面算子：cs_rank, cs_zscore, cs_demean, cs_scale, cs_mean
- 数学函数：abs, log, sign, sqrt, max, min, power

输出格式（每行一个因子，YAML 风格）：
```
name: 英文因子名
formula: 表达式
category: 分类
description: 中文描述
```

要求：
1. name 只能包含字母、数字、下划线
2. formula 必须能直接用于表达式引擎
3. 不要解释，只输出因子定义
"""

    def _build_user_prompt(self, prompt: str, count: int) -> str:
        return f"请根据以下意图生成 {count} 个候选因子：\n\n{prompt}\n\n请严格按 system prompt 的格式输出。"

    def _parse_output(self, text: str) -> List[MinedFactor]:
        """解析 LLM 输出"""
        factors = []
        blocks = re.split(r"\n---\s*\n", text)
        for block in blocks:
            block = block.strip()
            if not block:
                continue
            try:
                # 简单 YAML-like 解析
                name = self._extract_field(block, "name")
                formula = self._extract_field(block, "formula")
                category = self._extract_field(block, "category") or "未分类"
                description = self._extract_field(block, "description") or ""
                if name and formula:
                    factors.append(MinedFactor(
                        name=_sanitize_name(name),
                        display_name=name,
                        formula=formula,
                        category=category,
                        description=description,
                    ))
            except Exception:
                continue
        return factors

    def _extract_field(self, text: str, field: str) -> Optional[str]:
        """从 YAML 风格文本中提取字段"""
        pattern = re.compile(rf"^{field}:\s*(.*?)$", re.MULTILINE)
        match = pattern.search(text)
        if match:
            return match.group(1).strip().strip('"').strip("'")
        return None

    def _fallback_factors(self, field_pool: List[str]) -> List[MinedFactor]:
        """LLM 失败时的默认候选"""
        return [
            MinedFactor(name="rev_5", display_name="5日反转", formula="-ts_return(close, 5)", category="技术", description="5日收益率的负值"),
            MinedFactor(name="mv_rank", display_name="市值排名", formula="cs_rank(total_mv)", category="规模", description="总市值截面排名"),
            MinedFactor(name="roe_yoy_z", display_name="ROE同比ZScore", formula="cs_zscore(roe_yoy)", category="财务", description="ROE同比的截面ZScore"),
        ]

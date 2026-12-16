"""
子代生成器 (OffspringGenerator)

三条路径并行：
1. LLM-Guided Mutation：注入父代表现反馈 + 进化方向
2. Structural Mutation：直接对 AST 做参数/算子/字段替换，不调 LLM
3. LLM-Guided Crossover：两个父代交叉，注入各自 fitness
"""

from __future__ import annotations

import ast
import copy
import random
from typing import List, Optional, Tuple

from alphalab.alphaminer.config import (
    DEFAULT_FIELDS,
    DEFAULT_OPERATORS,
    EvolutionConfig,
    STRUCTURAL_FIELD_SWAPS,
    STRUCTURAL_OP_SWAPS,
    STRUCTURAL_WINDOWS,
)
from alphalab.alphaminer.direction import EvolutionDirection
from alphalab.alphaminer.genome import FactorGenome
from alphalab.alphaminer.llm import complete
from alphalab.alphaminer.prompts import (
    SYSTEM_PROMPT,
    build_crossover_prompt,
    build_generation_prompt,
    build_mutation_prompt,
    build_repair_prompt,
    format_operators,
)
from alphalab.alphaminer.validator import ExpressionValidator


class OffspringGenerator:
    """子代生成器"""

    def __init__(
        self,
        config: EvolutionConfig,
        validator: Optional[ExpressionValidator] = None,
    ):
        self.config = config
        self.fields = DEFAULT_FIELDS
        self.operators = DEFAULT_OPERATORS
        self.validator = validator or ExpressionValidator(fields=self.fields)

    def _op_descriptions(self) -> List[str]:
        return [f"{op['name']}: {op['desc']}" for op in self.operators]

    def _system_prompt(self) -> str:
        return SYSTEM_PROMPT.format(
            fields=", ".join(self.fields),
            operators=format_operators(self.operators),
        )

    # ------------------------------------------------------------------
    # 生成新子代入口
    # ------------------------------------------------------------------
    def generate(
        self,
        parents: List[FactorGenome],
        direction: EvolutionDirection,
        n_offspring: int = 4,
    ) -> List[FactorGenome]:
        """
        生成一批子代。

        根据 config.structural_ratio 和 llm_ratio 分配结构变异和 LLM 变异。
        """
        offspring = []
        n_structural = max(1, int(n_offspring * self.config.structural_ratio))
        n_llm = n_offspring - n_structural

        gen = self.config.generations  # 当前代数（用于标记）

        # 1. 结构变异
        for _ in range(n_structural):
            parent = random.choice(parents)
            child_expr = self.structural_mutate(parent)
            if child_expr is None:
                continue
            child = FactorGenome(
                expression=child_expr,
                origin="mutation",
                generation=gen,
                direction=direction.value,
                lineage=parent.lineage + [parent.hash],
            )
            offspring.append(child)

        # 2. LLM 变异 + 交叉
        for i in range(n_llm):
            if len(parents) >= 2 and random.random() < 0.4:
                # 交叉
                a, b = random.sample(parents, 2)
                child_expr = self.llm_crossover(a, b, direction)
                origin = "crossover"
            else:
                # 变异
                parent = random.choice(parents)
                child_expr = self.llm_mutate(parent, direction)
                origin = "mutation"

            if child_expr is None:
                continue

            parent_hashes = [p.hash for p in parents] if origin == "crossover" else [parents[0].hash]
            child = FactorGenome(
                expression=child_expr,
                origin=origin,
                generation=gen,
                direction=direction.value,
                lineage=parent_hashes,
            )
            offspring.append(child)

        return offspring

    # ------------------------------------------------------------------
    # 结构变异（不调 LLM）
    # ------------------------------------------------------------------
    def structural_mutate(self, parent: FactorGenome) -> Optional[str]:
        """
        对表达式 AST 做结构性变异：
        - 窗口参数变异
        - 算子替换
        - 字段替换
        - 截面包裹
        """
        if parent.type != "expression":
            return None

        try:
            tree = ast.parse(parent.expression, mode="eval")
        except SyntaxError:
            return None

        # 随机选一种变异方式
        mutations = [
            self._mutate_window,
            self._mutate_operator,
            self._mutate_field,
            self._wrap_cs_rank,
        ]
        mutator = random.choice(mutations)
        new_tree = mutator(tree)

        if new_tree is None:
            return None

        try:
            new_expr = ast.unparse(new_tree)
        except Exception:
            return None

        # 校验
        result = self.validator.validate(new_expr)
        if not result["ok"]:
            return None

        return new_expr

    @staticmethod
    def _mutate_window(tree: ast.AST) -> Optional[ast.AST]:
        """窗口参数变异：找到所有整数常量参数，随机替换"""
        tree = copy.deepcopy(tree)
        mutated = False

        class WindowVisitor(ast.NodeTransformer):
            def __init__(self):
                self.mutated = False

            def visit_Call(self, node):
                self.generic_visit(node)
                if isinstance(node.func, ast.Name) and node.func.id.startswith("ts_"):
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, int) and arg.value > 1:
                            # 在原始窗口的 0.5x ~ 2x 范围内变异
                            old_w = arg.value
                            candidates = [w for w in STRUCTURAL_WINDOWS if abs(w - old_w) <= old_w]
                            if candidates:
                                arg.value = random.choice(candidates)
                                self.mutated = True
                return node

        visitor = WindowVisitor()
        tree.body = visitor.visit(tree.body)
        if not visitor.mutated:
            return None
        return tree

    @staticmethod
    def _mutate_operator(tree: ast.AST) -> Optional[ast.AST]:
        """算子替换：ts_mean → ts_ema 等"""
        tree = copy.deepcopy(tree)

        class OpVisitor(ast.NodeTransformer):
            def __init__(self):
                self.mutated = False

            def visit_Call(self, node):
                self.generic_visit(node)
                if isinstance(node.func, ast.Name):
                    op_name = node.func.id
                    if op_name in STRUCTURAL_OP_SWAPS:
                        candidates = STRUCTURAL_OP_SWAPS[op_name]
                        node.func.id = random.choice(candidates)
                        self.mutated = True
                return node

        visitor = OpVisitor()
        tree.body = visitor.visit(tree.body)
        if not visitor.mutated:
            return None
        return tree

    @staticmethod
    def _mutate_field(tree: ast.AST) -> Optional[ast.AST]:
        """字段替换：close → vwap 等"""
        tree = copy.deepcopy(tree)

        class FieldVisitor(ast.NodeTransformer):
            def __init__(self):
                self.mutated = False

            def visit_Name(self, node):
                if node.id in STRUCTURAL_FIELD_SWAPS:
                    candidates = STRUCTURAL_FIELD_SWAPS[node.id]
                    node.id = random.choice(candidates)
                    self.mutated = True
                return node

        visitor = FieldVisitor()
        tree.body = visitor.visit(tree.body)
        if not visitor.mutated:
            return None
        return tree

    @staticmethod
    def _wrap_cs_rank(tree: ast.AST) -> Optional[ast.AST]:
        """给裸因子包一层 cs_rank（如果还没有的话）"""
        tree = copy.deepcopy(tree)

        # 检查是否已经有 cs_rank / cs_zscore 包裹
        if isinstance(tree.body, ast.Call) and isinstance(tree.body.func, ast.Name):
            if tree.body.func.id in ("cs_rank", "cs_zscore", "cs_scale", "cs_demean"):
                # 已经有截面变换，不重复包裹；改为去掉它（反向变异）
                if len(tree.body.args) > 0:
                    tree.body = tree.body.args[0]
                    return tree
                return None

        # 包一层 cs_rank
        new_node = ast.Call(
            func=ast.Name(id="cs_rank", ctx=ast.Load()),
            args=[tree.body],
            keywords=[],
        )
        tree.body = new_node
        return tree

    # ------------------------------------------------------------------
    # LLM 变异
    # ------------------------------------------------------------------
    def llm_mutate(self, parent: FactorGenome, direction: EvolutionDirection) -> Optional[str]:
        """LLM 引导变异，注入 fitness 反馈"""
        prompt = build_mutation_prompt(
            parent=parent,
            direction=direction,
            fields=self.fields,
            operators=self._op_descriptions(),
        )

        raw = complete(
            prompt=prompt,
            system=self._system_prompt(),
            temperature=self.config.temperature,
            model=self.config.llm_model,
        )

        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        if not lines:
            return None

        expr = self.validator.clean_expression(lines[0])
        if expr is None:
            return None

        # 校验 + 修复
        return self._validate_and_repair(expr)

    # ------------------------------------------------------------------
    # LLM 交叉
    # ------------------------------------------------------------------
    def llm_crossover(
        self,
        parent_a: FactorGenome,
        parent_b: FactorGenome,
        direction: EvolutionDirection,
    ) -> Optional[str]:
        """LLM 引导交叉"""
        prompt = build_crossover_prompt(
            parent_a=parent_a,
            parent_b=parent_b,
            direction=direction,
            fields=self.fields,
            operators=self._op_descriptions(),
        )

        raw = complete(
            prompt=prompt,
            system=self._system_prompt(),
            temperature=self.config.temperature,
            model=self.config.llm_model,
        )

        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        if not lines:
            return None

        expr = self.validator.clean_expression(lines[0])
        if expr is None:
            return None

        return self._validate_and_repair(expr)

    # ------------------------------------------------------------------
    # LLM 生成全新因子（immigration）
    # ------------------------------------------------------------------
    def generate_immigrants(
        self,
        n: int = 10,
        theme: Optional[str] = None,
        existing_factors: Optional[List[str]] = None,
    ) -> List[FactorGenome]:
        """生成全新因子注入种群"""
        prompt = build_generation_prompt(
            fields=self.fields,
            operators=self._op_descriptions(),
            theme=theme,
            n=n,
            existing_factors=existing_factors,
            horizon=self.config.horizon,
        )

        raw = complete(
            prompt=prompt,
            system=self._system_prompt(),
            temperature=self.config.temperature,
            model=self.config.llm_model,
        )

        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        valid = []
        for raw_line in lines:
            expr = self.validator.clean_expression(raw_line)
            if expr is None:
                continue
            fixed = self._validate_and_repair(expr)
            if fixed is not None:
                valid.append(FactorGenome(
                    expression=fixed,
                    origin="immigrant",
                    generation=self.config.generations,
                ))
        return valid

    # ------------------------------------------------------------------
    # 校验 + 自动修复
    # ------------------------------------------------------------------
    def _validate_and_repair(self, expr: str, max_repair: Optional[int] = None) -> Optional[str]:
        """校验并自动修复"""
        max_repair = max_repair or self.config.max_repair_attempts

        result = self.validator.validate(expr)
        if result["ok"]:
            return expr

        for _ in range(max_repair):
            repair_prompt = build_repair_prompt(
                expression=expr,
                error=result["error"],
                fields=self.fields,
                operators=self._op_descriptions(),
            )
            raw = complete(
                prompt=repair_prompt,
                system="你是一名量化因子修复工程师。只输出修复后的表达式，不要解释。",
                temperature=0.5,
                model=self.config.llm_model,
            )
            lines = [line.strip() for line in raw.splitlines() if line.strip()]
            if not lines:
                continue
            expr = self.validator.clean_expression(lines[0])
            if expr is None:
                continue
            result = self.validator.validate(expr)
            if result["ok"]:
                return expr

        return None

"""
因子库持久化 (FactorStorage)

用 JSONL 持久化进化过程中产出的所有因子。
每条记录是一个 FactorGenome 的序列化。
支持去重、状态查询、checkpoint 存取。
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from alphalab.alphaminer.config import POPULATION_DIR
from alphalab.alphaminer.genome import FactorGenome

logger = logging.getLogger(__name__)


class FactorStorage:
    """因子库 JSONL 持久化"""

    def __init__(self, path: Optional[Path] = None):
        self.path = path or (POPULATION_DIR / "factor_library.jsonl")
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _now(self) -> str:
        return datetime.now().isoformat()

    def load_all(self) -> List[FactorGenome]:
        """加载所有因子"""
        records = []
        if not self.path.exists():
            return records
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(FactorGenome.from_dict(json.loads(line)))
                except Exception:
                    continue
        return records

    def exists(self, expression: str) -> bool:
        """检查表达式是否已存在"""
        import hashlib
        target = hashlib.md5(expression.strip().encode()).hexdigest()[:12]
        for rec in self.load_all():
            if rec.hash == target:
                return True
        return False

    def add(self, genome: FactorGenome) -> bool:
        """添加因子，重复跳过"""
        if not genome.created_at:
            genome.created_at = self._now()
        genome.updated_at = self._now()

        if self.exists(genome.expression):
            return False

        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(genome.to_dict(), ensure_ascii=False) + "\n")
        return True

    def add_batch(self, genomes: List[FactorGenome]) -> int:
        """批量添加"""
        count = 0
        for g in genomes:
            if self.add(g):
                count += 1
        return count

    def query(
        self,
        origin: Optional[str] = None,
        direction: Optional[str] = None,
        evaluated_only: bool = False,
        min_fitness: float = -999.0,
        limit: Optional[int] = None,
    ) -> List[FactorGenome]:
        """条件查询"""
        records = self.load_all()
        if origin:
            records = [r for r in records if r.origin == origin]
        if direction:
            records = [r for r in records if r.direction == direction]
        if evaluated_only:
            records = [r for r in records if r.fitness.evaluated]
        if min_fitness > -999:
            records = [
                r for r in records
                if r.fitness.evaluated and r.fitness.mean_rank_ic >= min_fitness
            ]
        if limit:
            records = records[:limit]
        return records

    def get_best(self, n: int = 10) -> List[FactorGenome]:
        """获取 fitness 最高的 N 个因子"""
        records = [r for r in self.load_all() if r.fitness.evaluated]
        records.sort(key=lambda r: abs(r.fitness.rank_icir), reverse=True)
        return records[:n]

    def get_seeds(self, n: int = 20) -> List[FactorGenome]:
        """获取种子因子（用于初始化种群）"""
        # 先找已评估的好因子
        best = self.get_best(n)
        if len(best) >= n:
            return best
        # 不足则补充未评估的
        all_records = self.load_all()
        remaining = [r for r in all_records if r not in best]
        return best + remaining[:n - len(best)]

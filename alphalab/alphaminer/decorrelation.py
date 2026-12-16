"""
去相关引擎 (DecorrelationEngine)

替换旧的文本级 is_orthogonal()。
基于因子值的真实截面相关性矩阵判断新因子是否能入池。
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DecorrelationEngine:
    """基于因子值矩阵的去相关引擎"""

    def __init__(self, corr_threshold: float = 0.7, sample_dates: int = 500):
        """
        Args:
            corr_threshold: 入池相关性阈值，超过则拒绝
            sample_dates: 评估时采样的日期数（加速）
        """
        self.corr_threshold = corr_threshold
        self.sample_dates = sample_dates

        # 精英池因子矩阵缓存: {hash: matrix}
        self._elite_matrices: Dict[str, pd.DataFrame] = {}
        # 预计算的相关性矩阵: {(hash_a, hash_b): float}
        self._corr_cache: Dict[tuple, float] = {}

    def set_elite_pool(self, elite: Dict[str, pd.DataFrame]):
        """设置精英池因子矩阵"""
        self._elite_matrices = dict(elite)
        self._corr_cache.clear()

    def add_elite(self, factor_hash: str, matrix: pd.DataFrame):
        """添加一个因子到精英池"""
        self._elite_matrices[factor_hash] = matrix
        # 清除与该因子相关的缓存
        keys_to_remove = [k for k in self._corr_cache if factor_hash in k]
        for k in keys_to_remove:
            del self._corr_cache[k]

    def check_admission(
        self,
        new_matrix: pd.DataFrame,
        threshold: Optional[float] = None,
    ) -> tuple:
        """
        检查新因子是否能入池。

        Returns:
            (admitted: bool, max_corr: float, most_similar: str|None)
        """
        threshold = threshold or self.corr_threshold
        if not self._elite_matrices:
            return True, 0.0, None

        max_corr = 0.0
        most_similar = None

        # 采样日期加速
        n_dates = len(new_matrix.index)
        if n_dates > self.sample_dates:
            sampled = np.random.choice(n_dates, self.sample_dates, replace=False)
            sampled.sort()
            new_sampled = new_matrix.iloc[sampled]
        else:
            new_sampled = new_matrix

        new_ranked = new_sampled.rank(axis=1, pct=True)

        for elite_hash, elite_mat in self._elite_matrices.items():
            # 检查缓存
            cache_key = (new_matrix.index[0], elite_hash)
            # 实际不缓存跨因子的，因为每次新因子都不同

            common_dates = new_sampled.index.intersection(elite_mat.index)
            common_cols = new_sampled.columns.intersection(elite_mat.columns)
            if len(common_dates) < 10 or len(common_cols) < 10:
                continue

            f = new_ranked.loc[common_dates, common_cols]
            e = elite_mat.loc[common_dates, common_cols].rank(axis=1, pct=True)

            # 逐日 Spearman 相关，取均值
            # 向量化：对每个日期算 rank corr
            f_centered = f.sub(f.mean(axis=1), axis=0)
            e_centered = e.sub(e.mean(axis=1), axis=0)
            cov = (f_centered * e_centered).sum(axis=1)
            f_std = (f_centered ** 2).sum(axis=1).pow(0.5)
            e_std = (e_centered ** 2).sum(axis=1).pow(0.5)
            corr_series = cov / (f_std * e_std).replace(0, np.nan)
            mean_corr = abs(corr_series.mean())

            if mean_corr > max_corr:
                max_corr = float(mean_corr)
                most_similar = elite_hash

        admitted = max_corr < threshold
        return admitted, max_corr, most_similar

    def compute_pairwise_corr(self) -> pd.DataFrame:
        """计算精英池内因子两两相关性矩阵"""
        hashes = list(self._elite_matrices.keys())
        n = len(hashes)
        if n == 0:
            return pd.DataFrame()

        corr_mat = pd.DataFrame(np.eye(n), index=hashes, columns=hashes)

        for i in range(n):
            for j in range(i + 1, n):
                a = self._elite_matrices[hashes[i]]
                b = self._elite_matrices[hashes[j]]
                common_dates = a.index.intersection(b.index)
                common_cols = a.columns.intersection(b.columns)
                if len(common_dates) < 10 or len(common_cols) < 10:
                    continue
                a_r = a.loc[common_dates, common_cols].rank(axis=1, pct=True)
                b_r = b.loc[common_dates, common_cols].rank(axis=1, pct=True)
                a_c = a_r.sub(a_r.mean(axis=1), axis=0)
                b_c = b_r.sub(b_r.mean(axis=1), axis=0)
                cov = (a_c * b_c).sum(axis=1)
                a_s = (a_c ** 2).sum(axis=1).pow(0.5)
                b_s = (b_c ** 2).sum(axis=1).pow(0.5)
                corr = abs((cov / (a_s * b_s).replace(0, np.nan)).mean())
                corr_mat.iloc[i, j] = corr
                corr_mat.iloc[j, i] = corr

        return corr_mat

    def suggest_decorrelation_hint(self, new_matrix: pd.DataFrame) -> str:
        """
        给 LLM 一个提示：哪些已有因子与新因子最相关，
        指导下一轮变异往去相关方向走。
        """
        _, max_corr, most_similar = self.check_admission(new_matrix)
        if most_similar is None or max_corr < 0.3:
            return ""
        return (
            f"注意：该因子与已有因子 {most_similar} 的相关性为 {max_corr:.3f}，"
            f"建议在后续变异中引入新的信息维度或非线性变换以降低相关性。"
        )

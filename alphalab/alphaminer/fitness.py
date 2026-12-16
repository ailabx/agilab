"""
适应度评估器 (FitnessEvaluator) v2

以正交化独立 IC 为核心评分：

  score = ortho_ic × w1        # 对精英池正交化后的独立 IC（增量信息）
        + tradability × w2     # 多空年化 − 换手×成本（可交易性代理）
        + ortho_icir × w3      # 正交化后 ICIR（增量信息的稳定性）
        + novelty × w4         # 1 − max_corr（低相关奖励）
        + monotonicity × w5

正交化实现（向量化）：
  - 精英链按 fitness 降序做内部 Gram-Schmidt（首个保留全部信息）
  - 候选因子对整条正交链逐个剥离，残差的 IC 即独立 IC
  - 每日截面回归 beta = cov(f, e) / var(e)，残差 = f − beta·e
  - 剥离操作全部矩阵化，单因子对 30 个精英 < 1 秒
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from alphalab.alphaminer.config import EvolutionConfig, FitnessWeights
from alphalab.alphaminer.genome import FactorFitness, FactorGenome
from alphalab.data.index_weight import apply_pool_mask, build_index_membership_matrix
from alphalab.lab.factors.analysis import FactorAnalyzer, load_all_field_matrices

logger = logging.getLogger(__name__)

TRADING_DAYS = 252


class FitnessEvaluator:
    """多目标适应度评估器（v2：正交化 IC 核心）"""

    def __init__(
        self,
        config: EvolutionConfig,
        analyzer: Optional[FactorAnalyzer] = None,
    ):
        self.config = config
        self.horizon = config.horizon
        self.pool = config.pool
        self.weights = config.fitness_weights
        self.analyzer = analyzer or FactorAnalyzer(quantiles=5, min_obs=30)

        # 预加载字段矩阵和 pool mask（只加载一次）
        self._fields: Optional[Dict[str, pd.DataFrame]] = None
        self._close: Optional[pd.DataFrame] = None
        # 全区间数据（含 holdout，holdout 重算用）
        self._fields_full: Optional[Dict[str, pd.DataFrame]] = None
        self._close_full: Optional[pd.DataFrame] = None
        self._pool_mask_full: Optional[pd.DataFrame] = None
        self._forward_returns: Optional[Dict[int, pd.DataFrame]] = None
        self._pool_mask: Optional[pd.DataFrame] = None
        self._trade_dates: Optional[pd.DatetimeIndex] = None
        self._all_symbols: Optional[List[str]] = None
        # pool 内出现过的全部 symbol（列裁剪优化用）
        self._pool_columns: Optional[List[str]] = None

        # 精英池（原始矩阵，用于 novelty 相关性计算）
        self._elite_matrices: Dict[str, pd.DataFrame] = {}
        # 精英分数（用于排序）
        self._elite_scores: Dict[str, float] = {}
        # 精英正交链（Gram-Schmidt 后，用于 ortho_ic 剥离）
        self._elite_ortho_chain: List[pd.DataFrame] = []
        # 正交链对应的因子 hash（剥离时跳过自身用）
        self._elite_ortho_hashes: List[str] = []

    # ------------------------------------------------------------------
    # 延迟初始化数据
    # ------------------------------------------------------------------
    def _ensure_data(self):
        """加载行情、forward returns、pool mask"""
        if self._fields is not None:
            return

        start_dt = pd.to_datetime(self.config.start_date)
        end_dt = pd.to_datetime(self.config.end_date)
        # holdout 终点：数据加载范围要覆盖 in-sample + holdout 全区间
        data_end = end_dt
        if getattr(self.config, "holdout_start_date", ""):
            he = pd.to_datetime(self.config.holdout_end_date or self.config.end_date)
            data_end = max(end_dt, he)
        # 包含前一年，确保 pool mask 在年初有成分股快照
        years = list(range(start_dt.year - 1, data_end.year + 1))

        t0 = time.time()
        fields = load_all_field_matrices(years)
        logger.info(f"[FitnessEvaluator] 加载字段矩阵耗时 {time.time()-t0:.2f}s, 字段={len(fields)}个")
        if "close" not in fields:
            raise ValueError("close 字段缺失，无法评估因子")

        # 全区间引用（holdout 重算用：时序算子需要 holdout 前的 warmup 数据）
        self._fields_full = {k: v for k, v in fields.items()}
        close_full = fields["close"]
        if self.pool:
            mask_full = build_index_membership_matrix(
                self.pool, years, close_full.index, sorted(close_full.columns))
            self._close_full = apply_pool_mask(close_full, mask_full)
            self._pool_mask_full = mask_full
        else:
            self._close_full = close_full
            self._pool_mask_full = None

        self._fields = fields
        self._close = fields["close"]

        # 截取时间区间
        self._close = self._close.loc[start_dt:end_dt]
        for k in list(self._fields.keys()):
            self._fields[k] = self._fields[k].loc[start_dt:end_dt]

        self._trade_dates = self._close.index
        self._all_symbols = sorted(self._close.columns.tolist())

        # 构建 pool mask（in-sample 区间）
        if self.pool:
            t1 = time.time()
            mask = build_index_membership_matrix(
                self.pool, years, self._trade_dates, self._all_symbols
            )
            self._pool_mask = mask
            self._close = apply_pool_mask(self._close, mask)
            # pool 列裁剪：只保留历史上曾入池的 symbol（约 370 列 vs 全市场 5500+ 列）
            pool_cols = mask.any(axis=0)
            self._pool_columns = [c for c in mask.columns if pool_cols[c]]
            logger.info(
                f"[FitnessEvaluator] pool mask 构建耗时 {time.time()-t1:.2f}s, "
                f"pool columns={len(self._pool_columns)}"
            )
        else:
            self._pool_mask = None
            self._pool_columns = None

        # 预计算 forward returns
        if self.config.eval_cache_forward_returns:
            t2 = time.time()
            periods = [self.horizon]
            # 同时算邻近 horizon 做 consistency 评估
            if self.horizon <= 5:
                periods.extend([max(1, self.horizon - 2), self.horizon + 5])
            elif self.horizon <= 20:
                periods.extend([self.horizon - 5, self.horizon + 10])
            else:
                periods.extend([self.horizon - 10, self.horizon + 20])
            periods = sorted(set(periods))
            self._forward_returns = {}
            for p in periods:
                self._forward_returns[p] = self._close.shift(-p) / self._close - 1.0
            logger.info(
                f"[FitnessEvaluator] forward returns 预计算耗时 {time.time()-t2:.2f}s, "
                f"periods={periods}"
            )
        else:
            self._forward_returns = None

    # ------------------------------------------------------------------
    # 因子矩阵裁剪（列优化：只保留 pool 列）
    # ------------------------------------------------------------------
    def _trim_columns(self, matrix: pd.DataFrame) -> pd.DataFrame:
        """裁剪到 pool 出现过的列，大幅加速后续矩阵运算"""
        if self._pool_columns is None:
            return matrix
        keep = [c for c in self._pool_columns if c in matrix.columns]
        return matrix[keep]

    # ------------------------------------------------------------------
    # 计算因子矩阵
    # ------------------------------------------------------------------
    def compute_factor_matrix(self, genome: FactorGenome) -> Optional[pd.DataFrame]:
        """计算因子矩阵"""
        self._ensure_data()
        try:
            if genome.type == "code":
                from alphalab.alphaminer.code import build_code_input, CodeExecutor
                df_input = build_code_input(self._fields)
                executor = CodeExecutor()
                series = executor.execute(genome.expression, df_input)
                matrix = series.unstack(level="symbol")
            else:
                # 表达式因子
                matrix = self.analyzer.engine.eval(genome.expression, self._fields)

            # 应用 pool mask
            if self._pool_mask is not None:
                matrix = apply_pool_mask(matrix, self._pool_mask)

            # 截取时间
            start_dt = pd.to_datetime(self.config.start_date)
            end_dt = pd.to_datetime(self.config.end_date)
            matrix = matrix.loc[start_dt:end_dt]

            # 列裁剪加速
            matrix = self._trim_columns(matrix)
            return matrix
        except Exception as e:
            logger.warning(f"[compute_factor_matrix] 失败: {genome.expression[:60]}... | {e}")
            return None

    # ------------------------------------------------------------------
    # 核心评估
    # ------------------------------------------------------------------
    def evaluate(self, genome: FactorGenome) -> FactorFitness:
        """完整评估一个因子，返回多目标 fitness（v2）"""
        self._ensure_data()

        # 1. 计算因子矩阵
        factor = self.compute_factor_matrix(genome)
        if factor is None or factor.empty:
            return FactorFitness()

        genome.factor_matrix = factor

        # 2. NaN 比例（基于 pool 内有效数据）
        if self._pool_mask is not None:
            mask_aligned = self._pool_mask.reindex(
                index=factor.index, columns=factor.columns
            ).fillna(False)
            pool_values = factor.values[mask_aligned.values]
            pool_total = len(pool_values)
            pool_nan = int(np.isnan(pool_values).sum()) if pool_total > 0 else 0
            nan_ratio = pool_nan / max(pool_total, 1)
        else:
            nan_ratio = float(factor.isna().sum().sum()) / max(factor.size, 1)
        if nan_ratio > self.config.max_nan_ratio:
            return FactorFitness(nan_ratio=nan_ratio, evaluated=True)

        # 3. IC 分析（原始指标，粗筛）
        h = self.horizon
        if self._forward_returns and h in self._forward_returns:
            forward = self._forward_returns[h]
        else:
            forward = self._close.shift(-h) / self._close - 1.0

        daily_ic = self.analyzer.compute_ic(factor, forward)
        ic_report = self.analyzer.build_ic_report(daily_ic, genome.expression, h)
        quant_report = self.analyzer.compute_quantile_returns(factor, forward)

        # 4. 换手率
        turnover = self._compute_turnover(factor)

        # 5. 与精英池相关性（原始矩阵，novelty 用；跳过自身）
        max_corr = self._compute_max_corr_with_elite(factor, skip_self_hash=genome.hash)

        # 6. IC 一致性（多 horizon）
        ic_consistency = self._compute_ic_consistency(factor)

        fitness = FactorFitness(
            mean_rank_ic=ic_report.mean_rank_ic,
            rank_icir=ic_report.rank_icir,
            rank_ic_positive_rate=ic_report.rank_positive_rate,
            mean_ic=ic_report.mean_ic,
            ic_positive_rate=ic_report.ic_positive_rate,
            monotonicity=quant_report.monotonicity_score,
            step_ratio=quant_report.step_ratio,
            top_minus_bottom_annual=quant_report.top_minus_bottom_annual,
            turnover=turnover,
            max_corr_with_pool=max_corr,
            ic_consistency=ic_consistency,
            nan_ratio=nan_ratio,
            observations=ic_report.observations,
            evaluated=True,
        )

        # 7. 正交化评估：对精英链剥离后的独立 IC（核心指标）
        if self._elite_ortho_chain:
            try:
                ortho_ic, ortho_icir = self._compute_ortho_metrics(
                    factor, forward, skip_self_hash=genome.hash
                )
                fitness.ortho_ic = ortho_ic
                fitness.ortho_icir = ortho_icir
                fitness.ortho_evaluated = True
            except Exception as e:
                logger.debug(f"[ortho] 正交化评估失败（退化为原始 IC）: {e}")

        # 7.5 holdout 样本外验证门：独立区间复测 ortho IC
        # （挖子在 in-sample，收子在 out-of-sample —— 防过拟合入池）
        if getattr(self.config, "holdout_start_date", ""):
            try:
                fitness.holdout_ortho_ic = self._compute_holdout_ortho_ic(
                    genome, factor)
                fitness.holdout_evaluated = True
            except Exception as e:
                logger.debug(f"[holdout] 评估失败（跳过该门）: {e}")

        # 8. 可交易性：多空年化 − 换手 × 单位成本
        fitness._tradability = (
            quant_report.top_minus_bottom_annual
            - turnover * self.config.tradability_cost
        )

        genome.fitness = fitness
        return fitness

    # ------------------------------------------------------------------
    # 向量化截面剥离
    # ------------------------------------------------------------------
    @staticmethod
    def _strip(f: pd.DataFrame, e: pd.DataFrame) -> pd.DataFrame:
        """
        从 f 中剥离 e 的截面信息，返回残差。

        逐日截面回归：beta_t = cov(f_t, e_t) / var(e_t)
        残差 = f − beta · e（e 为 NaN 的位置不剥离）

        全矩阵向量化，无 Python 循环。
        """
        common_dates = f.index.intersection(e.index)
        common_cols = f.columns.intersection(e.columns)
        if len(common_dates) < 5 or len(common_cols) < 5:
            return f

        fa = f.loc[common_dates, common_cols]
        ea = e.loc[common_dates, common_cols]

        # 截面中心化
        f_c = fa.sub(fa.mean(axis=1), axis=0)
        e_c = ea.sub(ea.mean(axis=1), axis=0)

        # 逐日 beta（只统计双方都有值的单元格）
        cov = (f_c * e_c).sum(axis=1)
        var = (e_c ** 2).sum(axis=1)
        beta = (cov / var.replace(0, np.nan)).fillna(0.0)

        # 贡献项：beta · e，e 缺失处贡献为 0（不剥离）
        contribution = ea.mul(beta, axis=0).fillna(0.0)
        residual = fa - contribution

        # 写回（保持 f 其他日期/列不变）
        f = f.copy()
        f.loc[common_dates, common_cols] = residual
        return f

    def _compute_ortho_metrics(
        self, factor: pd.DataFrame, forward: pd.DataFrame, skip_self_hash: Optional[str] = None
    ) -> Tuple[float, float]:
        """
        计算正交化后独立 IC / ICIR。

        候选因子对整条精英正交链逐个剥离，残差的 IC 即增量信息。
        skip_self_hash: 若候选本身在精英池中，跳过其自身的正交分量，
        避免自我剥离导致 ortho_ic 归零。
        """
        residual = factor
        for h, ortho_e in zip(self._elite_ortho_hashes, self._elite_ortho_chain):
            if skip_self_hash is not None and h == skip_self_hash:
                continue
            residual = self._strip(residual, ortho_e)

        # 残差 IC（用与原始 IC 相同的计算方式）
        daily_ic = self.analyzer.compute_ic(residual, forward)
        valid = daily_ic.dropna(subset=["rank_ic"])
        if len(valid) < 10:
            return 0.0, 0.0

        ortho_ic = float(valid["rank_ic"].mean())
        std = float(valid["rank_ic"].std())
        ortho_icir = ortho_ic / std if std > 0 else 0.0
        return ortho_ic, ortho_icir

    # ------------------------------------------------------------------
    # Holdout 样本外验证（防 in-sample 过拟合入池）
    # ------------------------------------------------------------------
    def _compute_holdout_ortho_ic(self, genome: FactorGenome,
                                  in_sample_factor: pd.DataFrame) -> float:
        """
        在 holdout 区间独立复测因子的 ortho IC。

        关键细节：
        1. 因子矩阵在 holdout 区间【重算】（不能直接切 in-sample 矩阵——
           时序算子需要 warmup，切片会把窗口边界算错）；
        2. 精英链分量同样映射到 holdout 区间做剥离；
        3. 返回 holdout 区间残差的 rank IC 均值。
        """
        hs = pd.to_datetime(self.config.holdout_start_date)
        he = pd.to_datetime(self.config.holdout_end_date or self.config.end_date)

        # 1. holdout 区间因子矩阵（重算，含 mask）
        if genome.type == "code":
            # code 型因子暂不支持 holdout 重算，返回 0（不拦）
            return 0.0
        raw = self.analyzer.engine.eval(genome.expression, self._fields_full)
        # 全区间 pool mask（覆盖 holdout；in-sample mask 的行索引不含 holdout 日期）
        if self._pool_mask_full is not None:
            raw = apply_pool_mask(raw, self._pool_mask_full)
        factor_h = raw.loc[hs:he]
        if factor_h.empty or factor_h.notna().sum().sum() < 100:
            return 0.0

        # 2. holdout forward returns
        close_h = self._close_full.loc[hs:he]
        forward_h = close_h.shift(-self.horizon) / close_h - 1.0

        # 3. 精英链剥离（映射到 holdout 区间）
        residual = factor_h
        for h, ortho_e in zip(self._elite_ortho_hashes, self._elite_ortho_chain):
            if h == genome.hash:
                continue
            e_h = ortho_e.loc[hs:he]
            # 对齐列
            common_cols = residual.columns.intersection(e_h.columns)
            residual = self._strip(residual[common_cols], e_h[common_cols])

        daily_ic = self.analyzer.compute_ic(residual, forward_h)
        valid = daily_ic.dropna(subset=["rank_ic"])
        if len(valid) < 10:
            return 0.0
        return float(valid["rank_ic"].mean())

    # ------------------------------------------------------------------
    # 换手率
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_turnover(factor: pd.DataFrame) -> float:
        """
        因子换手率：持仓排名变化的日均比例。
        用 rank 的前 20% 作为多头持仓的近似。
        """
        ranks = factor.rank(axis=1, pct=True, na_option="keep")
        top_n = ranks >= 0.8  # 多头持仓
        changes = top_n.astype(float).diff().abs()
        daily_holdings = top_n.sum(axis=1)
        daily_changes = changes.sum(axis=1)
        valid = daily_holdings > 0
        if valid.sum() == 0:
            return 1.0
        daily_turnover = (daily_changes[valid] / daily_holdings[valid]).mean()
        return float(daily_turnover)

    # ------------------------------------------------------------------
    # 与精英池相关性（novelty 指标）
    # ------------------------------------------------------------------
    def _compute_max_corr_with_elite(
        self, factor: pd.DataFrame, skip_self_hash: Optional[str] = None
    ) -> float:
        """计算因子与精英池所有因子的最大截面相关性（原始矩阵）

        skip_self_hash: 跳过因子自身（若它已在精英池中，
        与自己相关恒为 1.0，会误杀 novelty 指标）。
        """
        if not self._elite_matrices:
            return 0.0

        max_corr = 0.0
        # 采样部分日期加速
        n_dates = len(factor.index)
        sample_n = min(self.config.corr_eval_sample, n_dates)
        if sample_n < n_dates:
            sampled_dates = np.random.choice(n_dates, sample_n, replace=False)
            sampled_dates.sort()
            factor_sampled = factor.iloc[sampled_dates]
        else:
            factor_sampled = factor

        for elite_name, elite_mat in self._elite_matrices.items():
            if skip_self_hash is not None and elite_name == skip_self_hash:
                continue
            common_dates = factor_sampled.index.intersection(elite_mat.index)
            common_cols = factor_sampled.columns.intersection(elite_mat.columns)
            if len(common_dates) < 10 or len(common_cols) < 10:
                continue
            f = factor_sampled.loc[common_dates, common_cols]
            e = elite_mat.loc[common_dates, common_cols]

            # 截面 Spearman 相关，取均值
            f_ranked = f.rank(axis=1, pct=True)
            e_ranked = e.rank(axis=1, pct=True)
            f_c = f_ranked.sub(f_ranked.mean(axis=1), axis=0)
            e_c = e_ranked.sub(e_ranked.mean(axis=1), axis=0)
            cov = (f_c * e_c).sum(axis=1)
            f_std = (f_c ** 2).sum(axis=1).pow(0.5)
            e_std = (e_c ** 2).sum(axis=1).pow(0.5)
            corr_series = cov / (f_std * e_std).replace(0, np.nan)
            mean_corr = corr_series.mean()
            if not np.isnan(mean_corr) and abs(mean_corr) > abs(max_corr):
                max_corr = float(abs(mean_corr))

        return max_corr

    # ------------------------------------------------------------------
    # IC 一致性
    # ------------------------------------------------------------------
    def _compute_ic_consistency(self, factor: pd.DataFrame) -> float:
        """多 horizon IC 方向一致性"""
        if not self._forward_returns or len(self._forward_returns) <= 1:
            return 1.0

        ic_signs = []
        for h, forward in self._forward_returns.items():
            daily_ic = self.analyzer.compute_ic(factor, forward)
            valid_ic = daily_ic["rank_ic"].dropna()
            if len(valid_ic) < 10:
                continue
            ic_signs.append(np.sign(valid_ic.mean()))

        if len(ic_signs) <= 1:
            return 1.0

        positive = sum(1 for s in ic_signs if s > 0)
        negative = sum(1 for s in ic_signs if s < 0)
        return float(max(positive, negative) / len(ic_signs))

    # ------------------------------------------------------------------
    # 精英池管理
    # ------------------------------------------------------------------
    def set_elite_pool(self, elite_genomes: List[FactorGenome]):
        """更新精英池并重建正交链"""
        self._elite_matrices = {}
        self._elite_scores = {}
        for g in elite_genomes:
            if g.factor_matrix is not None:
                mat = self._trim_columns(g.factor_matrix)
                self._elite_matrices[g.hash] = mat
                self._elite_scores[g.hash] = g.fitness.score(self.weights)
        self._rebuild_elite_ortho_chain()

    def add_to_elite_pool(self, genome: FactorGenome):
        """添加一个因子到精英池（增量，重建链）"""
        if genome.factor_matrix is not None:
            mat = self._trim_columns(genome.factor_matrix)
            self._elite_matrices[genome.hash] = mat
            self._elite_scores[genome.hash] = genome.fitness.score(self.weights)
            self._rebuild_elite_ortho_chain()

    def _rebuild_elite_ortho_chain(self):
        """
        精英链内部 Gram-Schmidt 正交化。

        按 fitness 降序：分数最高的因子保留全部信息，
        后面的依次剥离前面已保留的信息。
        缓存正交链及对应 hash 供候选因子评估用。
        """
        t0 = time.time()
        ordered = sorted(
            self._elite_matrices.items(),
            key=lambda kv: -self._elite_scores.get(kv[0], 0.0),
        )
        chain = []
        hashes = []
        for h, mat in ordered:
            current = mat
            for prev_ortho in chain:
                current = self._strip(current, prev_ortho)
            chain.append(current)
            hashes.append(h)
        self._elite_ortho_chain = chain
        self._elite_ortho_hashes = hashes
        if chain:
            logger.info(
                f"[FitnessEvaluator] 精英正交链重建: {len(chain)} 个因子, "
                f"耗时 {time.time()-t0:.1f}s"
            )

    # ------------------------------------------------------------------
    # 批量评估
    # ------------------------------------------------------------------
    def evaluate_batch(self, genomes: List[FactorGenome]) -> List[FactorGenome]:
        """批量评估，返回通过门槛的因子"""
        results = []
        for g in genomes:
            fitness = self.evaluate(g)
            if fitness.passes_threshold(self.config):
                results.append(g)
        return results

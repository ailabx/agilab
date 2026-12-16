"""
单因子分析模块

支持：
1. 预计算因子（从 factors 宽表读取）
2. 因子表达式（从 daily_bars 实时计算）

输出：IC / Rank IC 序列、分层收益、多空利差、汇总指标
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import logging
import time

import numpy as np
import pandas as pd

from alphalab.config import DATALAKE_DIR
from alphalab.data.index_weight import apply_pool_mask, build_index_membership_matrix
from alphalab.data.pit_financials import PITSnapshot
from alphalab.data.storage import Storage
from alphalab.lab.factors.compute import FactorComputer
from alphalab.lab.factors.expression import ExpressionEngine


TRADING_DAYS_PER_YEAR = 252

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

def _timer(label):
    """上下文计时器"""
    start = time.time()
    def _elapsed():
        return time.time() - start
    return _elapsed


# ---------------------------------------------------------------------------
# 工具函数：长表 <-> 矩阵
# ---------------------------------------------------------------------------

def long_to_matrix(df: pd.DataFrame, date_col: str, symbol_col: str, value_col: str) -> pd.DataFrame:
    """长表转日期×symbol矩阵"""
    if df.empty:
        return pd.DataFrame()
    df = df[[date_col, symbol_col, value_col]].copy()
    df[date_col] = pd.to_datetime(df[date_col])
    return df.pivot(index=date_col, columns=symbol_col, values=value_col)


def load_factor_matrix(name: str, years: Sequence[int]) -> pd.DataFrame:
    """从 factor 宽表加载预计算因子矩阵"""
    parts = []
    for year in years:
        path = DATALAKE_DIR / "parquet" / "factors" / f"year={year}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        if name not in df.columns:
            continue
        parts.append(df[["symbol", "trade_date", name]])
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    return long_to_matrix(df, "trade_date", "symbol", name)


def load_bars_matrices(years: Sequence[int]) -> Dict[str, pd.DataFrame]:
    """加载行情矩阵（后复权价）"""
    storage = Storage()
    parts = []
    for year in years:
        df = storage.load_daily(year)
        if not df.empty:
            parts.append(df)
    if not parts:
        return {}
    df = pd.concat(parts, ignore_index=True)
    df["trade_date"] = pd.to_datetime(df["trade_date"])

    matrices = {}
    for col in ["open", "high", "low", "close", "volume", "factor", "amount"]:
        if col in df.columns:
            matrices[col] = long_to_matrix(df, "trade_date", "symbol", col)
    # 后复权
    if "factor" in matrices:
        matrices["close_hfq"] = matrices["close"] * matrices["factor"]
        matrices["open_hfq"] = matrices["open"] * matrices["factor"]
        matrices["high_hfq"] = matrices["high"] * matrices["factor"]
        matrices["low_hfq"] = matrices["low"] * matrices["factor"]
    return matrices


def load_all_field_matrices(years: Sequence[int]) -> Dict[str, pd.DataFrame]:
    """
    从 factor 宽表加载所有字段矩阵（行情 + PIT 财务）。
    这些字段是在盘后预计算时写入宽表的，避免运行时重复查询 PIT。
    """
    return load_field_matrices(years)


def load_field_matrices(
    years: Sequence[int],
    fields: Optional[Sequence[str]] = None,
    cache_dir: Optional[Path] = None,
    use_cache: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    按需加载字段矩阵，并支持本地磁盘缓存。

    Parameters
    ----------
    years: 需要加载的年份列表。
    fields: 需要加载的字段名列表；为 None 时加载全部字段。
    cache_dir: 缓存目录，默认 DATALAKE_DIR/cache/field_matrices。
    use_cache: 是否使用缓存。

    Returns
    -------
    字段名 -> 日期×symbol 矩阵的字典。
    """
    cache_dir = cache_dir or (DATALAKE_DIR / "cache" / "field_matrices")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    years = tuple(sorted(set(years)))
    fields = tuple(sorted(set(fields))) if fields else None
    cache_key = f"years_{'_'.join(map(str, years))}_fields_{'_'.join(fields) if fields else 'all'}"
    cache_file = cache_dir / f"{cache_key}.pkl"

    if use_cache and cache_file.exists():
        try:
            import pickle
            with open(cache_file, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            logger.warning(f"缓存读取失败 {cache_file}: {e}")

    matrices: Dict[str, pd.DataFrame] = {}
    for year in years:
        path = DATALAKE_DIR / "parquet" / "factors" / f"year={year}.parquet"
        if not path.exists():
            continue
        read_cols = None
        if fields:
            # 始终读取定位列
            read_cols = ["symbol", "trade_date"] + [c for c in fields if c != "symbol" and c != "trade_date"]
        try:
            df = pd.read_parquet(path, columns=read_cols) if read_cols is not None else pd.read_parquet(path)
        except Exception:
            # 列不存在则回退到全读
            df = pd.read_parquet(path)
        if df.empty:
            continue
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        cols = [c for c in df.columns if c not in ["symbol", "trade_date"]]
        if fields:
            cols = [c for c in cols if c in fields]
        for col in cols:
            mat = long_to_matrix(df, "trade_date", "symbol", col)
            if col not in matrices:
                matrices[col] = mat
            else:
                matrices[col] = pd.concat([matrices[col], mat])

    if use_cache:
        try:
            import pickle
            with open(cache_file, "wb") as f:
                pickle.dump(matrices, f)
        except Exception as e:
            logger.warning(f"缓存写入失败 {cache_file}: {e}")

    return matrices


def load_financial_matrices(years: Sequence[int], trade_dates: Sequence[pd.Timestamp]) -> Dict[str, pd.DataFrame]:
    """加载 PIT 财务字段矩阵（按交易日批量查询）"""
    snapshot = PITSnapshot()
    trade_dates_idx = pd.DatetimeIndex(sorted(set(trade_dates)))
    snap = snapshot.at_trade_dates(trade_dates_idx)
    if snap.empty:
        return {}

    # 把 cutoff 重命名为 trade_date
    snap = snap.rename(columns={"cutoff": "trade_date"})
    financial_cols = [c for c in snap.columns if c not in ["symbol", "trade_date"]]
    matrices = {}
    for col in financial_cols:
        matrices[col] = long_to_matrix(snap, "trade_date", "symbol", col)
    return matrices


# ---------------------------------------------------------------------------
# 核心分析类
# ---------------------------------------------------------------------------

@dataclass
class ICReport:
    """单因子 IC 评估报告"""

    factor_name: str
    period: int
    observations: int
    mean_ic: float
    ic_std: float
    icir: float
    annualized_icir: float
    ic_t_stat: float
    ic_p_value: float
    ic_positive_rate: float
    mean_rank_ic: float
    rank_ic_std: float
    rank_icir: float
    annualized_rank_icir: float
    rank_t_stat: float
    rank_p_value: float
    rank_positive_rate: float
    skewness: float
    kurtosis: float


@dataclass
class QuantileReport:
    """分层收益报告"""

    quantile_returns: pd.DataFrame
    long_short_cum: pd.Series
    top_minus_bottom_annual: float
    monotonicity_score: float
    step_ratio: float


@dataclass
class FactorAnalysisReport:
    """完整因子分析报告"""

    factor_name: str
    expression: str
    periods: Tuple[int, ...]
    start: pd.Timestamp
    end: pd.Timestamp
    ic_reports: Dict[int, ICReport]
    quantile_reports: Dict[int, QuantileReport]
    daily_ic: pd.DataFrame = field(default_factory=pd.DataFrame)


class FactorAnalyzer:
    """单因子分析器"""

    def __init__(self, quantiles: int = 5, min_obs: int = 30):
        self.quantiles = quantiles
        self.min_obs = min_obs
        self.engine = ExpressionEngine()
        self._cache: Dict[Tuple[int, ...], Dict[str, pd.DataFrame]] = {}
        self._pool_mask: Dict[str, pd.DataFrame] = {}

    def _load_bars_cached(self, years: Sequence[int]) -> Dict[str, pd.DataFrame]:
        """带缓存的行情加载"""
        key = tuple(sorted(years))
        if key not in self._cache:
            t0 = time.time()
            self._cache[key] = load_bars_matrices(years)
            logger.info(f"[_load_bars_cached] 缓存未命中，加载耗时 {time.time()-t0:.3f}s")
        return self._cache[key]

    def _load_fields_cached(self, years: Sequence[int]) -> Dict[str, pd.DataFrame]:
        """带缓存的 factor 宽表字段加载（含行情 + PIT 财务）"""
        key = ("fields", tuple(sorted(years)))
        if key not in self._cache:
            t0 = time.time()
            self._cache[key] = load_all_field_matrices(years)
            logger.info(f"[_load_fields_cached] 缓存未命中，加载耗时 {time.time()-t0:.3f}s")
        return self._cache[key]

    def load_factor(self, expr: str, years: Sequence[int], trade_dates: Optional[pd.DatetimeIndex] = None) -> pd.DataFrame:
        """加载因子矩阵：支持预计算因子名或表达式"""
        t0 = time.time()
        # 1. 先尝试预计算因子
        matrix = load_factor_matrix(expr, years)
        if not matrix.empty:
            logger.info(f"[load_factor] 预计算因子 {expr} 加载耗时 {time.time()-t0:.3f}s")
            return matrix

        # 2. 从 factor 宽表加载所有字段矩阵（行情 + PIT 财务，盘后预计算）
        t1 = time.time()
        matrices = self._load_fields_cached(years)
        logger.info(f"[load_factor] load_all_field_matrices 耗时 {time.time()-t1:.3f}s")
        if not matrices:
            raise ValueError(f"无法加载因子 {expr}：无预计算数据且无行情数据")

        # 注入表达式引擎
        result = self.engine.eval(expr, matrices)
        logger.info(f"[load_factor] 表达式 {expr} 总耗时 {time.time()-t0:.3f}s")
        return result

    def load_code_factor(self, code: str, years: Sequence[int]) -> pd.DataFrame:
        """
        执行代码生成因子，返回因子矩阵。

        Args:
            code: 包含完整函数定义的 Python 代码字符串
            years: 需要覆盖的年份

        Returns:
            date x symbol 的 factor 矩阵
        """
        from alphalab.alphaminer.code import CodeExecutor, build_code_input

        t0 = time.time()
        matrices = self._load_fields_cached(years)
        if not matrices:
            raise ValueError("无法加载代码因子：无预计算字段数据")

        # 构造输入 DataFrame
        df = build_code_input(matrices)

        # 沙箱执行
        executor = CodeExecutor()
        series = executor.execute(code, df)

        # 转成 date x symbol 矩阵
        result = series.unstack(level="symbol")
        logger.info(f"[load_code_factor] 代码因子执行耗时 {time.time()-t0:.3f}s")
        return result

    def compute_forward_returns(self, close: pd.DataFrame, periods: Sequence[int]) -> Dict[int, pd.DataFrame]:
        """计算未来收益矩阵"""
        forward = {}
        for p in periods:
            forward[p] = close.shift(-p) / close - 1.0
        return forward

    def compute_ic(
        self,
        factor: pd.DataFrame,
        forward_returns: pd.DataFrame,
    ) -> pd.DataFrame:
        """计算每日 IC 和 Rank IC（向量化实现）"""
        aligned_f = factor.align(forward_returns, join="inner", axis=0)[0]
        aligned_r = forward_returns.loc[aligned_f.index]

        # 对齐列
        common_cols = aligned_f.columns.intersection(aligned_r.columns)
        aligned_f = aligned_f[common_cols]
        aligned_r = aligned_r[common_cols]

        # 有效观测数
        f_valid = aligned_f.notna()
        r_valid = aligned_r.notna()
        valid_count = (f_valid & r_valid).sum(axis=1)

        # Pearson 相关系数：逐行
        f_mean = aligned_f.mean(axis=1)
        r_mean = aligned_r.mean(axis=1)
        f_centered = aligned_f.sub(f_mean, axis=0)
        r_centered = aligned_r.sub(r_mean, axis=0)
        cov = (f_centered * r_centered).sum(axis=1)
        f_std = (f_centered ** 2).sum(axis=1).pow(0.5)
        r_std = (r_centered ** 2).sum(axis=1).pow(0.5)
        pearson = cov / (f_std * r_std)

        # Spearman：逐行 rank 相关
        rank_f = aligned_f.rank(axis=1, pct=False, na_option="keep")
        rank_r = aligned_r.rank(axis=1, pct=False, na_option="keep")
        rf_mean = rank_f.mean(axis=1)
        rr_mean = rank_r.mean(axis=1)
        rf_centered = rank_f.sub(rf_mean, axis=0)
        rr_centered = rank_r.sub(rr_mean, axis=0)
        cov_rank = (rf_centered * rr_centered).sum(axis=1)
        rf_std = (rf_centered ** 2).sum(axis=1).pow(0.5)
        rr_std = (rr_centered ** 2).sum(axis=1).pow(0.5)
        spearman = cov_rank / (rf_std * rr_std)

        # 不足 min_obs 的日期设为 NaN
        mask = valid_count < self.min_obs
        pearson[mask] = np.nan
        spearman[mask] = np.nan

        return pd.DataFrame({
            "ic": pearson,
            "rank_ic": spearman,
            "count": valid_count,
        }, index=aligned_f.index).rename_axis("date").reset_index()

    def compute_quantile_returns(
        self,
        factor: pd.DataFrame,
        forward_returns: pd.DataFrame,
    ) -> QuantileReport:
        """分层收益分析（向量化实现）"""
        aligned_f = factor.align(forward_returns, join="inner", axis=0)[0]
        aligned_r = forward_returns.loc[aligned_f.index]

        # 对齐列
        common_cols = aligned_f.columns.intersection(aligned_r.columns)
        aligned_f = aligned_f[common_cols]
        aligned_r = aligned_r[common_cols]

        # 每日分五层
        labels = aligned_f.rank(axis=1, pct=True)
        labels = np.ceil(labels * self.quantiles).clip(1, self.quantiles)

        # 过滤有效样本数不足的日期
        valid_count = aligned_f.notna().sum(axis=1)
        valid_mask = valid_count >= self.min_obs

        rows = []
        for q in range(1, self.quantiles + 1):
            mask = (labels == q) & valid_mask.values[:, None] & aligned_r.notna()
            daily_sum = (aligned_r * mask).sum(axis=1)
            daily_count = mask.sum(axis=1)
            avg_ret = daily_sum / daily_count.replace(0, np.nan)
            for date, ret in avg_ret.items():
                if not np.isnan(ret):
                    rows.append({"date": date, "quantile": q, "return": ret})

        quantile_df = pd.DataFrame(rows)
        if quantile_df.empty:
            return QuantileReport(
                quantile_returns=pd.DataFrame(),
                long_short_cum=pd.Series(dtype=float),
                top_minus_bottom_annual=0.0,
                monotonicity_score=0.0,
                step_ratio=0.0,
            )

        # 各层平均收益
        mean_returns = quantile_df.groupby("quantile")["return"].mean()

        # 多空收益 = top - bottom
        top_ret = mean_returns.iloc[-1]
        bottom_ret = mean_returns.iloc[0]

        # 单调性得分
        quantile_index = np.arange(1, self.quantiles + 1)
        monotonicity = pd.Series(quantile_index).corr(pd.Series(mean_returns.values))
        if pd.isna(monotonicity):
            monotonicity = 0.0

        # 步长递增比例
        steps = [mean_returns.iloc[i + 1] > mean_returns.iloc[i] for i in range(self.quantiles - 1)]
        step_ratio = sum(steps) / len(steps)

        # 多空累计净值
        long_short = quantile_df[quantile_df["quantile"] == self.quantiles].set_index("date")["return"] - \
                     quantile_df[quantile_df["quantile"] == 1].set_index("date")["return"]
        long_short_cum = (1 + long_short).cumprod()

        return QuantileReport(
            quantile_returns=quantile_df,
            long_short_cum=long_short_cum,
            top_minus_bottom_annual=(top_ret - bottom_ret) * TRADING_DAYS_PER_YEAR,
            monotonicity_score=float(monotonicity),
            step_ratio=float(step_ratio),
        )

    def build_ic_report(self, daily_ic: pd.DataFrame, factor_name: str, period: int) -> ICReport:
        """由每日 IC 生成汇总报告"""
        valid = daily_ic.dropna(subset=["ic", "rank_ic"])
        ic = valid["ic"].to_numpy()
        rank_ic = valid["rank_ic"].to_numpy()
        T = len(ic)

        def _report(series: np.ndarray, rank_series: np.ndarray) -> ICReport:
            mean_ic = float(np.mean(series))
            std_ic = float(np.std(series, ddof=1)) if T > 1 else np.nan
            icir = mean_ic / std_ic if std_ic and std_ic > 0 else np.nan
            t_stat = mean_ic / (std_ic / np.sqrt(T)) if std_ic and std_ic > 0 else np.nan

            mean_rank = float(np.mean(rank_series))
            std_rank = float(np.std(rank_series, ddof=1)) if T > 1 else np.nan
            rank_icir = mean_rank / std_rank if std_rank and std_rank > 0 else np.nan
            rank_t = mean_rank / (std_rank / np.sqrt(T)) if std_rank and std_rank > 0 else np.nan

            from scipy import stats

            return ICReport(
                factor_name=factor_name,
                period=period,
                observations=T,
                mean_ic=mean_ic,
                ic_std=std_ic,
                icir=icir,
                annualized_icir=icir * np.sqrt(TRADING_DAYS_PER_YEAR),
                ic_t_stat=t_stat,
                ic_p_value=stats.t.sf(abs(t_stat), T - 1) * 2 if T > 1 else np.nan,
                ic_positive_rate=float(np.mean(series > 0)),
                mean_rank_ic=mean_rank,
                rank_ic_std=std_rank,
                rank_icir=rank_icir,
                annualized_rank_icir=rank_icir * np.sqrt(TRADING_DAYS_PER_YEAR),
                rank_t_stat=rank_t,
                rank_p_value=stats.t.sf(abs(rank_t), T - 1) * 2 if T > 1 else np.nan,
                rank_positive_rate=float(np.mean(rank_series > 0)),
                skewness=float(stats.skew(rank_series)) if T > 2 else np.nan,
                kurtosis=float(stats.kurtosis(rank_series)) if T > 3 else np.nan,
            )

        return _report(ic, rank_ic)

    def _load_pool_mask(
        self,
        pool: str,
        years: Sequence[int],
        trade_dates: pd.DatetimeIndex,
        all_symbols: Sequence[str],
    ) -> pd.DataFrame:
        """加载并缓存指数成分股 mask"""
        if pool not in self._pool_mask:
            self._pool_mask[pool] = build_index_membership_matrix(pool, years, trade_dates, all_symbols)
        return self._pool_mask[pool]

    def analyze(
        self,
        expression: str,
        start: str,
        end: str,
        periods: Sequence[int] = (1, 5, 10, 20),
        pool: Optional[str] = None,
        code: Optional[str] = None,
    ) -> FactorAnalysisReport:
        """完整分析入口"""
        t0 = time.time()
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end)
        years = list(range(start_dt.year, end_dt.year + 1))
        logger.info(f"[analyze] 分析区间 {start}~{end} 年份 {years} pool={pool}")

        # 加载宽表所有字段（行情 + PIT 财务，close 已经是后复权）
        t1 = time.time()
        fields = self._load_fields_cached(years)
        if "close" not in fields:
            raise ValueError("收盘价数据缺失")
        close = fields["close"]
        logger.info(f"[analyze] 加载宽表字段耗时 {time.time()-t1:.3f}s")

        # 加载因子（表达式或代码）
        if code is not None:
            factor = self.load_code_factor(code, years)
        else:
            factor = self.load_factor(expression, years)
        if factor.empty:
            raise ValueError(f"因子 {expression} 无数据")

        # 应用 pool mask
        if pool:
            t_pool = time.time()
            all_symbols = factor.columns.union(close.columns)
            trade_dates = close.index
            mask = self._load_pool_mask(pool, years, trade_dates, all_symbols)
            close = apply_pool_mask(close, mask)
            factor = apply_pool_mask(factor, mask)
            logger.info(f"[analyze] 应用 pool mask 耗时 {time.time()-t_pool:.3f}s")

        # 截取时间区间
        factor = factor.loc[start_dt:end_dt]
        close = close.loc[start_dt:end_dt]
        logger.info(f"[analyze] factor shape={factor.shape}, close shape={close.shape}")

        # 未来收益
        t3 = time.time()
        forward = self.compute_forward_returns(close, periods)
        logger.info(f"[analyze] 计算未来收益耗时 {time.time()-t3:.3f}s")

        # IC 分析
        ic_reports = {}
        quantile_reports = {}
        daily_ic_parts = []
        t4 = time.time()
        for p in periods:
            tp0 = time.time()
            daily_ic = self.compute_ic(factor, forward[p])
            daily_ic["period"] = p
            daily_ic_parts.append(daily_ic)
            ic_reports[p] = self.build_ic_report(daily_ic, expression, p)
            quantile_reports[p] = self.compute_quantile_returns(factor, forward[p])
            logger.info(f"[analyze] period={p} IC+分层 耗时 {time.time()-tp0:.3f}s")
        logger.info(f"[analyze] 全部 period 分析耗时 {time.time()-t4:.3f}s")

        return FactorAnalysisReport(
            factor_name=expression,
            expression=expression,
            periods=tuple(periods),
            start=start_dt,
            end=end_dt,
            ic_reports=ic_reports,
            quantile_reports=quantile_reports,
            daily_ic=pd.concat(daily_ic_parts).reset_index(),
        )


def analyze_factor(expression: str, start: str, end: str, quantiles: int = 5, periods: Sequence[int] = (1, 5, 10, 20), pool: Optional[str] = None) -> FactorAnalysisReport:
    """便捷入口"""
    analyzer = FactorAnalyzer(quantiles=quantiles, min_obs=30)
    return analyzer.analyze(expression, start, end, periods, pool=pool)

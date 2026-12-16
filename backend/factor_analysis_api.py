"""
单因子分析 API 封装
"""

from typing import Sequence

import pandas as pd

from alphalab.lab.factors.analysis import analyze_factor


def run_single_factor_analysis(
    expression: str,
    start: str,
    end: str | None = None,
    periods: Sequence[int] = (1, 5, 10, 20),
    quantiles: int = 5,
    **kwargs,
):
    """
    对单个因子/表达式进行完整分析，返回 JSON 可序列化结果。
    """
    from datetime import datetime

    if not start or pd.isna(start):
        raise ValueError("start 日期不能为空")

    if not end or (isinstance(end, str) and not end.strip()):
        end = datetime.now().strftime("%Y%m%d")

    # 统一日期格式：如果用户传的是 2023-01-01 也兼容
    start = str(start).replace("-", "")
    end = str(end).replace("-", "")

    pool = kwargs.get("pool")
    report = analyze_factor(expression, start, end, quantiles=int(quantiles), periods=periods, pool=pool)

    # IC 汇总
    ic_summary = {}
    for p, r in report.ic_reports.items():
        ic_summary[str(p)] = {
            "mean_ic": round(r.mean_ic, 4),
            "ic_std": round(r.ic_std, 4),
            "icir": round(r.icir, 4),
            "annualized_icir": round(r.annualized_icir, 4),
            "ic_positive_rate": round(r.ic_positive_rate, 4),
            "mean_rank_ic": round(r.mean_rank_ic, 4),
            "rank_icir": round(r.rank_icir, 4),
            "annualized_rank_icir": round(r.annualized_rank_icir, 4),
            "rank_positive_rate": round(r.rank_positive_rate, 4),
            "skewness": round(r.skewness, 4),
            "kurtosis": round(r.kurtosis, 4),
        }

    # 分层汇总
    quantile_summary = {}
    for p, qr in report.quantile_reports.items():
        quantile_summary[str(p)] = {
            "monotonicity_score": round(qr.monotonicity_score, 4),
            "step_ratio": round(qr.step_ratio, 4),
            "top_minus_bottom_annual": round(qr.top_minus_bottom_annual, 4),
        }

    # 每日 IC 序列（用于折线图）
    daily_ic = report.daily_ic.copy()
    daily_ic["date"] = daily_ic["date"].dt.strftime("%Y-%m-%d")
    daily_ic_records = daily_ic.replace({float("nan"): None}).to_dict(orient="records")

    # 分层收益净值（用于折线图）
    quantile_nav = {}
    for p, qr in report.quantile_reports.items():
        if not qr.quantile_returns.empty:
            df = qr.quantile_returns.copy()
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            quantile_nav[str(p)] = df.replace({float("nan"): None}).to_dict(orient="records")

    return {
        "factor": report.factor_name,
        "expression": report.expression,
        "start": report.start.strftime("%Y-%m-%d"),
        "end": report.end.strftime("%Y-%m-%d"),
        "periods": list(report.periods),
        "ic_summary": ic_summary,
        "quantile_summary": quantile_summary,
        "daily_ic": daily_ic_records,
        "quantile_nav": quantile_nav,
    }

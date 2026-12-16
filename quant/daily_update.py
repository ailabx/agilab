"""每日一键更新脚本

流程：增量更新数据 → 跑 strategies/ 下所有策略 → 生成各策略 reports/<策略名>.html
      → 生成综合对比 reports/all.html → 跑 lab 对照实验 reports/lab_通信归因.html

默认参数（无参数运行即用默认）：
- 数据起始：20200101（增量下载只补缺口，不会重下已有数据）
- 遍历 strategies/ 下所有 *.toml 策略（自动识别 signal/static）
- 输出：reports/<策略名>.html 以及 reports/all.html（综合对比）

lab 对照（strategies/lab/）是变量隔离实验格，不属于候选策略：
- 每日自动跑 2×2 通信归因矩阵，出 reports/lab_通信归因.html（合并归因页）
- **四格各出一份完整单策略报告**：reports/lab_<机制>_<含/去通信>.html
- lab 内的格子**不进** all.html 主对比，避免过渡配置污染策略清单
- 现役两格（v11 / v11_plus）直接复用主流程结果，只多渲染 HTML、不重复回测

用法：
    python daily_update.py                # 默认：更新数据 + 跑所有策略 + 报告 + lab 对照
    python daily_update.py --start 20200101 --end 20261231
    python daily_update.py --no-data      # 跳过数据下载，只重跑策略和报告
    python daily_update.py --no-lab       # 跳过 lab 对照实验
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import pandas as pd

from tushare_utils import (
    set_token,
    download_all_etf,
    download_all,
    save_nav,
    ETF_POOL,
    INDUSTRY_ETF_POOL,
    FUND_POOL,
)
from engine import run_toml, STRATEGIES_DIR, load_strategy_config, strategy_type
from pos_report import build_pos_sections_html, POS_CSS, REPORTS_DIR


# ---------------------------------------------------------------------------
# lab 对照实验（strategies/lab/）
# ---------------------------------------------------------------------------
#
# 2×2 设计：{权重机制} × {含/不含通信}。用于把 v11 与 v11_plus 之间
# 5.81pp 的差距拆成「通信」与「权重机制」两个变量，而非混在一起归因。
#
# 四格中的两格就是现役策略，直接复用主流程已算出的结果，不重跑：
#   ("v11",  "含通信") = strategies/etf_rotation_v11.toml   ← 主流程
#   ("plus", "去通信") = strategies/v11_plus.toml           ← 主流程
# 另外两格在 lab/ 下，只在这里跑：
#   ("v11",  "去通信") = strategies/lab/v11_no_comm.toml
#   ("plus", "含通信") = strategies/lab/v11_plus_with_comm.toml

LAB_DIR = STRATEGIES_DIR / "lab"

LAB_GRID = {
    ("v11", "含通信"): STRATEGIES_DIR / "etf_rotation_v11.toml",
    ("v11", "去通信"): LAB_DIR / "v11_no_comm.toml",
    ("plus", "含通信"): LAB_DIR / "v11_plus_with_comm.toml",
    ("plus", "去通信"): STRATEGIES_DIR / "v11_plus.toml",
}


# ---------------------------------------------------------------------------
# 默认参数
# ---------------------------------------------------------------------------

DEFAULT_START = "20200101"
DEFAULT_END = "20991231"


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _collect_signal_symbols(cfg: Dict[str, Any]) -> List[str]:
    return list(cfg.get("universe", {}).get("symbols", []))


def _collect_static_symbols(cfg: Dict[str, Any]) -> List[str]:
    return list(cfg.get("weights", {}).keys())


def _symbols_of(cfg: Dict[str, Any]) -> List[str]:
    st = strategy_type(cfg)
    if st == "signal":
        return _collect_signal_symbols(cfg)
    return _collect_static_symbols(cfg)


def _collect_extra_data_needs(cfg: Dict[str, Any]) -> Dict[str, List[str]]:
    """扫描策略 TOML，返回需要额外更新的数据需求：
    {
        "etfs": [...],
        "funds": [...],
        "share": [...],   # 需要份额数据的 symbol
        "sw_pe": [...],   # 需要 SW 估值的 sw_code
    }
    """
    st = strategy_type(cfg)
    symbols = _symbols_of(cfg)

    etf_symbols: List[str] = []
    fund_symbols: List[str] = []
    for s in symbols:
        if s.endswith(".OF"):
            fund_symbols.append(s)
        else:
            etf_symbols.append(s)

    # 承接腿（[weight] cash_symbol，如债券 ETF）不在 universe 里，
    # 但回测需要它的行情，必须一起更新，否则首次运行会报数据缺失。
    cash_sym = str(cfg.get("weight", {}).get("cash_symbol", "") or "")
    if cash_sym:
        if cash_sym.endswith(".OF"):
            fund_symbols.append(cash_sym)
        else:
            etf_symbols.append(cash_sym)

    # 基准：signal 从 [backtest] benchmark 取；static 目前没有统一 benchmark，忽略
    bench = cfg.get("backtest", {}).get("benchmark", "")
    if bench and not bench.endswith(".OF"):
        etf_symbols.append(bench)

    # 份额数据：flow_state / share_chg 等表达式出现
    needs_share = False
    if st == "signal":
        sig = cfg.get("signal", {})
        reb = cfg.get("rebalance", {})
        all_exprs = (
            sig.get("buy_rules", [])
            + sig.get("sell_rules", [])
            + reb.get("entry_rules", [])
        )
        text = "\n".join(all_exprs)
        if "flow_state" in text or "share_chg" in text:
            needs_share = True

    share_symbols: List[str] = []
    if needs_share:
        # 仅对行业/主题 ETF 池需要；但为安全，对所有 ETF symbols 都拉份额
        share_symbols = [s for s in etf_symbols if not s.endswith(".OF")]

    # SW 估值数据：pe_pct / valuation mode=boost/gate
    needs_sw = False
    if st == "signal":
        sig = cfg.get("signal", {})
        all_exprs = sig.get("buy_rules", []) + sig.get("sell_rules", [])
        text = "\n".join(all_exprs)
        if "pe_pct" in text or cfg.get("valuation", {}).get("mode", "none") != "none":
            needs_sw = True

    from indicators import ETF_TO_SW
    sw_codes: List[str] = []
    if needs_sw:
        for s in etf_symbols:
            if s in ETF_TO_SW:
                sw_codes.append(ETF_TO_SW[s])

    return {
        "etfs": list(set(etf_symbols)),
        "funds": list(set(fund_symbols)),
        "share": list(set(share_symbols)),
        "sw_pe": list(set(sw_codes)),
    }


def _dedupe_ordered(seq: Iterable[str]) -> List[str]:
    seen: set = set()
    out: List[str] = []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


# ---------------------------------------------------------------------------
# 数据更新
# ---------------------------------------------------------------------------

def _safe_int_year(date_str: str) -> int:
    """把 YYYYMMDD 字符串转成整数年份，空字符串则返回 2020"""
    if not date_str:
        return 2020
    try:
        return int(str(date_str)[:4])
    except ValueError:
        return 2020


def update_data(start: str, end: str, needs: Dict[str, List[str]]) -> None:
    """增量更新所有策略需要的数据"""
    print("=" * 60)
    print("[daily] 1/3 增量更新数据")
    print("=" * 60)
    try:
        set_token()
    except RuntimeError as exc:
        # 缺 token 时不甩 traceback，直接说明两条路：配 token 或 --no-data
        print(f"\n[错误] {exc}\n", file=sys.stderr)
        print("如果只想用仓库自带的历史数据重跑策略与报告，"
              "请加参数：python daily_update.py --no-data\n", file=sys.stderr)
        raise SystemExit(1)

    end_arg = None if end >= "2099" else end
    effective_start = str(max(_safe_int_year(start), 2019)) + "0101"

    # ETF 日线
    etfs = _dedupe_ordered(needs.get("etfs", []))
    if etfs:
        print(f"[daily] 更新 ETF 日线（{len(etfs)} 只）...")
        download_all_etf(start_date=effective_start, end_date=end_arg)
    else:
        print("[daily] 无 ETF 数据需要更新")

    # 场外基金净值
    funds = _dedupe_ordered(needs.get("funds", []))
    if funds:
        print(f"[daily] 更新场外基金净值（{len(funds)} 只）...")
        data = download_all(symbols=funds, start_date=effective_start, end_date=end_arg, auto_incremental=True)
        if not data.empty:
            save_nav(data)
            new_last = data["trade_date"].max()
            print(f"[daily] 场外基金最新数据日期: {new_last}")
    else:
        print("[daily] 无场外基金数据需要更新")

    # 份额数据（tushare fund_share）目前由独立脚本维护；这里只做提示，
    # 如果未来有封装 download 函数可在此调用。
    share = _dedupe_ordered(needs.get("share", []))
    if share:
        print(f"[daily] 份额数据依赖 {len(share)} 只（share_*.csv），请确保独立脚本已更新")

    # SW 估值数据同理
    sw_pe = _dedupe_ordered(needs.get("sw_pe", []))
    if sw_pe:
        print(f"[daily] SW 估值数据依赖 {len(sw_pe)} 个行业（sw_val_*.csv），请确保独立脚本已更新")

    print("[daily] 数据更新完成")


# ---------------------------------------------------------------------------
# 运行策略
# ---------------------------------------------------------------------------

def _fmt_pct(x: float) -> str:
    return f"{x:.2%}"


def _color_class(x: float) -> str:
    return "positive" if x >= 0 else "negative"


def _series_to_points(nav: pd.Series, kind: str) -> list:
    if kind == "cum":
        base = nav.iloc[0]
        return [{"x": d.strftime("%Y-%m-%d"), "y": round(v / base - 1, 6)} for d, v in nav.items()]
    else:  # dd
        cummax = nav.cummax()
        return [
            {"x": d.strftime("%Y-%m-%d"), "y": round(v / cm - 1, 6)}
            for d, (v, cm) in zip(nav.index, zip(nav, cummax))
        ]


def _calc_dd_period(nav: pd.Series) -> Dict[str, Any]:
    cummax = nav.cummax()
    dd = nav / cummax - 1
    trough_idx = dd.idxmin()
    peak_idx = dd.loc[:trough_idx][dd.loc[:trough_idx] >= 0].index[-1]
    recover = dd.loc[trough_idx:]
    recovered_idx = recover[recover >= 0].index[0] if (recover >= 0).any() else None
    fall_days = (trough_idx - peak_idx).days
    if recovered_idx is not None:
        total_days = (recovered_idx - peak_idx).days
        recover_str = recovered_idx.strftime("%Y-%m-%d")
    else:
        total_days = (nav.index[-1] - peak_idx).days
        recover_str = "未恢复"
    return {
        "peak": peak_idx.strftime("%Y-%m-%d"),
        "trough": trough_idx.strftime("%Y-%m-%d"),
        "recover": recover_str,
        "fall_days": fall_days,
        "total_days": total_days,
    }


REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{name} · 回测报告</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/chartjs-adapter-date-fns"></script>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; margin: 0; padding: 20px; background: #f5f6fa; color: #333; }
        .container { max-width: 1100px; margin: 0 auto; }
        h1 { text-align: center; margin-bottom: 6px; font-size: 22px; }
        .subtitle { text-align: center; color: #666; margin-bottom: 26px; }
        .card { background: #fff; border-radius: 12px; padding: 20px; margin-bottom: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }
        .chart-wrapper { position: relative; height: 380px; }
        table { width: 100%; border-collapse: collapse; margin-top: 8px; }
        th, td { padding: 9px 10px; border-bottom: 1px solid #eee; text-align: right; font-size: 13px; }
        th { background: #f8f9fa; font-weight: 600; }
        th:first-child, td:first-child { text-align: left; }
        .positive { color: #d93025; }
        .negative { color: #188038; }
        {pos_css}
    </style>
</head>
<body>
    <div class="container">
        <h1>{name}</h1>
        <p class="subtitle">数据截至 {as_of} · 交易 {n_trades} 笔</p>

        <div class="card">
            <h2>核心指标</h2>
            {summary_table}
        </div>

        <div class="card">
            <h2>累计收益时间序列</h2>
            <div class="chart-wrapper"><canvas id="cumChart"></canvas></div>
        </div>

        <div class="card">
            <h2>回撤（MDD）序列</h2>
            <div class="chart-wrapper"><canvas id="ddChart"></canvas></div>
        </div>

        <div class="card">
            <h2>逐年收益</h2>
            {yearly_table}
        </div>

        {pos_sections}
    </div>

    <script>
        const cumData = {cum_datasets_json};
        const ddData = {dd_datasets_json};

        new Chart(document.getElementById('cumChart'), {
            type: 'line',
            data: { datasets: [{ label: '累计收益', data: cumData, borderColor: '#1967d2', backgroundColor: '#1967d2', fill: false, tension: 0.1, pointRadius: 0, pointHoverRadius: 4 }] },
            options: {
                responsive: true, maintainAspectRatio: false,
                interaction: { mode: 'index', intersect: false },
                scales: {
                    x: { type: 'time', time: { unit: 'month', tooltipFormat: 'yyyy-MM-dd' }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 8 } },
                    y: { ticks: { callback: v => (v * 100).toFixed(0) + '%' } }
                }
            }
        });

        new Chart(document.getElementById('ddChart'), {
            type: 'line',
            data: { datasets: [{ label: '回撤', data: ddData, borderColor: '#d93025', backgroundColor: '#d93025', fill: false, tension: 0.1, pointRadius: 0, pointHoverRadius: 4 }] },
            options: {
                responsive: true, maintainAspectRatio: false,
                interaction: { mode: 'index', intersect: false },
                scales: {
                    x: { type: 'time', time: { unit: 'month', tooltipFormat: 'yyyy-MM-dd' }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 8 } },
                    y: { ticks: { callback: v => (v * 100).toFixed(0) + '%' } }
                }
            }
        });
    </script>
</body>
</html>
"""


def generate_report(res: Dict[str, Any], output: Path, uid: str = "") -> None:
    """生成单策略报告：核心指标 + 累计收益 + 回撤 + 逐年收益 + 持仓/调仓"""
    nav = res["nav"]
    m = res["metrics"]
    p = _calc_dd_period(nav)

    cum_points = _series_to_points(nav, "cum")
    dd_points = _series_to_points(nav, "dd")

    yearly_rows = "".join(
        f"<tr><td><strong>{y}</strong></td>"
        f"<td class=\"{_color_class(r)}\">{_fmt_pct(r)}</td></tr>"
        for y, r in m["yearly"].items()
    )

    total_label = "未恢复（至今）" if p["recover"] == "未恢复" else str(p["total_days"])
    summary_table = (
        "<table><thead><tr><th>区间 From ~ To</th><th>年化</th><th>夏普</th><th>MDD</th>"
        "<th>MDD 峰值日</th><th>MDD 谷底日</th><th>下跌天数</th><th>恢复日</th><th>总持续天数</th></tr></thead>"
        f"<tbody><tr><td>{nav.index[0].date()} ~ {nav.index[-1].date()}</td>"
        f"<td class=\"{_color_class(m['annual_return'])}\">{_fmt_pct(m['annual_return'])}</td>"
        f"<td>{m['sharpe']:.2f}</td>"
        f"<td class=\"negative\">{_fmt_pct(m['max_drawdown'])}</td>"
        f"<td>{p['peak']}</td><td>{p['trough']}</td><td>{p['fall_days']}</td>"
        f"<td>{p['recover']}</td><td>{total_label}</td></tr></tbody></table>"
    )

    pos_sections = build_pos_sections_html(
        name=res["name"],
        positions=res["positions"],
        trades=res["trades"],
        as_of=nav.index[-1].strftime("%Y-%m-%d"),
        freq_note=res.get("freq_note", ""),
        uid=uid or res["name"].replace(" ", "_").replace("(", "").replace(")", ""),
    )

    html = REPORT_TEMPLATE.replace("{pos_css}", POS_CSS)
    html = html.replace("{name}", res["name"])
    html = html.replace("{as_of}", nav.index[-1].date().isoformat())
    html = html.replace("{summary_table}", summary_table)
    html = html.replace("{yearly_table}", f"<table><thead><tr><th>年份</th><th>收益</th></tr></thead><tbody>{yearly_rows}</tbody></table>")
    html = html.replace("{cum_datasets_json}", json.dumps(cum_points, ensure_ascii=False))
    html = html.replace("{dd_datasets_json}", json.dumps(dd_points, ensure_ascii=False))
    html = html.replace("{n_trades}", str(m["n_rebalance"]))
    html = html.replace("{pos_sections}", pos_sections)

    output.write_text(html, encoding="utf-8")
    print(f"[daily] 报告（含持仓/调仓）: {output.absolute()}")


# ---------------------------------------------------------------------------
# 综合对比 all.html
# ---------------------------------------------------------------------------

def _nav_to_points(nav: pd.Series) -> List[Dict[str, Any]]:
    base = nav.iloc[0]
    return [{"x": d.strftime("%Y-%m-%d"), "y": round(v / base - 1, 6)} for d, v in nav.items()]


def _dd_to_points(nav: pd.Series) -> List[Dict[str, Any]]:
    cummax = nav.cummax()
    return [{"x": d.strftime("%Y-%m-%d"), "y": round(v / cm - 1, 6)} for d, (v, cm) in zip(nav.index, zip(nav, cummax))]


def _palette(i: int) -> str:
    colors = [
        "#1967d2", "#d93025", "#188038", "#f9ab00",
        "#7b1fa2", "#00796b", "#e65100", "#5f6368",
    ]
    return colors[i % len(colors)]


def generate_all_report(results: List[Dict[str, Any]], output: Path) -> None:
    """生成综合对比 all.html"""
    rows = []
    for i, res in enumerate(results):
        m = res["metrics"]
        rows.append(
            "<tr>"
            f"<td><strong>{res['name']}</strong></td>"
            f"<td>{res['nav'].index[0].date()} ~ {res['nav'].index[-1].date()}</td>"
            f"<td class=\"{_color_class(m['annual_return'])}\">{_fmt_pct(m['annual_return'])}</td>"
            f"<td>{m['sharpe']:.2f}</td>"
            f"<td class=\"negative\">{_fmt_pct(m['max_drawdown'])}</td>"
            f"<td>{m['n_rebalance']}</td>"
            f"<td class=\"{_color_class(m['total_return'])}\">{_fmt_pct(m['total_return'])}</td>"
            "</tr>"
        )

    cum_datasets = []
    dd_datasets = []
    for i, res in enumerate(results):
        color = _palette(i)
        cum_datasets.append({
            "label": res["name"],
            "data": _nav_to_points(res["nav"]),
            "borderColor": color,
            "backgroundColor": color,
            "fill": False,
            "tension": 0.1,
            "pointRadius": 0,
            "pointHoverRadius": 4,
        })
        dd_datasets.append({
            "label": res["name"],
            "data": _dd_to_points(res["nav"]),
            "borderColor": color,
            "backgroundColor": color,
            "fill": False,
            "tension": 0.1,
            "pointRadius": 0,
            "pointHoverRadius": 4,
        })

    html = ALL_REPORT_TEMPLATE
    html = html.replace("{rows}", "".join(rows))
    html = html.replace("{cum_datasets_json}", json.dumps(cum_datasets, ensure_ascii=False))
    html = html.replace("{dd_datasets_json}", json.dumps(dd_datasets, ensure_ascii=False))
    output.write_text(html, encoding="utf-8")
    print(f"[daily] 综合对比报告: {output.absolute()}")


ALL_REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>策略综合对比</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/chartjs-adapter-date-fns"></script>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; margin: 0; padding: 20px; background: #f5f6fa; color: #333; }
        .container { max-width: 1200px; margin: 0 auto; }
        h1 { text-align: center; margin-bottom: 6px; font-size: 24px; }
        .subtitle { text-align: center; color: #666; margin-bottom: 26px; }
        .card { background: #fff; border-radius: 12px; padding: 20px; margin-bottom: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }
        .chart-wrapper { position: relative; height: 420px; }
        table { width: 100%; border-collapse: collapse; margin-top: 8px; }
        th, td { padding: 10px 12px; border-bottom: 1px solid #eee; text-align: right; font-size: 14px; }
        th { background: #f8f9fa; font-weight: 600; }
        th:first-child, td:first-child { text-align: left; }
        .positive { color: #d93025; }
        .negative { color: #188038; }
    </style>
</head>
<body>
    <div class="container">
        <h1>策略综合对比</h1>
        <p class="subtitle">所有策略核心指标与净值/回撤序列对比</p>

        <div class="card">
            <h2>核心指标对比</h2>
            <table>
                <thead>
                    <tr><th>策略</th><th>区间</th><th>年化</th><th>夏普</th><th>MDD</th><th>交易笔数</th><th>累计收益</th></tr>
                </thead>
                <tbody>{rows}</tbody>
            </table>
        </div>

        <div class="card">
            <h2>累计收益时间序列对比</h2>
            <div class="chart-wrapper"><canvas id="cumChart"></canvas></div>
        </div>

        <div class="card">
            <h2>回撤（MDD）序列对比</h2>
            <div class="chart-wrapper"><canvas id="ddChart"></canvas></div>
        </div>
    </div>

    <script>
        const cumData = {cum_datasets_json};
        const ddData = {dd_datasets_json};

        new Chart(document.getElementById('cumChart'), {
            type: 'line',
            data: { datasets: cumData },
            options: {
                responsive: true, maintainAspectRatio: false,
                interaction: { mode: 'index', intersect: false },
                scales: {
                    x: { type: 'time', time: { unit: 'month', tooltipFormat: 'yyyy-MM-dd' }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 8 } },
                    y: { ticks: { callback: v => (v * 100).toFixed(0) + '%' } }
                }
            }
        });

        new Chart(document.getElementById('ddChart'), {
            type: 'line',
            data: { datasets: ddData },
            options: {
                responsive: true, maintainAspectRatio: false,
                interaction: { mode: 'index', intersect: false },
                scales: {
                    x: { type: 'time', time: { unit: 'month', tooltipFormat: 'yyyy-MM-dd' }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 8 } },
                    y: { ticks: { callback: v => (v * 100).toFixed(0) + '%' } }
                }
            }
        });
    </script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def _normalize_result(res):
    """统一 signal dict / static BacktestResult 的访问方式"""
    if isinstance(res, dict):
        return res
    return {
        "name": res.name,
        "nav": res.nav,
        "metrics": res.metrics,
        "positions": res.positions,
        "trades": res.trades,
    }


def _is_futures_strategy(cfg: Dict[str, Any]) -> bool:
    """期货策略（[[leg]] 结构）走 futures_engine.py，不在 engine.py 的
    每日流程内。识别出来单独跳过，避免每天刷一条误导性的「运行失败」。"""
    return "leg" in cfg and "signal" not in cfg and "weights" not in cfg


def run_all_strategies(start: str, end: str) -> List[Dict[str, Any]]:
    """按顺序运行 strategies/ 下所有 .toml 策略"""
    toml_paths = sorted(STRATEGIES_DIR.glob("*.toml"))
    results: List[Dict[str, Any]] = []
    skipped: List[str] = []
    print("=" * 60)
    print("[daily] 2/3 运行所有策略")
    print("=" * 60)
    for path in toml_paths:
        cfg = load_strategy_config(path)
        name = cfg.get("name", path.stem)
        if _is_futures_strategy(cfg):
            skipped.append(f"{name}({path.stem}，期货策略走 futures_engine.py)")
            continue
        try:
            res = run_toml(path, start, end)
            res = _normalize_result(res)
            res["name"] = name
            res["freq_note"] = _freq_note(cfg)
            # 记下来源 TOML，供 lab 2×2 复用现役两格（避免重复回测）
            res["_toml_path"] = path
            results.append(res)
            m = res["metrics"]
            print(f"[{name}] 年化 {m['annual_return']:.2%} | 夏普 {m['sharpe']:.2f} | MDD {m['max_drawdown']:.2%} | 交易 {m['n_rebalance']} 笔")
        except Exception as exc:
            print(f"[{name}] 运行失败: {exc}")
    if skipped:
        print(f"[daily] 已跳过 {len(skipped)} 个期货策略: " + "; ".join(skipped))
    return results


def _freq_note(cfg: Dict[str, Any]) -> str:
    st = strategy_type(cfg)
    if st == "signal":
        period = cfg.get("rebalance", {}).get("period", "daily")
        daily_exit = cfg.get("rebalance", {}).get("daily_exit", False)
        daily_entry = cfg.get("rebalance", {}).get("daily_entry", False)
        return f"{period}调仓 | daily_exit={daily_exit} | daily_entry={daily_entry}"
    freq = cfg.get("rebalance", {}).get("period", "quarterly")
    return f"恒定权重 | {freq}再平衡"


# ---------------------------------------------------------------------------
# lab 2×2 对照
# ---------------------------------------------------------------------------

def generate_lab_cell_reports(grid: List[Dict[str, Any]]) -> List[Path]:
    """为 2×2 四格各生成一份完整单策略报告。

    四格齐全，统一命名为 lab_<机制>_<含/去通信>.html：
        lab_v11_含通信.html
        lab_v11_去通信.html
        lab_v11_plus_含通信.html
        lab_v11_plus_去通信.html

    为什么加 lab_ 前缀而不沿用主流程的 <策略名>.html：
    现役两格在主流程里已有 ETF趋势轮动RSRS_v11.html / ..._v11_plus.html，
    但那两个名字看不出「这一格是含通信还是去通信」——而 2×2 的全部意义
    就在这两个变量的对照。用 lab_ 前缀既能四格命名统一、一眼区分机制与池子，
    又不会覆盖主流程报告（两者数字相同，但用途不同：主流程看策略，这里看格子）。

    现役两格的 res 是从主流程复用的，只多渲染一次 HTML，不重复回测。
    """
    written: List[Path] = []
    failed: List[str] = []
    for g in grid:
        mech, comm = g["key"]
        # 文件名用完整机制名（v11_plus），与 TOML 的 name 保持一致
        safe = f"lab_{LAB_FILE_MECH[mech]}_{comm}"
        out = REPORTS_DIR / f"{safe}.html"

        # 报告标题用完整机制名，而不是简称 label，避免 "plus 去通信" 这种
        # 在 2×2 之外看不出系属的写法。
        res = dict(g["res"])
        res["name"] = f"{LAB_FILE_MECH[mech]} {comm}"

        try:
            generate_report(res, out, uid=safe)
            written.append(out)
            print(f"[lab] 单策略报告: {out.name}")
        except Exception as exc:
            # 不静默跳过：四格缺任何一格，2×2 就不完整，必须让人看见。
            failed.append(f"{res['name']}: {exc}")
            print(f"[lab] !!! {res['name']} 单策略报告生成失败: {exc}")

    if failed:
        print(f"[lab] !!! {len(failed)}/{len(grid)} 格报告缺失，2×2 不完整: "
              + "; ".join(failed))
    return written


LAB_REPORT_NAME = "lab_通信归因"

# 四格在报告里的显示顺序
LAB_ORDER = [
    ("v11", "含通信"),
    ("v11", "去通信"),
    ("plus", "含通信"),
    ("plus", "去通信"),
]

LAB_COLORS = {
    ("v11", "含通信"): "#5f6368",
    ("v11", "去通信"): "#1967d2",
    ("plus", "含通信"): "#e65100",
    ("plus", "去通信"): "#188038",
}

# 报告文件名里的机制标识。LAB_ORDER 里的 "plus" 是简称（归因矩阵里显示用），
# 文件命名要与 TOML 的策略名一致，写成 v11_plus。
LAB_FILE_MECH = {"v11": "v11", "plus": "v11_plus"}


def run_lab_grid(
    start: str, end: str, reuse: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """跑 2×2 四格。现役两格从主流程结果里复用，避免重复回测。

    返回 [{key:(mech,comm), label, res}]，失败的格子跳过并告警。
    """
    print("=" * 60)
    print("[lab] 2×2 通信归因对照")
    print("=" * 60)

    # 主流程结果按 TOML 路径索引，供现役两格复用
    by_path: Dict[Path, Dict[str, Any]] = {}
    for r in reuse:
        p = r.get("_toml_path")
        if p is not None:
            by_path[Path(p)] = r

    out: List[Dict[str, Any]] = []
    for key in LAB_ORDER:
        mech, comm = key
        label = f"{mech} {comm}"
        path = LAB_GRID[key]
        res = by_path.get(path)

        if res is not None:
            print(f"[lab] {label:<16} 复用主流程结果")
            res["_reused"] = True
        elif not path.exists():
            print(f"[lab] {label:<16} 跳过：{path} 不存在")
            continue
        else:
            try:
                cfg = load_strategy_config(path)
                res = run_toml(path, start, end)
                res = _normalize_result(res)
                # 保留 TOML 里的完整 name（如 "v11_plus 含通信"），不要缩写成 label，
                # 否则单策略报告的标题会丢掉前缀，看起来像另一个策略。
                res["name"] = cfg.get("name", path.stem)
                res["freq_note"] = _freq_note(cfg)
                res["_toml_path"] = path
                res["_reused"] = False
            except Exception as exc:
                print(f"[lab] {label:<16} 运行失败: {exc}")
                continue

        m = res["metrics"]
        print(
            f"[lab] {label:<16} 年化 {m['annual_return']:.2%} | "
            f"夏普 {m['sharpe']:.2f} | MDD {m['max_drawdown']:.2%} | "
            f"{m['n_rebalance']} 笔"
        )
        out.append({"key": key, "label": label, "res": res})

    return out


def generate_lab_report(grid: List[Dict[str, Any]], output: Path) -> None:
    """生成 2×2 归因报告：四格指标 + 归因矩阵 + 逐年 + 净值/回撤对比"""
    if len(grid) < 4:
        print(f"[lab] 只有 {len(grid)}/4 格成功，跳过归因报告（2×2 需完整矩阵）")
        return

    cell = {g["key"]: g["res"] for g in grid}

    # --- 四格指标表 ---
    rows = []
    for g in grid:
        m = g["res"]["metrics"]
        nav = g["res"]["nav"]
        calmar = m["annual_return"] / abs(m["max_drawdown"]) if m["max_drawdown"] else 0.0
        rows.append(
            "<tr>"
            f"<td><strong>{g['label']}</strong></td>"
            f"<td>{nav.index[0].date()} ~ {nav.index[-1].date()}</td>"
            f"<td class=\"{_color_class(m['annual_return'])}\">{_fmt_pct(m['annual_return'])}</td>"
            f"<td>{_fmt_pct(m['annual_vol'])}</td>"
            f"<td>{m['sharpe']:.2f}</td>"
            f"<td class=\"negative\">{_fmt_pct(m['max_drawdown'])}</td>"
            f"<td>{calmar:.2f}</td>"
            f"<td>{m['n_rebalance']}</td>"
            "</tr>"
        )

    # --- 归因矩阵 ---
    def cagr(mech: str, comm: str) -> float:
        return cell[(mech, comm)]["metrics"]["annual_return"]

    comm_v11 = cagr("v11", "含通信") - cagr("v11", "去通信")
    comm_plus = cagr("plus", "含通信") - cagr("plus", "去通信")
    mech_no_comm = cagr("plus", "去通信") - cagr("v11", "去通信")
    mech_with_comm = cagr("plus", "含通信") - cagr("v11", "含通信")

    def pp(x: float) -> str:
        return f"{x * 100:+.2f}pp"

    def cell_td(mech: str, comm: str) -> str:
        v = cagr(mech, comm)
        return f"<td class=\"{_color_class(v)}\">{_fmt_pct(v)}</td>"

    attr_rows = (
        "<tr><td><strong>v11 机制</strong></td>"
        f"{cell_td('v11', '含通信')}{cell_td('v11', '去通信')}"
        f"<td class=\"{_color_class(comm_v11)}\">{pp(comm_v11)}</td></tr>"
        "<tr><td><strong>plus 机制</strong></td>"
        f"{cell_td('plus', '含通信')}{cell_td('plus', '去通信')}"
        f"<td class=\"{_color_class(comm_plus)}\">{pp(comm_plus)}</td></tr>"
    )

    # 两口径不可加：差值缩水说明两变量替代而非独立
    shrink = abs(comm_v11 - comm_plus)
    asym = abs(mech_no_comm - mech_with_comm)
    interplay = (
        f"通信增量：v11 口径 <strong>{pp(comm_v11)}</strong>、plus 口径 "
        f"<strong>{pp(comm_plus)}</strong>（差 {shrink * 100:.2f}pp）。"
        f"机制增量：去通信口径 <strong>{pp(mech_no_comm)}</strong>、含通信口径 "
        f"<strong>{pp(mech_with_comm)}</strong>（差 {asym * 100:.2f}pp）。"
        "两个方向的增量都随对方变化而缩水 → 二者是<strong>替代关系</strong>，"
        "跨格差值不能当作任何单一变量的贡献。"
    )

    # --- 逐年 ---
    years = sorted({y for g in grid for y in g["res"]["metrics"]["yearly"]})
    head = "".join(f"<th>{g['label']}</th>" for g in grid)
    yrows = []
    n_pos = {g["label"]: 0 for g in grid}
    for y in years:
        tds = []
        for g in grid:
            v = g["res"]["metrics"]["yearly"].get(y)
            if v is None:
                tds.append("<td>—</td>")
            else:
                if v > 0:
                    n_pos[g["label"]] += 1
                tds.append(f"<td class=\"{_color_class(v)}\">{_fmt_pct(v)}</td>")
        yrows.append(f"<tr><td><strong>{y}</strong></td>{''.join(tds)}</tr>")
    yrows.append(
        "<tr><td><strong>正收益年数</strong></td>"
        + "".join(f"<td>{n_pos[g['label']]}/{len(years)}</td>" for g in grid)
        + "</tr>"
    )

    # --- 图表 ---
    cum_datasets, dd_datasets = [], []
    for g in grid:
        color = LAB_COLORS[g["key"]]
        cum_datasets.append({
            "label": g["label"],
            "data": _nav_to_points(g["res"]["nav"]),
            "borderColor": color,
            "backgroundColor": color,
            "fill": False,
            "tension": 0.1,
            "pointRadius": 0,
            "pointHoverRadius": 4,
            "borderWidth": 1.6,
        })
        dd_datasets.append({
            "label": g["label"],
            "data": _dd_to_points(g["res"]["nav"]),
            "borderColor": color,
            "backgroundColor": color,
            "fill": False,
            "tension": 0.1,
            "pointRadius": 0,
            "pointHoverRadius": 4,
            "borderWidth": 1.6,
        })

    first_nav = grid[0]["res"]["nav"]
    as_of = first_nav.index[-1].strftime("%Y-%m-%d")

    html = LAB_REPORT_TEMPLATE
    html = html.replace("{as_of}", as_of)
    html = html.replace("{rows}", "".join(rows))
    html = html.replace("{attr_rows}", attr_rows)
    html = html.replace("{interplay}", interplay)
    html = html.replace("{yearly_head}", head)
    html = html.replace("{yearly_rows}", "".join(yrows))
    html = html.replace("{cum_datasets_json}", json.dumps(cum_datasets, ensure_ascii=False))
    html = html.replace("{dd_datasets_json}", json.dumps(dd_datasets, ensure_ascii=False))

    output.write_text(html, encoding="utf-8")
    print(f"[lab] 归因报告: {output.absolute()}")


LAB_REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>lab · 通信归因 2×2 对照</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/chartjs-adapter-date-fns"></script>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; margin: 0; padding: 20px; background: #f5f6fa; color: #333; }
        .container { max-width: 1200px; margin: 0 auto; }
        h1 { text-align: center; margin-bottom: 6px; font-size: 22px; }
        .subtitle { text-align: center; color: #666; margin-bottom: 24px; }
        .card { background: #fff; border-radius: 12px; padding: 20px; margin-bottom: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }
        .card h2 { font-size: 17px; margin: 0 0 12px; }
        .chart-wrapper { position: relative; height: 400px; }
        table { width: 100%; border-collapse: collapse; margin-top: 8px; }
        th, td { padding: 9px 10px; border-bottom: 1px solid #eee; text-align: right; font-size: 13px; }
        th { background: #f8f9fa; font-weight: 600; }
        th:first-child, td:first-child { text-align: left; }
        .positive { color: #d93025; }
        .negative { color: #188038; }
        .note { background: #fff8e1; border-left: 4px solid #f9ab00; padding: 12px 16px; border-radius: 4px; font-size: 13px; line-height: 1.7; color: #4a3f1a; }
        .warn { background: #fdecea; border-left: 4px solid #d93025; padding: 12px 16px; border-radius: 4px; font-size: 13px; line-height: 1.7; color: #5c1f1a; margin-top: 12px; }
        code { background: #f1f3f4; padding: 1px 5px; border-radius: 3px; font-size: 12px; }
        ol { margin: 8px 0 0; padding-left: 22px; font-size: 13px; line-height: 1.85; }
    </style>
</head>
<body>
    <div class="container">
        <h1>lab · 通信归因 2×2 对照</h1>
        <p class="subtitle">数据截至 {as_of} · 单边 1bp · 变量隔离实验，非候选策略</p>

        <div class="card">
            <h2>四格指标</h2>
            <table>
                <thead><tr><th>配置</th><th>区间</th><th>年化</th><th>波动</th><th>夏普</th><th>MDD</th><th>Calmar</th><th>笔数</th></tr></thead>
                <tbody>{rows}</tbody>
            </table>
        </div>

        <div class="card">
            <h2>归因矩阵（CAGR）</h2>
            <table>
                <thead><tr><th></th><th>含通信</th><th>去通信</th><th>通信增量</th></tr></thead>
                <tbody>{attr_rows}</tbody>
            </table>
            <div class="note" style="margin-top:14px">{interplay}</div>
        </div>

        <div class="card">
            <h2>累计收益对比</h2>
            <div class="chart-wrapper"><canvas id="cumChart"></canvas></div>
        </div>

        <div class="card">
            <h2>回撤对比</h2>
            <div class="chart-wrapper"><canvas id="ddChart"></canvas></div>
        </div>

        <div class="card">
            <h2>逐年收益</h2>
            <table>
                <thead><tr><th>年份</th>{yearly_head}</tr></thead>
                <tbody>{yearly_rows}</tbody>
            </table>
        </div>

        <div class="card">
            <h2>结论：为什么「加通信」是过拟合</h2>
            <p style="font-size:13px;color:#666;margin:0 0 10px">
                按证据可靠性排序。最后一条专门标出<strong>不成立</strong>的论据，防止后人误引。
            </p>
            <ol>
                <li><strong>伪样本外排 12/15（最直接）</strong>：用 2020-2022 数据算趋势可捕捉性
                    （站上 MA20 日占比 × 年化波动），通信排第 12，前三是煤炭 / 新能源车 / 酒。
                    它真正的高分年份是 2025（1/15）与 2026（1/15）——全在<strong>样本末端</strong>。
                    「选它」这个决策本身用到了未来信息。</li>
                <li><strong>增量来自科技 beta（解释来源）</strong>：通信与创业板 / 科创50 相关性均 0.73，
                    回归 <code>通信 = f(创业板, 科创50, 沪深300)</code> 的 R² = 0.586
                    （系数 .524 / .457 / -.096）。15 个行业的增量与其「自持收益」相关仅 0.21，
                    与「和科技腿相关性」相关 0.46 → 决定增量的是<strong>共线程度</strong>，
                    不是这个行业会不会涨。</li>
                <li><strong>「第 1 名」不值钱</strong>：v11 口径 15 只行业逐个加入，
                    <strong>15/15 全为正</strong>（均值 +2.82pp）——「加任何行业都能涨」，
                    这句话本身不携带信息，是 <code>w = min(0.25, 1/n)</code> 无 normalize 的机械效应。
                    plus 口径堵住该通道后均值塌到 +0.46pp、仅 9/15 为正。
                    通信 z 仅 <strong>1.44 / 1.45</strong>，低于纯噪声 15 选 1 的最大值期望 <strong>1.74</strong>；
                    蒙特卡洛下纯噪声最大 z ≥ 1.45 的概率为 <strong>68.0%</strong>。</li>
                <li><strong>后半段风险调整变差（边缘证据）</strong>：分半实测
                    20-23 增量 +5.10pp（v11）/ +5.50pp（plus），夏普分别 2.23→2.53 / 2.29→2.59；
                    24-26 只剩 +1.10pp / +0.62pp，且夏普<strong>双双下降</strong>（1.83→1.68、2.00→1.81）。</li>
            </ol>
            <div class="warn">
                <strong>⚠️ 一条流传过的错误论据，不得再引用：</strong>
                「通信增量 7 年里 3 年为负（2022 -3.57 / 2023 -0.49 / 2024 -1.49）」。
                该组数字<strong>无法复现</strong>，已从 <code>v11_plus.toml</code> 中删除。
                实测逐年增量（含-去）为：v11 口径 0/7 年为负、plus 口径 2/7 年为负
                （2024 -3.40pp、2025 -0.20pp）。
                逐年来看通信几乎每年都帮忙——<strong>「逐年不稳」这条不成立</strong>，
                否定它的理由不在这里。
            </div>
            <div class="note" style="margin-top:12px">
                注：参数邻域 9/9 为正<strong>不构成反证</strong>。过拟合的定义不是「参数邻域不稳」，
                而是「选择过程用了未来信息」——第 1 条才是直接命中。
                另：通信与银行均为 labx 原版自带标的，且承担「把 A 股腿凑到 5 只以跨过
                <code>topk+buffer=5</code> 最小池门槛」的功能（现池 11 只仍满足）。
            </div>
        </div>
    </div>

    <script>
        const cumData = {cum_datasets_json};
        const ddData = {dd_datasets_json};

        new Chart(document.getElementById('cumChart'), {
            type: 'line',
            data: { datasets: cumData },
            options: {
                responsive: true, maintainAspectRatio: false,
                interaction: { mode: 'index', intersect: false },
                plugins: { legend: { position: 'top' } },
                scales: {
                    x: { type: 'time', time: { unit: 'month', tooltipFormat: 'yyyy-MM-dd' }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 8 } },
                    y: { ticks: { callback: v => (v * 100).toFixed(0) + '%' } }
                }
            }
        });

        new Chart(document.getElementById('ddChart'), {
            type: 'line',
            data: { datasets: ddData },
            options: {
                responsive: true, maintainAspectRatio: false,
                interaction: { mode: 'index', intersect: false },
                plugins: { legend: { position: 'top' } },
                scales: {
                    x: { type: 'time', time: { unit: 'month', tooltipFormat: 'yyyy-MM-dd' }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 8 } },
                    y: { ticks: { callback: v => (v * 100).toFixed(0) + '%' } }
                }
            }
        });
    </script>
</body>
</html>
"""


def _merge_needs(needs_list: List[Dict[str, List[str]]]) -> Dict[str, List[str]]:
    merged: Dict[str, List[str]] = {"etfs": [], "funds": [], "share": [], "sw_pe": []}
    for n in needs_list:
        for k in merged:
            merged[k].extend(n.get(k, []))
    return {k: _dedupe_ordered(v) for k, v in merged.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description="每日更新：数据 → 所有策略 → 报告 → 综合对比 → lab 对照")
    parser.add_argument("--start", default=DEFAULT_START, help="数据起始日期（默认 20200101）")
    parser.add_argument("--end", default=DEFAULT_END, help="结束日期（默认至今）")
    parser.add_argument("--no-data", action="store_true", help="跳过数据下载，只重跑策略和报告")
    parser.add_argument("--strategies-dir", type=Path, default=STRATEGIES_DIR, help="策略目录")
    parser.add_argument("--no-lab", action="store_true", help="跳过 lab 2×2 对照实验")
    args = parser.parse_args()

    # 收集所有策略数据需求（lab 目录下的对照格也要，否则 --no-data 首次运行会缺）
    scan_dirs = [args.strategies_dir]
    if not args.no_lab and LAB_DIR.exists():
        scan_dirs.append(LAB_DIR)

    all_needs: List[Dict[str, List[str]]] = []
    for d in scan_dirs:
        for path in sorted(d.glob("*.toml")):
            try:
                cfg = load_strategy_config(path)
                if _is_futures_strategy(cfg):
                    continue
                all_needs.append(_collect_extra_data_needs(cfg))
            except Exception as exc:
                print(f"[warn] 读取 {path.name} 失败: {exc}")

    if not args.no_data:
        needs = _merge_needs(all_needs)
        update_data(args.start, args.end, needs)
    else:
        print("[daily] 跳过数据下载（--no-data）")

    # 运行所有策略
    results = run_all_strategies(args.start, args.end)
    if not results:
        print("[daily] 没有策略成功运行，退出")
        return 1

    # 生成单策略报告
    print("=" * 60)
    print("[daily] 3/3 生成报告")
    print("=" * 60)
    for res in results:
        safe_name = res["name"].replace(" ", "_").replace("(", "").replace(")", "")
        output = REPORTS_DIR / f"{safe_name}.html"
        generate_report(res, output, uid=safe_name)

    # 生成综合对比 all.html（只含现役策略，lab 不污染）
    all_html = REPORTS_DIR / "all.html"
    generate_all_report(results, all_html)

    # lab 2×2 对照实验（单独出报告，不进 all.html）
    if not args.no_lab:
        if not LAB_DIR.exists():
            print(f"[lab] 目录不存在，跳过: {LAB_DIR}")
        else:
            grid = run_lab_grid(args.start, args.end, results)
            if grid:
                # 先出两个实验格的单策略报告，再出合并归因页
                generate_lab_cell_reports(grid)
                generate_lab_report(grid, REPORTS_DIR / f"{LAB_REPORT_NAME}.html")

    print("\n===== 每日更新完成 =====")
    print(f"共运行 {len(results)} 个策略，综合报告: {all_html.absolute()}")
    if not args.no_lab:
        print(f"lab 通信归因对照: {(REPORTS_DIR / f'{LAB_REPORT_NAME}.html').absolute()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

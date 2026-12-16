"""策略持仓与调仓记录 HTML 报告生成器

两种用法：
1. build_pos_sections_html()：返回 HTML 片段（两个 card + 过滤 JS），
   由主报告模板直接嵌入，避免生成第二个文件（当前默认方式）。
2. build_pos_report()：生成独立页面 reports/<策略名>_pos.html（向后兼容，
   需要 output 参数时才走这条路径）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

REPORTS_DIR = Path(__file__).parent / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# 持仓/调仓区块所需的 CSS（拼进主报告模板 <style>）
POS_CSS = """
        .action-buy { color: #d93025; font-weight: 600; }
        .action-sell { color: #188038; font-weight: 600; }
        .action-adjust { color: #f9ab00; font-weight: 600; }
        .filter-bar { margin: 10px 0 6px; }
        .filter-bar input { padding: 6px 12px; border: 1px solid #ddd; border-radius: 6px; width: 260px; font-size: 13px; }
        .stat { display: inline-block; margin-right: 18px; color: #666; font-size: 13px; }
        .stat b { color: #1a1a1a; }
"""

POS_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{name} · 持仓与调仓记录</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; margin: 0; padding: 20px; background: #f5f6fa; color: #333; }
        .container { max-width: 1100px; margin: 0 auto; }
        h1 { text-align: center; margin-bottom: 6px; font-size: 22px; }
        .subtitle { text-align: center; color: #666; margin-bottom: 26px; }
        .card { background: #fff; border-radius: 12px; padding: 20px; margin-bottom: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }
        table { width: 100%; border-collapse: collapse; margin-top: 8px; }
        th, td { padding: 8px 10px; border-bottom: 1px solid #eee; text-align: right; font-size: 13px; }
        th { background: #f8f9fa; font-weight: 600; }
        td:first-child, th:first-child { text-align: left; }
        .positive { color: #d93025; }
        .negative { color: #188038; }
        .action-buy { color: #d93025; font-weight: 600; }
        .action-sell { color: #188038; font-weight: 600; }
        .action-adjust { color: #f9ab00; font-weight: 600; }
        .filter-bar { margin: 10px 0 6px; }
        .filter-bar input { padding: 6px 12px; border: 1px solid #ddd; border-radius: 6px; width: 260px; font-size: 13px; }
        .stat { display: inline-block; margin-right: 18px; color: #666; font-size: 13px; }
        .stat b { color: #1a1a1a; }
    </style>
</head>
<body>
    <div class="container">
        <h1>{name} · 持仓与调仓</h1>
        <p class="subtitle">{subtitle}</p>

        <div class="card">
            <h2>当前持仓（{as_of}）</h2>
            <div><span class="stat">持仓数 <b>{n_pos}</b></span><span class="stat">合计权重 <b>{total_weight}</b></span><span class="stat">现金 <b>{cash_weight}</b></span></div>
            {pos_table}
        </div>

        <div class="card">
            <h2>历史调仓记录（倒序，共 {n_trades} 笔）</h2>
            <div class="filter-bar"><input type="text" id="tradeFilter" placeholder="输入代码/名称/日期过滤..." onkeyup="filterTrades()"></div>
            {trade_table}
        </div>
    </div>

    <script>
        function filterTrades() {{
            const q = document.getElementById('tradeFilter').value.toLowerCase();
            const rows = document.querySelectorAll('#tradeTable tbody tr');
            rows.forEach(r => {{
                const text = r.innerText.toLowerCase();
                r.style.display = text.includes(q) ? '' : 'none';
            }});
        }}
    </script>
</body>
</html>
"""


def _fmt_pct(x: float) -> str:
    return f"{x:.1%}"


def _action_class(action: str) -> str:
    if "买" in action or "加" in action:
        return "action-buy"
    if "卖" in action or "减" in action:
        return "action-sell"
    return "action-adjust"


def build_pos_sections_html(
    name: str,
    positions: List[Dict[str, Any]],
    trades: List[Dict[str, Any]],
    as_of: str,
    freq_note: str = "",
    uid: str = "",
) -> str:
    """生成「当前持仓」+「历史调仓」两个 card 的 HTML 片段（嵌入主报告用）。

    uid 用于多策略共存时唯一化 DOM id / JS 函数名（如 "v11"、""）。
    依赖主报告模板引入 POS_CSS。
    """
    u = uid or name.replace(" ", "_").replace("(", "").replace(")", "")

    # ---- 当前持仓表 ----
    pos_rows = []
    for p in sorted(positions, key=lambda x: -x["weight"]):
        pos_rows.append(
            f"<tr><td><strong>{p['symbol']}</strong></td><td>{p['name']}</td>"
            f"<td class=\"positive\">{_fmt_pct(p['weight'])}</td></tr>"
        )
    if not pos_rows:
        pos_rows.append("<tr><td colspan=\"3\">（空仓）</td></tr>")
    pos_table = (
        "<table><thead><tr><th>代码</th><th>名称</th><th>权重</th></tr></thead>"
        f"<tbody>{''.join(pos_rows)}</tbody></table>"
    )
    total_weight = sum(p["weight"] for p in positions)
    cash = 1.0 - total_weight

    # ---- 调仓记录表（倒序） ----
    trade_rows = []
    for t in sorted(trades, key=lambda x: x["date"], reverse=True):
        trade_rows.append(
            f"<tr><td>{t['date']}</td><td><strong>{t['symbol']}</strong></td><td>{t['name']}</td>"
            f"<td class=\"{_action_class(t['action'])}\">{t['action']}</td>"
            f"<td>{_fmt_pct(t['prev_weight'])}</td>"
            f"<td>{_fmt_pct(t['target_weight'])}</td></tr>"
        )
    if not trade_rows:
        trade_rows.append("<tr><td colspan=\"6\">（无调仓记录）</td></tr>")
    trade_table = (
        f"<table id=\"tradeTable_{u}\"><thead><tr><th>日期</th><th>代码</th><th>名称</th>"
        "<th>动作</th><th>前权重</th><th>目标权重</th></tr></thead>"
        f"<tbody>{''.join(trade_rows)}</tbody></table>"
    )

    note = f"<p class=\"subtitle\">{freq_note}</p>" if freq_note else ""
    return f"""
        <div class="card">
            <h2>{name} · 当前持仓（{as_of}）</h2>
            <div><span class="stat">持仓数 <b>{len(positions)}</b></span><span class="stat">合计权重 <b>{_fmt_pct(total_weight)}</b></span><span class="stat">现金 <b>{_fmt_pct(max(cash, 0.0))}</b></span>{note}
            {pos_table}
        </div>

        <div class="card">
            <h2>{name} · 历史调仓记录（倒序，共 {len(trades)} 笔）</h2>
            <div class="filter-bar"><input type="text" id="tradeFilter_{u}" placeholder="输入代码/名称/日期过滤..." onkeyup="filterTrades_{u}()"></div>
            {trade_table}
        </div>

        <script>
        function filterTrades_{u}() {{
            const q = document.getElementById('tradeFilter_{u}').value.toLowerCase();
            const rows = document.querySelectorAll('#tradeTable_{u} tbody tr');
            rows.forEach(r => {{
                const text = r.innerText.toLowerCase();
                r.style.display = text.includes(q) ? '' : 'none';
            }});
        }}
        </script>
    """


def build_pos_report(
    name: str,
    positions: List[Dict[str, Any]],
    trades: List[Dict[str, Any]],
    as_of: str,
    freq_note: str = "",
    output: Optional[Path] = None,
) -> Path:
    """生成独立页面 <策略名>_pos.html（向后兼容保留，仅显式需要时使用）"""
    if output is None:
        safe = name.replace(" ", "_")
        output = REPORTS_DIR / f"{safe}_pos.html"

    if not positions:
        pos_rows = ["<tr><td colspan=\"3\">（空仓）</td></tr>"]
    else:
        pos_rows = [
            f"<tr><td><strong>{p['symbol']}</strong></td><td>{p['name']}</td>"
            f"<td class=\"positive\">{_fmt_pct(p['weight'])}</td></tr>"
            for p in sorted(positions, key=lambda x: -x["weight"])
        ]
    pos_table = (
        "<table><thead><tr><th>代码</th><th>名称</th><th>权重</th></tr></thead>"
        f"<tbody>{''.join(pos_rows)}</tbody></table>"
    )
    total_weight = sum(p["weight"] for p in positions)
    cash = 1.0 - total_weight

    trade_rows = []
    for t in sorted(trades, key=lambda x: x["date"], reverse=True):
        trade_rows.append(
            f"<tr><td>{t['date']}</td><td><strong>{t['symbol']}</strong></td><td>{t['name']}</td>"
            f"<td class=\"{_action_class(t['action'])}\">{t['action']}</td>"
            f"<td>{_fmt_pct(t['prev_weight'])}</td>"
            f"<td>{_fmt_pct(t['target_weight'])}</td></tr>"
        )
    trade_table = (
        "<table id=\"tradeTable\"><thead><tr><th>日期</th><th>代码</th><th>名称</th>"
        "<th>动作</th><th>前权重</th><th>目标权重</th></tr></thead>"
        f"<tbody>{''.join(trade_rows)}</tbody></table>"
    )

    html = POS_HTML_TEMPLATE.replace("{name}", name)
    html = html.replace("{subtitle}", freq_note or f"数据截至 {as_of}")
    html = html.replace("{as_of}", as_of)
    html = html.replace("{pos_table}", pos_table)
    html = html.replace("{trade_table}", trade_table)
    html = html.replace("{n_pos}", str(len(positions)))
    html = html.replace("{total_weight}", _fmt_pct(total_weight))
    html = html.replace("{cash_weight}", _fmt_pct(max(cash, 0.0)))
    html = html.replace("{n_trades}", str(len(trades)))

    output.write_text(html, encoding="utf-8")
    return output

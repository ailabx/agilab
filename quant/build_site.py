"""构建量化研究看板站点（GitHub Pages）

流程：
  1) 增量更新数据（update_data.update_all，可 --no-data 跳过）
  2) 回测 strategies/ 下全部 TOML 策略（复用 daily_update.run_all_strategies）
  3) 生成静态站点到 site/：
       site/index.html                 总览（指标表 / 净值回撤 / 逐年矩阵）
       site/strategy_<slug>.html       单个策略详情（指标 / 净值回撤 / 逐年 / 持仓 / 调仓）
       site/all.html                   全策略对比
       site/data/summary.json          机器可读的汇总（供二次消费）
       site/assets/chart.umd.min.js    随仓库自带的 Chart.js（不依赖外网 CDN）

用法：
    python build_site.py                # 增量更新数据 + 回测 + 生成站点
    python build_site.py --no-data      # 跳过数据下载，只用仓库已有数据回测
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from daily_update import (
    _collect_extra_data_needs,
    _is_futures_strategy,
    _merge_needs,
    run_all_strategies,
)
from engine import STRATEGIES_DIR, load_strategy_config
from indicators import calc_metrics
from pos_report import POS_CSS
from update_data import update_all, TZ_CN, STATUS_FILE

BASE_DIR = Path(__file__).resolve().parent
SITE_DIR = BASE_DIR / "site"
ASSETS_DIR = SITE_DIR / "assets"
DATA_OUT = SITE_DIR / "data"
SITE_CFG_FILE = BASE_DIR / "site_config.toml"

_SITE_CFG: Optional[Dict[str, Any]] = None


def load_site_config() -> Dict[str, Any]:
    """读取 site_config.toml（关于我们 / 联系方式）；缺文件时返回空配置"""
    global _SITE_CFG
    if _SITE_CFG is not None:
        return _SITE_CFG
    try:
        import tomllib
    except ImportError:  # Python < 3.11
        import tomli as tomllib  # type: ignore
    if not SITE_CFG_FILE.exists():
        _SITE_CFG = {}
        return _SITE_CFG
    try:
        with open(SITE_CFG_FILE, "rb") as f:
            _SITE_CFG = tomllib.load(f)
    except Exception as exc:
        print(f"[warn] 解析 {SITE_CFG_FILE.name} 失败: {exc}")
        _SITE_CFG = {}
    return _SITE_CFG


def _cfg(section: str, key: str, default: str = "") -> str:
    return str((load_site_config().get(section) or {}).get(key, default) or default)

# 策略 slug（文件名）→ 中文名映射由 TOML 的 name 提供
PALETTE = [
    "#0b2f4f", "#1f6fb2", "#c0392b", "#1e8e6a", "#d99a1b",
    "#6b4fa0", "#2a9d8f", "#8c5a3c",
]

# 图表坐标轴用到的辅助函数（所有页面共享）
CHART_HELPERS = r"""
function pctAxis(v) { return (v * 100).toFixed(0) + '%'; }
function makeLineChart(canvasId, labels, datasets, opts) {
  opts = opts || {};
  var yFmt = opts.yFmt || pctAxis;
  var el = document.getElementById(canvasId);
  if (!el) return null;
  return new Chart(el, {
    type: 'line',
    data: { labels: labels, datasets: datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: {
          position: 'top',
          labels: { boxWidth: 12, boxHeight: 2, usePointStyle: false, font: { size: 12 } }
        },
        tooltip: {
          callbacks: {
            label: function (ctx) {
              var v = ctx.parsed.y;
              if (v === null || v === undefined) return ctx.dataset.label + ': —';
              return ctx.dataset.label + ': ' + (v * 100).toFixed(2) + '%';
            }
          }
        }
      },
      scales: {
        x: {
          ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: opts.maxTicks || 8, font: { size: 11 } },
          grid: { display: false }
        },
        y: {
          ticks: { callback: yFmt, font: { size: 11 } },
          grid: { color: '#eef1f5' }
        }
      }
    }
  });
}
"""

CSS = """
:root {
  --navy: #0b2239;
  --navy-2: #123a5c;
  --accent: #1f6fb2;
  --bg: #f4f6f9;
  --card: #ffffff;
  --line: #e2e8ef;
  --text: #1c2b3a;
  --muted: #6b7c8f;
  --up: #c0392b;
  --down: #1e8e6a;
  --gold: #b98b2e;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", "Helvetica Neue", Arial, sans-serif;
  font-size: 14px;
  line-height: 1.6;
  -webkit-font-smoothing: antialiased;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.topbar {
  background: linear-gradient(135deg, var(--navy) 0%, var(--navy-2) 100%);
  color: #fff;
  padding: 0 24px;
  height: 56px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  position: sticky;
  top: 0;
  z-index: 50;
}
.brand { font-size: 16px; font-weight: 700; letter-spacing: .5px; color: #fff; }
.brand span { font-weight: 400; opacity: .65; font-size: 12px; margin-left: 10px; letter-spacing: 0; }
.nav a { color: rgba(255,255,255,.78); font-size: 13px; margin-left: 20px; }
.nav a:hover { color: #fff; text-decoration: none; }
.nav a.active { color: #fff; font-weight: 600; border-bottom: 2px solid #fff; padding-bottom: 4px; }
.wrap { max-width: 1240px; margin: 0 auto; padding: 26px 24px 56px; }
.hero { display: flex; align-items: flex-end; justify-content: space-between; flex-wrap: wrap; gap: 12px; margin-bottom: 20px; }
.hero h1 { margin: 0; font-size: 24px; font-weight: 700; letter-spacing: .3px; }
.hero .sub { color: var(--muted); font-size: 13px; margin-top: 4px; }
.badge {
  display: inline-block; padding: 2px 9px; border-radius: 3px; font-size: 12px;
  background: rgba(31,111,178,.1); color: var(--accent); margin-left: 8px; vertical-align: 2px;
}
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 20px; }
.kpi { background: var(--card); border: 1px solid var(--line); border-radius: 6px; padding: 14px 16px; }
.kpi .k { color: var(--muted); font-size: 12px; letter-spacing: .3px; }
.kpi .v { font-size: 21px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
.kpi .n { color: var(--muted); font-size: 11px; margin-top: 2px; }
.kpi .sub { color: var(--muted); font-size: 11.5px; margin-top: 5px; line-height: 1.55; }
.kpi .sub b { font-variant-numeric: tabular-nums; }
.kpi .sub .up { color: var(--up); }
.kpi .sub .down { color: var(--down); }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 6px; margin-bottom: 18px; overflow: hidden; }
.card-h { padding: 14px 18px 0; display: flex; align-items: baseline; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
.card-h h2 { margin: 0; font-size: 15px; font-weight: 700; letter-spacing: .2px; }
.card-h .hint { color: var(--muted); font-size: 12px; }
.card-b { padding: 14px 18px 18px; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { padding: 9px 10px; border-bottom: 1px solid var(--line); text-align: right; font-size: 13px; white-space: nowrap; }
th {
  background: #f7f9fb; color: var(--muted); font-weight: 600; font-size: 12px;
  border-top: 1px solid var(--line); letter-spacing: .2px;
}
th:first-child, td:first-child { text-align: left; }
tbody tr:hover { background: #fafcfe; }
tbody tr:last-child td { border-bottom: none; }
.up { color: var(--up); }
.down { color: var(--down); }
.muted { color: var(--muted); }
.mono { font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace; font-size: 12px; }
.right { text-align: right; }
.nowrap { white-space: nowrap; }
.chart-box { position: relative; height: 360px; }
.chart-box.tall { height: 420px; }
.chart-box.short { height: 280px; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
.pos-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 14px; }
.pos-card { border: 1px solid var(--line); border-radius: 6px; padding: 12px 14px; background: #fcfdfe; }
.pos-card h3 { margin: 0 0 8px; font-size: 13px; font-weight: 700; }
.pos-card h3 a { color: var(--text); }
.pos-card ul { list-style: none; margin: 0; padding: 0; }
.pos-card li { display: flex; justify-content: space-between; gap: 10px; font-size: 12.5px; padding: 3px 0; border-bottom: 1px dashed #eef1f5; }
.pos-card li:last-child { border-bottom: none; }
.pos-card li b { font-variant-numeric: tabular-nums; }
.pos-card .empty { color: var(--muted); font-size: 12.5px; }
.tag { display: inline-block; padding: 1px 7px; border-radius: 3px; font-size: 11px; background: #eef2f7; color: var(--muted); }
.note {
  background: #fbf7ec; border-left: 3px solid var(--gold); padding: 12px 16px; border-radius: 4px;
  font-size: 13px; color: #4a3f1a; line-height: 1.75; margin: 14px 0 0;
}
.note.blue { background: #eef5fb; border-left-color: var(--accent); color: #173a56; }
.concl { list-style: none; margin: 0; padding: 0; }
.concl li { display: flex; gap: 12px; padding: 11px 0; border-bottom: 1px dashed var(--line); font-size: 13.5px; line-height: 1.75; }
.concl li:last-child { border-bottom: none; }
.concl .idx {
  flex: 0 0 22px; height: 22px; border-radius: 50%; background: var(--navy); color: #fff;
  font-size: 12px; font-weight: 700; display: flex; align-items: center; justify-content: center; margin-top: 2px;
}
.concl b { font-weight: 700; }
.year-table th:first-child, .year-table td:first-child { width: 96px; }
.year-table td { font-size: 12.5px; }
.year-table td.heat { font-weight: 600; }
.kpi .v { line-height: 1.25; }
.filters { margin: 6px 0 10px; }
.filters input {
  padding: 6px 11px; border: 1px solid #d7dfe8; border-radius: 4px; width: 250px; font-size: 13px;
  background: #fff; color: var(--text);
}
.filters input:focus { outline: none; border-color: var(--accent); }
.footer { color: var(--muted); font-size: 12px; text-align: center; padding: 12px 0 0; line-height: 1.9; }
.scroll { overflow-x: auto; }
.crumb { font-size: 12px; color: var(--muted); margin-bottom: 10px; }
.crumb a { color: var(--muted); }
.stat-row { display: flex; flex-wrap: wrap; gap: 22px; margin: 0 0 12px; font-size: 12.5px; color: var(--muted); }
.stat-row b { color: var(--text); font-variant-numeric: tabular-nums; }

/* ---------- 官网风落地页 ---------- */
body.landing { background: #f5f7fa; }
body.landing .topbar { position: absolute; left: 0; right: 0; background: transparent; }
body.landing .masthead-in { padding-top: 108px; }
.masthead {
  position: relative;
  background-color: #071a2d;
  background-image:
    radial-gradient(1000px 420px at 82% -12%, rgba(56,140,210,.38), transparent 62%),
    radial-gradient(720px 360px at 6% 112%, rgba(31,111,178,.28), transparent 64%),
    linear-gradient(180deg, #071a2d 0%, #0a2138 100%);
  color: #fff;
  overflow: hidden;
}
.masthead::after {
  content: "";
  position: absolute; inset: 0;
  background-image: linear-gradient(rgba(255,255,255,.04) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.04) 1px, transparent 1px);
  background-size: 48px 48px;
  mask-image: linear-gradient(180deg, rgba(0,0,0,.55), transparent 78%);
  -webkit-mask-image: linear-gradient(180deg, rgba(0,0,0,.55), transparent 78%);
  pointer-events: none;
}
.masthead-in { position: relative; z-index: 2; padding: 60px 24px 46px; }
.eyebrow { font-size: 11px; letter-spacing: .24em; color: #63b0e6; font-weight: 600; text-transform: uppercase; }
.masthead h1 { font-size: 38px; line-height: 1.28; margin: 14px 0 14px; font-weight: 700; letter-spacing: .6px; }
.masthead .lead { max-width: 620px; margin: 0; color: rgba(255,255,255,.66); font-size: 15px; line-height: 1.85; }
.masthead .lead b { color: #fff; font-weight: 600; }
.masthead-cta { display: flex; gap: 12px; margin-top: 28px; flex-wrap: wrap; }
.btn {
  display: inline-flex; align-items: center; height: 40px; padding: 0 20px; border-radius: 4px;
  font-size: 13.5px; font-weight: 600; letter-spacing: .3px; transition: all .15s ease;
}
.btn.primary { background: #2f80c4; color: #fff; }
.btn.primary:hover { background: #3d92d8; text-decoration: none; }
.btn.ghost { color: rgba(255,255,255,.82); border: 1px solid rgba(255,255,255,.24); }
.btn.ghost:hover { color: #fff; border-color: rgba(255,255,255,.5); text-decoration: none; }
.masthead-stats {
  display: grid; grid-template-columns: repeat(4, 1fr);
  margin-top: 40px; border: 1px solid rgba(255,255,255,.1); border-radius: 8px; overflow: hidden;
  background: rgba(255,255,255,.07); gap: 1px;
}
.ms { background: rgba(8,28,49,.9); padding: 16px 18px; }
.ms .k { font-size: 12px; color: rgba(255,255,255,.52); letter-spacing: .4px; }
.ms .v { font-size: 25px; font-weight: 700; margin-top: 6px; font-variant-numeric: tabular-nums; line-height: 1.2; }
.ms .n { font-size: 11.5px; color: rgba(255,255,255,.44); margin-top: 5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ms .v.up { color: #ff8a7a; }
.masthead-foot { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-top: 18px; font-size: 12px; color: rgba(255,255,255,.45); }
.dot { width: 6px; height: 6px; border-radius: 50%; background: #3ecf8e; display: inline-block; box-shadow: 0 0 0 3px rgba(62,207,142,.18); }
.dot.warn { background: #f0a63a; box-shadow: 0 0 0 3px rgba(240,166,58,.18); }
.sec { margin-top: 30px; }
.sec-head { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; margin-bottom: 12px; }
.sec-head h2 { margin: 0; font-size: 17px; font-weight: 700; letter-spacing: .3px; }
.sec-head a { font-size: 12.5px; color: var(--accent); }
.card.flat { border: 1px solid #e4e9f0; border-radius: 8px; box-shadow: 0 1px 2px rgba(16,35,54,.04); }
.landing .strategy-name a { color: var(--navy); }
.landing table th { background: #f8fafc; border-top: none; }


/* ---------- 关于我们 / 联系方式 ---------- */
.about-hero { padding: 54px 24px 40px; }
.about-hero h1 { font-size: 32px; margin: 12px 0 14px; }
.about-hero .lead { max-width: 700px; }
.contact-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 16px; }
.contact-card {
  background: #fff; border: 1px solid #e4e9f0; border-radius: 8px; padding: 20px;
  display: flex; flex-direction: column; gap: 10px; box-shadow: 0 1px 2px rgba(16,35,54,.04);
}
.contact-card .ico {
  width: 40px; height: 40px; border-radius: 8px; background: #eef4fa; color: var(--accent);
  display: flex; align-items: center; justify-content: center; font-size: 18px; font-weight: 700;
}
.contact-card h3 { margin: 2px 0 0; font-size: 15px; font-weight: 700; }
.contact-card .val { font-size: 16px; font-weight: 700; color: var(--navy); word-break: break-all; }
.contact-card .val a { color: var(--navy); }
.contact-card p { margin: 0; color: var(--muted); font-size: 12.5px; line-height: 1.7; }
.qr-box {
  width: 168px; height: 168px; border: 1px solid #e4e9f0; border-radius: 8px;
  display: flex; align-items: center; justify-content: center; background: #fff; padding: 8px;
}
.qr-box img, .qr-box canvas { width: 100%; height: 100%; object-fit: contain; display: block; }
.qr-ph {
  width: 168px; height: 168px; border: 1px dashed #c7d3e0; border-radius: 8px;
  display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 6px;
  color: var(--muted); font-size: 12px; text-align: center; background: #fafcfe; padding: 12px;
}
.qr-ph b { font-size: 13px; color: var(--navy); }
.about-block { max-width: 820px; line-height: 1.95; color: #33475b; font-size: 14px; }
.about-block p { margin: 0 0 12px; }
.about-block b { color: var(--navy); }

@media (max-width: 900px) {
  .kpis { grid-template-columns: repeat(2, 1fr); }
  .masthead-in { padding: 42px 16px 34px; }
  .masthead h1 { font-size: 28px; }
  .masthead-stats { grid-template-columns: repeat(2, 1fr); }
  .grid2 { grid-template-columns: 1fr; }
  .topbar { padding: 0 14px; }
  .wrap { padding: 18px 14px 40px; }
  .brand span { display: none; }
  .nav a { margin-left: 12px; }
  table { font-size: 12px; }
  th, td { padding: 7px 7px; }
}
"""

POS_EXTRA_CSS = """
.action-buy { color: var(--up); font-weight: 600; }
.action-sell { color: var(--down); font-weight: 600; }
.action-adjust { color: #b98b2e; font-weight: 600; }
"""


# ---------------------------------------------------------------------------
# 格式化工具
# ---------------------------------------------------------------------------

def esc(s: Any) -> str:
    return html_lib.escape(str(s), quote=True)


def pct(x: Optional[float], digits: int = 2, signed: bool = False) -> str:
    if x is None:
        return "—"
    v = float(x) * 100
    if signed:
        return f"{v:+.{digits}f}%"
    return f"{v:.{digits}f}%"


def num(x: Optional[float], digits: int = 2) -> str:
    if x is None:
        return "—"
    return f"{float(x):.{digits}f}"


def cls_of(x: Optional[float]) -> str:
    if x is None:
        return ""
    return "up" if x >= 0 else "down"


def pct_cell(x: Optional[float], digits: int = 2, signed: bool = False) -> str:
    if x is None:
        return '<td class="muted">—</td>'
    return f'<td class="{cls_of(x)}">{pct(x, digits, signed)}</td>'


def safe_name(res: Dict[str, Any]) -> str:
    return res["name"].replace(" ", "_").replace("(", "").replace(")", "")


def slug_of(res: Dict[str, Any]) -> str:
    p = res.get("_toml_path")
    if p is not None:
        return Path(p).stem
    return safe_name(res)


def as_of_of(res: Dict[str, Any]) -> str:
    return res["nav"].index[-1].strftime("%Y-%m-%d")


def start_of(res: Dict[str, Any]) -> str:
    return res["nav"].index[0].strftime("%Y-%m-%d")


def now_cn() -> str:
    return datetime.now(TZ_CN).strftime("%Y-%m-%d %H:%M")


BENCH_CODE = "510300.SH"
BENCH_NAME = "沪深300ETF"
_BENCH_CACHE: Dict[str, Any] = {}


def load_benchmark() -> Optional[pd.Series]:
    """读取基准 510300.SH 的后复权收盘价（date index）"""
    if "bench" in _BENCH_CACHE:
        return _BENCH_CACHE["bench"]
    path = BASE_DIR / "data" / f"{BENCH_CODE}.csv"
    if not path.exists():
        _BENCH_CACHE["bench"] = None
        return None
    df = pd.read_csv(path, parse_dates=["date"])
    if df.empty:
        _BENCH_CACHE["bench"] = None
        return None
    ser = df.set_index("date")["adj_close"].sort_index()
    _BENCH_CACHE["bench"] = ser
    return ser


def bench_window(start: str, end: str) -> Optional[pd.DataFrame]:
    """基准在 [start, end] 区间内的净值（归一为 1）与指标"""
    ser = load_benchmark()
    if ser is None:
        return None
    s = ser[(ser.index >= pd.Timestamp(start)) & (ser.index <= pd.Timestamp(end))]
    if s.empty:
        return None
    nav = s / s.iloc[0]
    m = calc_metrics(nav, 0)
    return {"nav": nav, "metrics": m, "start": nav.index[0].strftime("%Y-%m-%d"),
            "end": nav.index[-1].strftime("%Y-%m-%d")}


# ---------------------------------------------------------------------------
# 图表数据
# ---------------------------------------------------------------------------

def cum_points(nav: pd.Series, step: int = 1) -> List[Tuple[str, float]]:
    base = float(nav.iloc[0])
    out: List[Tuple[str, float]] = []
    n = len(nav)
    for i, (d, v) in enumerate(nav.items()):
        if step > 1 and i % step != 0 and i != n - 1:
            continue
        out.append((d.strftime("%Y-%m-%d"), round(float(v) / base - 1.0, 5)))
    return out


def dd_points(nav: pd.Series, step: int = 1) -> List[Tuple[str, float]]:
    cm = nav.cummax()
    out: List[Tuple[str, float]] = []
    n = len(nav)
    for i, (d, v) in enumerate(nav.items()):
        if step > 1 and i % step != 0 and i != n - 1:
            continue
        out.append((d.strftime("%Y-%m-%d"), round(float(v / cm.loc[d]) - 1.0, 5)))
    return out


def align_datasets(
    series: List[Tuple[str, List[Tuple[str, float]]]], color_of: List[str], step: int = 5
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """把多条 (date, value) 序列对齐到统一 labels 上，labels 可按 step 降采样"""
    all_dates = sorted({d for _, pts in series for d, _ in pts})
    if step > 1:
        keep = all_dates[::step]
        if all_dates and keep[-1] != all_dates[-1]:
            keep.append(all_dates[-1])
        labels = keep
    else:
        labels = all_dates
    label_set = set(labels)

    datasets = []
    for (name, pts), color in zip(series, color_of):
        mp = {d: v for d, v in pts}
        data = [mp.get(d) if d in label_set else None for d in labels]
        datasets.append(
            {
                "label": name,
                "data": data,
                "borderColor": color,
                "backgroundColor": color,
                "borderWidth": 1.7,
                "fill": False,
                "tension": 0.1,
                "pointRadius": 0,
                "pointHoverRadius": 3,
                "spanGaps": True,
            }
        )
    return labels, datasets


def heat_bg(x: float) -> str:
    """按收益正负给逐年收益单元格上浅色底（涨红跌绿）"""
    a = min(abs(x) / 0.35, 1.0) * 0.16 + 0.03
    if x >= 0:
        return f"background: rgba(192,57,43,{a:.2f});"
    return f"background: rgba(30,142,106,{a:.2f});"


def kpi_item(k: str, v: str, c: str = "", small: bool = False, sub: str = "") -> str:
    style = ' style="font-size:15px"' if small else ""
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    return (f'<div class="kpi"><div class="k">{esc(k)}</div>'
            f'<div class="v {c}"{style}>{esc(v)}</div>{sub_html}</div>')


# ---------------------------------------------------------------------------
# 页面骨架
# ---------------------------------------------------------------------------

def topbar(as_of: str, active: str = "index") -> str:
    nav_items = [
        ("index.html", "总览", "index"),
        ("all.html", "策略对比", "all"),
        ("screen_etf.html", "ETF筛选", "screen_etf"),
        ("about.html", "关于我们", "about"),
    ]
    links = "".join(
        f'<a href="{href}" class="{"active" if key == active else ""}">{esc(title)}</a>'
        for href, title, key in nav_items
    )
    brand = _cfg("brand", "name", "量化策略研究看板")
    return f"""
<div class="topbar">
  <a class="brand" href="index.html" style="color:#fff;text-decoration:none">{esc(brand)}<span>数据截至 {esc(as_of)}</span></a>
  <div class="nav">{links}</div>
</div>"""


SEO_BASE_DEFAULT = "https://ailabx.github.io/agilab/quant/"
SEO_KEYS_DEFAULT = (
    "量化策略,量化回测,ETF轮动,ETF筛选,策略对比,因子研究,净值曲线,回撤分析,"
    "量化研究平台,RSRS,trend_score,沪深300ETF,510300"
)


def site_url() -> str:
    """站点绝对根地址（canonical / og:url / sitemap 用），可在 site_config.toml 的 [seo] 覆盖"""
    base = _cfg("seo", "site_url", SEO_BASE_DEFAULT).strip()
    return base if base.endswith("/") else base + "/"


def seo_keywords(extra: str = "") -> str:
    base = _cfg("seo", "keywords", SEO_KEYS_DEFAULT)
    extra = (extra or "").strip()
    return f"{base},{extra}" if extra else base


def _jsonld_script(objs: List[Dict[str, Any]]) -> str:
    if not objs:
        return ""
    payload = json.dumps(objs if len(objs) > 1 else objs[0], ensure_ascii=False, indent=None)
    payload = payload.replace("</", "<\\/")
    return f'<script type="application/ld+json">{payload}</script>\n'


def seo_head(
    title: str,
    desc: str,
    canonical: str = "",
    keywords: str = "",
    og_type: str = "website",
    crumbs: Optional[List[Tuple[str, str]]] = None,
    jsonld: Optional[Dict[str, Any]] = None,
    indexable: bool = True,
) -> str:
    """生成 <head> 里的 TDK / canonical / OG / Twitter / JSON-LD"""
    base = site_url()
    brand = _cfg("brand", "name", "量化策略研究平台")
    url = (base + canonical.lstrip("/")) if canonical else base
    img = base + _cfg("seo", "og_image", "assets/og_cover.png").lstrip("/")
    desc = " ".join((desc or "").split())[:300]
    kw = seo_keywords(keywords)
    lines = [
        f'<title>{esc(title)}</title>',
        f'<meta name="description" content="{esc(desc)}">',
        f'<meta name="keywords" content="{esc(kw)}">',
        f'<meta name="robots" content="{"index,follow" if indexable else "noindex,nofollow"}">',
        f'<meta name="author" content="{esc(brand)}">',
        f'<link rel="canonical" href="{esc(url)}">',
        '<meta name="theme-color" content="#0b2239">',
        f'<meta name="applicable-device" content="pc,mobile">',
        # Open Graph
        f'<meta property="og:type" content="{esc(og_type)}">',
        f'<meta property="og:site_name" content="{esc(brand)}">',
        f'<meta property="og:locale" content="zh_CN">',
        f'<meta property="og:title" content="{esc(title)}">',
        f'<meta property="og:description" content="{esc(desc)}">',
        f'<meta property="og:url" content="{esc(url)}">',
        f'<meta property="og:image" content="{esc(img)}">',
        '<meta property="og:image:width" content="1200">',
        '<meta property="og:image:height" content="630">',
        # Twitter Card
        '<meta name="twitter:card" content="summary_large_image">',
        f'<meta name="twitter:title" content="{esc(title)}">',
        f'<meta name="twitter:description" content="{esc(desc)}">',
        f'<meta name="twitter:image" content="{esc(img)}">',
        '<link rel="icon" type="image/svg+xml" href="assets/favicon.svg">',
    ]

    # 结构化数据：页面自身 + 面包屑
    ld: List[Dict[str, Any]] = []
    if jsonld:
        if isinstance(jsonld, list):
            ld.extend(jsonld)
        else:
            ld.append(jsonld)
    if crumbs:
        items = []
        for i, (name, href) in enumerate(crumbs, start=1):
            it: Dict[str, Any] = {"@type": "ListItem", "position": i, "name": name}
            if href:
                it["item"] = base + href.lstrip("/")
            items.append(it)
        ld.append({"@context": "https://schema.org", "@type": "BreadcrumbList", "itemListElement": items})

    return ("\n".join(lines) + "\n" + _jsonld_script(ld)).rstrip("\n")


def page_shell(
    title: str,
    as_of: str,
    active: str,
    body: str,
    scripts: str = "",
    body_class: str = "",
    desc: str = "",
    keywords: str = "",
    canonical: str = "",
    og_type: str = "website",
    crumbs: Optional[List[Tuple[str, str]]] = None,
    jsonld: Optional[Dict[str, Any]] = None,
    indexable: bool = True,
) -> str:
    scripts_block = f"<script>{scripts}</script>" if scripts else ""
    cls = f' class="{body_class}"' if body_class else ""
    head_extra = seo_head(
        title=title, desc=desc, canonical=canonical, keywords=keywords,
        og_type=og_type, crumbs=crumbs, jsonld=jsonld, indexable=indexable,
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
{head_extra}
<style>{CSS}{POS_EXTRA_CSS}</style>
<script src="assets/chart.umd.min.js"></script>
<script src="assets/qrcode.min.js"></script>
</head>
<body{cls}>
{topbar(as_of, active)}
{body}
{scripts_block}
</body>
</html>
"""


def footer_block(extra: str = "", brief: bool = False) -> str:
    note = f"<div>{extra}</div>" if extra else ""
    if brief:
        return f"""
<div class="wrap" style="padding-top:0">
  <div class="footer">{note}历史回测数据，不构成投资建议。</div>
</div>"""
    return f"""
<div class="wrap" style="padding-top:0">
  <div class="footer">
    {note}
    本页面由 GitHub Actions 自动更新：数据下载 → 全策略回测 → 静态站点发布。所有业绩均为历史回测，不包含冲击成本、涨跌停无法成交、申赎限额等实盘约束，不构成投资建议。
  </div>
</div>"""


# ---------------------------------------------------------------------------
# 页面：策略详情
# ---------------------------------------------------------------------------

def build_strategy_page(res: Dict[str, Any], as_of_all: str, color: str) -> str:
    name = res["name"]
    nav = res["nav"]
    m = res["metrics"]
    slug = slug_of(res)
    as_of = as_of_of(res)
    start = start_of(res)

    cum = cum_points(nav)
    dd = dd_points(nav)

    # ---- 基准（510300.SH）同区间指标 ----
    bw = bench_window(start, as_of)
    bm = bw["metrics"] if bw else None
    bench_label = f"{BENCH_NAME} {BENCH_CODE}"

    def _sub(pair: str, diff: Optional[float] = None, pp: bool = True) -> str:
        """KPI 卡片第二行：基准值 + 可选差值（pp 为百分点，否则为绝对差）"""
        if not bm:
            return ""
        txt = f'基准 <b class="muted">{esc(pair)}</b>'
        if diff is not None:
            d = f"{diff*100:+.2f}pp" if pp else f"{diff:+.2f}"
            txt += f' · <b class="{cls_of(diff)}">{d}</b>'
        return txt

    calmar = m["annual_return"] / abs(m["max_drawdown"]) if m["max_drawdown"] else 0.0
    b_calmar = (bm["annual_return"] / abs(bm["max_drawdown"])) if (bm and bm["max_drawdown"]) else None

    kpi_html = "".join([
        kpi_item("年化收益", pct(m["annual_return"]), cls_of(m["annual_return"]),
                 sub=_sub(pct(bm["annual_return"]), m["annual_return"] - bm["annual_return"]) if bm else ""),
        kpi_item("年化波动", pct(m["annual_vol"]),
                 sub=_sub(pct(bm["annual_vol"])) if bm else ""),
        kpi_item("夏普比率", num(m["sharpe"]),
                 sub=_sub(num(bm["sharpe"]), m["sharpe"] - bm["sharpe"], pp=False) if bm else ""),
        kpi_item("最大回撤", pct(m["max_drawdown"]), "down",
                 sub=_sub(pct(bm["max_drawdown"]), m["max_drawdown"] - bm["max_drawdown"]) if bm else ""),
        kpi_item("累计收益", pct(m["total_return"], 1), cls_of(m["total_return"]),
                 sub=_sub(pct(bm["total_return"], 1), m["total_return"] - bm["total_return"]) if bm else ""),
        kpi_item("Calmar", num(calmar),
                 sub=_sub(num(b_calmar), calmar - b_calmar, pp=False) if b_calmar is not None else ""),
        kpi_item("交易笔数", str(m["n_rebalance"])),
        kpi_item("回测区间", f"{start} ~ {as_of}", small=True),
    ])

    # ---- 逐年收益（含基准列） ----
    yrs = sorted(m["yearly"].keys())
    by_yearly = bm["yearly"] if bm else {}
    yrows = []
    for y in yrs:
        v = m["yearly"][y]
        bv = by_yearly.get(y)
        cells = (f'<td class="{cls_of(v)}" style="{heat_bg(v)}">{pct(v)}</td>')
        if bm:
            bcell = (f'<td class="{cls_of(bv)}" style="{heat_bg(bv)}">{pct(bv)}</td>'
                     if bv is not None else '<td class="muted">—</td>')
            cells += bcell
        yrows.append(f'<tr><td><b>{y}</b></td>{cells}</tr>')
    yhead = '<th>年份</th><th>策略收益</th>' + (f'<th>基准 {BENCH_CODE}</th>' if bm else '')
    yearly_card = f"""
    <div class="card">
      <div class="card-h"><h2>逐年收益</h2><span class="hint">单年度区间收益，未年化{' · 基准 ' + BENCH_CODE if bm else ''}</span></div>
      <div class="card-b scroll">
        <table class="year-table"><thead><tr>{yhead}</tr></thead><tbody>{"".join(yrows)}</tbody></table>
      </div>
    </div>"""

    # ---- 当前持仓 ----
    positions = res.get("positions", [])
    if positions:
        pos_rows = "".join(
            f'<tr><td><b>{esc(p["symbol"])}</b></td><td style="text-align:left">{esc(p["name"])}</td>'
            f'<td>{pct(p["weight"], 2)}</td></tr>'
            for p in sorted(positions, key=lambda x: -x["weight"])
        )
        total_w = sum(p["weight"] for p in positions)
        pos_html = f"""
        <div class="stat-row">
          <span>持仓数 <b>{len(positions)}</b></span>
          <span>合计权重 <b>{pct(total_w)}</b></span>
          <span>现金 <b>{pct(max(1 - total_w, 0))}</b></span>
          <span>持仓日期 <b>{esc(as_of)}</b></span>
        </div>
        <div class="scroll"><table><thead><tr><th>代码</th><th style="text-align:left">名称</th><th>权重</th></tr></thead>
        <tbody>{pos_rows}</tbody></table></div>"""
    else:
        pos_html = '<div class="muted">当前空仓</div>'

    # ---- 调仓记录（仅最近 3 个月，以回测最后一个交易日为基准） ----
    all_trades = sorted(res.get("trades", []), key=lambda x: x["date"], reverse=True)
    cutoff = (nav.index[-1] - pd.DateOffset(months=3)).strftime("%Y%m%d")
    trades = [t for t in all_trades if str(t["date"]) >= cutoff]
    trade_rows = []
    for t in trades:
        act = str(t.get("action", ""))
        act_cls = "action-buy" if ("买" in act or "加" in act) else ("action-sell" if ("卖" in act or "减" in act) else "action-adjust")
        trade_rows.append(
            f'<tr><td class="nowrap mono">{esc(t["date"])}</td><td><b>{esc(t["symbol"])}</b></td>'
            f'<td style="text-align:left">{esc(t.get("name", ""))}</td>'
            f'<td class="{act_cls}">{esc(act)}</td>'
            f'<td>{pct(t.get("prev_weight"), 2)}</td><td>{pct(t.get("target_weight"), 2)}</td></tr>'
        )
    if not trade_rows:
        trade_rows.append('<tr><td colspan="6" class="muted">（最近 3 个月无调仓记录）</td></tr>')

    body = f"""
<div class="wrap">
  <div class="crumb"><a href="index.html">总览</a> / 策略详情</div>
  <div class="hero">
    <div>
      <h1>{esc(name)}</h1>
      <div class="sub">数据截至 {esc(as_of)} · {esc(res.get("freq_note", ""))} · 单边成本见 TOML</div>
    </div>
    <div><span class="tag">{esc(res.get("_kind", "策略"))}</span></div>
  </div>

  <div class="kpis">{kpi_html}</div>

  <div class="card">
    <div class="card-h"><h2>累计收益曲线</h2><span class="hint">{esc(start)} 起，起点归一为 0% · 对比基准 {BENCH_CODE}</span></div>
    <div class="card-b"><div class="chart-box tall"><canvas id="cumChart"></canvas></div></div>
  </div>

  <div class="card">
    <div class="card-h"><h2>回撤曲线</h2><span class="hint">相对历史最高点的回撤幅度 · 含基准 {BENCH_CODE}</span></div>
    <div class="card-b"><div class="chart-box"><canvas id="ddChart"></canvas></div></div>
  </div>

  {yearly_card}

  <div class="card">
    <div class="card-h"><h2>当前持仓（{esc(as_of)}）</h2><span class="hint">按权重降序</span></div>
    <div class="card-b">{pos_html}</div>
  </div>

  <div class="card">
    <div class="card-h"><h2>历史调仓记录</h2><span class="hint">最近 3 个月（{esc(cutoff[:4])}-{esc(cutoff[4:6])}-{esc(cutoff[6:])} 起）· 倒序 · 共 {len(trades)} 笔</span></div>
    <div class="card-b">
      <div class="filters"><input type="text" id="tradeFilter" placeholder="输入代码 / 名称 / 日期 / 动作过滤..." onkeyup="filterTrades()"></div>
      <div class="scroll"><table id="tradeTable"><thead><tr><th>日期</th><th>代码</th><th style="text-align:left">名称</th><th>动作</th><th>前权重</th><th>目标权重</th></tr></thead>
      <tbody>{"".join(trade_rows)}</tbody></table></div>
    </div>
  </div>
</div>
{footer_block()}
"""

    # 基准曲线（与策略同区间、同日期轴）
    bench_cum_pts = {}
    bench_dd_pts = {}
    if bw is not None:
        bnav = bw["nav"]
        bbase = float(bnav.iloc[0])
        bcm = bnav.cummax()
        for d, v in bnav.items():
            ds = d.strftime("%Y-%m-%d")
            bench_cum_pts[ds] = round(float(v) / bbase - 1.0, 5)
            bench_dd_pts[ds] = round(float(v / bcm.loc[d]) - 1.0, 5)

    scripts = CHART_HELPERS + f"""
var cumLabels = {json.dumps([p[0] for p in cum])};
var cumData = {json.dumps([{"label": name, "data": [p[1] for p in cum], "borderColor": color, "backgroundColor": color, "borderWidth": 1.7, "fill": False, "tension": 0.1, "pointRadius": 0, "pointHoverRadius": 3}], ensure_ascii=False)};
var benchCum = {json.dumps(bench_cum_pts, ensure_ascii=False)};
if (Object.keys(benchCum).length) {{
  var bc = cumLabels.map(function (d) {{ return benchCum[d] === undefined ? null : benchCum[d]; }});
  cumData.push({{label: "基准 {BENCH_CODE}", data: bc, borderColor: "#9aa7b4", backgroundColor: "#9aa7b4", borderWidth: 1.4, borderDash: [5, 4], fill: false, tension: 0.1, pointRadius: 0, pointHoverRadius: 3}});
}}
var ddLabels = {json.dumps([p[0] for p in dd])};
var ddData = {json.dumps([{"label": "策略回撤", "data": [p[1] for p in dd], "borderColor": "#c0392b", "backgroundColor": "#c0392b", "borderWidth": 1.5, "fill": True, "tension": 0.1, "pointRadius": 0, "pointHoverRadius": 3}], ensure_ascii=False)};
ddData[0].backgroundColor = "rgba(192,57,43,0.10)";
var benchDd = {json.dumps(bench_dd_pts, ensure_ascii=False)};
if (Object.keys(benchDd).length) {{
  var bd = ddLabels.map(function (d) {{ return benchDd[d] === undefined ? null : benchDd[d]; }});
  ddData.push({{label: "基准 {BENCH_CODE}", data: bd, borderColor: "#9aa7b4", backgroundColor: "rgba(154,167,180,0.10)", borderWidth: 1.4, borderDash: [5, 4], fill: true, tension: 0.1, pointRadius: 0, pointHoverRadius: 3}});
}}
makeLineChart('cumChart', cumLabels, cumData, {{maxTicks: 10}});
makeLineChart('ddChart', ddLabels, ddData, {{maxTicks: 10}});
function filterTrades() {{
  var q = document.getElementById('tradeFilter').value.toLowerCase();
  var rows = document.querySelectorAll('#tradeTable tbody tr');
  rows.forEach(function (r) {{
    var text = r.innerText.toLowerCase();
    r.style.display = text.indexOf(q) >= 0 ? '' : 'none';
  }});
}}
"""
    st_desc = (
        f"{name}：回测区间 {start} ~ {as_of}，年化收益 {pct(m['annual_return'])}、"
        f"夏普 {num(m['sharpe'])}、最大回撤 {pct(m['max_drawdown'])}、累计收益 {pct(m['total_return'], 1)}。"
        f"含净值曲线、回撤曲线、逐年收益、当前持仓与最近 3 个月调仓记录（数据截至 {as_of}）。"
    )
    st_title = f"{name} · 策略详情（年化 {pct(m['annual_return'])}｜回测与持仓） - 量化策略研究平台"
    st_ld = {
        "@context": "https://schema.org",
        "@type": "WebPage",
        "name": f"{name} · 策略详情",
        "description": st_desc,
        "url": site_url() + f"strategy_{slug}.html",
        "inLanguage": "zh-CN",
        "dateModified": f"{as_of}T18:00:00+08:00",
        "isPartOf": {"@type": "WebSite", "name": _cfg("brand", "name", "量化策略研究平台"), "url": site_url()},
    }
    return page_shell(
        st_title, as_of_all, "index", body, scripts,
        desc=st_desc,
        keywords=f"{name},策略详情,回测收益,净值曲线,最大回撤,夏普比率,当前持仓,调仓记录",
        canonical=f"strategy_{slug}.html",
        og_type="article",
        crumbs=[("总览", "index.html"), (name, f"strategy_{slug}.html")],
        jsonld=st_ld,
    )


# ---------------------------------------------------------------------------
# 页面：总览
# ---------------------------------------------------------------------------

def strategy_table_html(results: List[Dict[str, Any]], colors: List[str]) -> str:
    rows = []
    for i, res in enumerate(results):
        m = res["metrics"]
        slug = slug_of(res)
        pos = res.get("positions", [])
        if pos:
            top = max(pos, key=lambda x: x["weight"])
            pos_txt = f'{esc(top["name"])} {top["weight"]*100:.0f}%'
            if len(pos) > 1:
                pos_txt += f' 等 {len(pos)} 只'
        else:
            pos_txt = "空仓"
        rows.append(
            f'<tr>'
            f'<td><a href="strategy_{esc(slug)}.html"><b>{esc(res["name"])}</b></a></td>'
            f'<td class="muted mono nowrap">{start_of(res)[:4]} ~ {as_of_of(res)[:4]}</td>'
            f'<td class="{cls_of(m["annual_return"])}"><b>{pct(m["annual_return"])}</b></td>'
            f'<td>{num(m["sharpe"])}</td>'
            f'<td class="down">{pct(m["max_drawdown"])}</td>'
            f'<td class="{cls_of(m["total_return"])}">{pct(m["total_return"], 1)}</td>'
            f'<td>{m["n_rebalance"]}</td>'
            f'<td style="text-align:left" class="muted">{pos_txt}</td>'
            f'</tr>'
        )
    return f"""
    <div class="card" id="strategy-table">
      <div class="card-h"><h2>策略核心指标</h2><span class="hint">按年化收益降序 · 点击策略名查看详情</span></div>
      <div class="card-b scroll">
        <table>
          <thead><tr><th>策略</th><th>区间</th><th>年化</th><th>夏普</th><th>MDD</th><th>累计收益</th><th>交易笔数</th><th style="text-align:left">当前主仓</th></tr></thead>
          <tbody>{"".join(rows)}</tbody>
        </table>
      </div>
    </div>"""


def yearly_matrix_html(results: List[Dict[str, Any]]) -> str:
    years = sorted({y for r in results for y in r["metrics"]["yearly"]})
    head = "".join(f"<th>{esc(r['name'])}</th>" for r in results)
    rows = []
    for y in years:
        tds = []
        for r in results:
            v = r["metrics"]["yearly"].get(y)
            if v is None:
                tds.append('<td class="muted">—</td>')
            else:
                tds.append(f'<td class="heat {cls_of(v)}" style="{heat_bg(v)}">{pct(v)}</td>')
        rows.append(f"<tr><td><b>{y}</b></td>{''.join(tds)}</tr>")
    # 正收益年数
    tds = []
    for r in results:
        yv = r["metrics"]["yearly"]
        n_pos = sum(1 for v in yv.values() if v > 0)
        tds.append(f'<td class="muted">{n_pos}/{len(yv)}</td>')
    rows.append(f"<tr><td><b>正收益年数</b></td>{''.join(tds)}</tr>")
    return f"""
    <div class="card">
      <div class="card-h"><h2>逐年收益矩阵</h2><span class="hint">红涨绿跌 · 单元格底色深浅表示幅度</span></div>
      <div class="card-b scroll">
        <table class="year-table"><thead><tr><th>年份</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>
      </div>
    </div>"""


def build_index_page(
    results: List[Dict[str, Any]],
    status: Optional[Dict[str, Any]],
) -> str:
    as_of = max(as_of_of(r) for r in results) if results else now_cn()[:10]
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(results))]

    # ---- 首屏指标（取自真实回测结果） ----
    best = max(results, key=lambda r: r["metrics"]["annual_return"]) if results else None
    best_sharpe = max(results, key=lambda r: r["metrics"]["sharpe"]) if results else None
    best_dd = max(results, key=lambda r: r["metrics"]["max_drawdown"]) if results else None
    plus = max(
        (r for r in results if "v11_plus" in slug_of(r)),
        key=lambda r: r["metrics"]["annual_return"],
        default=best,
    )
    kpis = [
        ("年化收益", pct(plus["metrics"]["annual_return"]) if plus else "—",
         f'旗舰策略 · {esc(plus["name"])}' if plus else "", "up"),
        ("夏普比率", num(plus["metrics"]["sharpe"]) if plus else "—",
         f'旗舰策略 · {esc(plus["name"])}' if plus else "", ""),
        ("最大回撤", pct(plus["metrics"]["max_drawdown"]) if plus else "—",
         f'旗舰策略 · {esc(plus["name"])}' if plus else "", ""),
        ("覆盖策略", str(len(results)), f'数据截至 {esc(as_of)}', ""),
    ]
    stats_html = "".join(
        f'<div class="ms"><div class="k">{esc(k)}</div><div class="v {c}">{esc(v)}</div><div class="n">{n}</div></div>'
        for k, v, n, c in kpis
    )

    # ---- 状态等（仅一行小字，不展开） ----
    ok = status.get("ok", True) if status else True
    upd_txt = ""
    if status:
        upd_txt = (
            f'<span class="dot{"" if ok else " warn"}"></span>'
            f'{"数据已更新至最新交易日" if ok else "数据更新存在告警"} · {esc(status.get("finished_at") or "")}'
        )

    # ---- 图表数据（周度降采样） ----
    cum_series = [(r["name"], cum_points(r["nav"], step=5)) for r in results]
    labels, cum_ds = align_datasets(cum_series, colors, step=1)
    dd_series = [(r["name"], dd_points(r["nav"], step=5)) for r in results]
    _, dd_ds = align_datasets(dd_series, colors, step=1)

    body = f"""
<div class="masthead">
  <div class="wrap masthead-in">
    <div class="eyebrow">Quantitative Research Platform</div>
    <h1>量化策略研究平台</h1>
    <p class="lead">覆盖 ETF 趋势轮动、行业轮动与场外基金组合，<b>每日自动更新行情并重跑全部策略</b>。指标、净值曲线与持仓全部由回测结果直接生成，可追溯、可复现。</p>
    <div class="masthead-cta">
      <a class="btn primary" href="all.html">查看策略对比</a>
      <a class="btn ghost" href="#strategy-table">核心策略</a>
      <a class="btn ghost" href="about.html">联系我们</a>
    </div>
    <div class="masthead-stats">{stats_html}</div>
    <div class="masthead-foot">{upd_txt}<span>·</span><span>数据截至 {esc(as_of)}</span></div>
  </div>
</div>

<div class="wrap landing">
  {strategy_table_html(results, colors)}

  <div class="card flat">
    <div class="card-h"><h2>累计收益</h2><span class="hint">起点归一为 0% · 周度抽样</span></div>
    <div class="card-b"><div class="chart-box tall"><canvas id="cumChart"></canvas></div></div>
  </div>

  <div class="card flat">
    <div class="card-h"><h2>回撤对比</h2><span class="hint">相对各自历史最高点</span></div>
    <div class="card-b"><div class="chart-box"><canvas id="ddChart"></canvas></div></div>
  </div>

  {yearly_matrix_html(results)}
</div>
{footer_block(brief=True)}
"""

    scripts = CHART_HELPERS + f"""
var labels = {json.dumps(labels)};
var cumDatasets = {json.dumps(cum_ds, ensure_ascii=False)};
var ddDatasets = {json.dumps(dd_ds, ensure_ascii=False)};
ddDatasets.forEach(function (d) {{
  d.fill = true;
  d.backgroundColor = d.borderColor + '1a';
}});
makeLineChart('cumChart', labels, cumDatasets, {{maxTicks: 10}});
makeLineChart('ddChart', labels, ddDatasets, {{maxTicks: 10}});
"""
    brand = _cfg("brand", "name", "量化策略研究平台")
    idx_desc = (
        f"{brand}：覆盖 ETF 趋势轮动、行业轮动与场外基金组合的量化回测看板，"
        f"每日自动更新行情并重跑全部策略（数据截至 {as_of}）。"
        f"提供策略对比、净值曲线、回撤曲线、逐年收益、当前持仓与调仓记录，指标可追溯、可复现。"
    )
    idx_ld = [
        {
            "@context": "https://schema.org",
            "@type": "WebSite",
            "name": brand,
            "alternateName": _cfg("brand", "en", "Quantitative Research Platform"),
            "url": site_url(),
            "description": idx_desc,
            "inLanguage": "zh-CN",
            "potentialAction": {
                "@type": "SearchAction",
                "target": {"@type": "EntryPoint", "urlTemplate": site_url() + "index.html?q={search_term_string}"},
                "query-input": "required name=search_term_string",
            },
        },
        {
            "@context": "https://schema.org",
            "@type": "Organization",
            "name": brand,
            "url": site_url(),
            "email": _cfg("contact", "email", ""),
            "description": _cfg("intro", "desc", ""),
        },
    ]
    return page_shell(
        f"{brand} · 量化回测与策略对比（ETF 轮动 / 因子研究）",
        as_of, "index", body, scripts, body_class="landing",
        desc=idx_desc,
        keywords="量化策略研究平台,ETF轮动策略,ETF筛选,策略回测,净值曲线,回撤,夏普比率,因子研究",
        canonical="index.html",
        crumbs=[("总览", "index.html")],
        jsonld=idx_ld,
    )


# ---------------------------------------------------------------------------
# 页面：全部策略对比（兼容旧 all.html 入口）
# ---------------------------------------------------------------------------

def build_all_page(results: List[Dict[str, Any]]) -> str:
    as_of = max(as_of_of(r) for r in results)
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(results))]

    cum_series = [(r["name"], cum_points(r["nav"], step=5)) for r in results]
    labels, cum_ds = align_datasets(cum_series, colors, step=1)
    dd_series = [(r["name"], dd_points(r["nav"], step=5)) for r in results]
    _, dd_ds = align_datasets(dd_series, colors, step=1)

    rows = []
    for res in results:
        m = res["metrics"]
        rows.append(
            f'<tr><td><a href="strategy_{esc(slug_of(res))}.html"><b>{esc(res["name"])}</b></a></td>'
            f'<td class="mono nowrap muted">{start_of(res)} ~ {as_of_of(res)}</td>'
            f'<td class="{cls_of(m["annual_return"])}"><b>{pct(m["annual_return"])}</b></td>'
            f'<td>{pct(m["annual_vol"])}</td><td>{num(m["sharpe"])}</td>'
            f'<td class="down">{pct(m["max_drawdown"])}</td>'
            f'<td>{m["n_rebalance"]}</td>'
            f'<td class="{cls_of(m["total_return"])}">{pct(m["total_return"], 1)}</td></tr>'
        )

    body = f"""
<div class="wrap">
  <div class="crumb"><a href="index.html">总览</a> / 策略对比</div>
  <div class="hero">
    <div>
      <h1>策略综合对比</h1>
      <div class="sub">全部现役策略的指标、净值与回撤序列对比 · 数据截至 {esc(as_of)}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-h"><h2>核心指标对比</h2><span class="hint">按年化收益降序</span></div>
    <div class="card-b scroll">
      <table>
        <thead><tr><th>策略</th><th>区间</th><th>年化</th><th>年化波动</th><th>夏普</th><th>MDD</th><th>交易笔数</th><th>累计收益</th></tr></thead>
        <tbody>{"".join(rows)}</tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="card-h"><h2>累计收益对比</h2><span class="hint">起点归一为 0% · 周度抽样</span></div>
    <div class="card-b"><div class="chart-box tall"><canvas id="cumChart"></canvas></div></div>
  </div>

  <div class="card">
    <div class="card-h"><h2>回撤对比</h2><span class="hint">相对各自历史最高点</span></div>
    <div class="card-b"><div class="chart-box"><canvas id="ddChart"></canvas></div></div>
  </div>

  {yearly_matrix_html(results)}
</div>
{footer_block()}
"""
    scripts = CHART_HELPERS + f"""
var labels = {json.dumps(labels)};
var cumDatasets = {json.dumps(cum_ds, ensure_ascii=False)};
var ddDatasets = {json.dumps(dd_ds, ensure_ascii=False)};
ddDatasets.forEach(function (d) {{
  d.fill = true;
  d.backgroundColor = d.borderColor + '1a';
}});
makeLineChart('cumChart', labels, cumDatasets, {{maxTicks: 10}});
makeLineChart('ddChart', labels, ddDatasets, {{maxTicks: 10}});
"""
    all_desc = (
        f"全部 {len(results)} 个现役量化策略的核心指标对比（按年化收益降序）：年化收益、年化波动、夏普比率、"
        f"最大回撤、交易笔数与累计收益，并附累计收益曲线、回撤曲线与逐年收益矩阵（数据截至 {as_of}）。"
    )
    return page_shell(
        f"策略综合对比 · {len(results)} 个策略的年化/夏普/回撤与逐年收益 - 量化策略研究平台",
        as_of, "all", body, scripts,
        desc=all_desc,
        keywords="策略对比,策略排名,年化收益,夏普比率,最大回撤,逐年收益,量化策略",
        canonical="all.html",
        crumbs=[("总览", "index.html"), ("策略对比", "all.html")],
        jsonld={
            "@context": "https://schema.org",
            "@type": "CollectionPage",
            "name": "策略综合对比",
            "description": all_desc,
            "url": site_url() + "all.html",
            "inLanguage": "zh-CN",
            "isPartOf": {"@type": "WebSite", "name": _cfg("brand", "name", "量化策略研究平台"), "url": site_url()},
        },
    )


# ---------------------------------------------------------------------------
# 页面：关于我们 / 联系方式
# ---------------------------------------------------------------------------

def _qr_block(qr_path: str, fallback_text: str, label: str) -> str:
    """二维码区块：优先用真实图片（site/ 下已存在），否则用 JS 按文本生成占位二维码"""
    if qr_path:
        p = SITE_DIR / qr_path
        if p.exists():
            return f'<div class="qr-box"><img src="{esc(qr_path)}" alt="{esc(label)}"></div>'
    if fallback_text:
        return (f'<div class="qr-box" id="qr_{esc(label)}"></div>'
                f'<p style="font-size:11.5px;color:var(--muted);margin:0">扫码{esc(label)}（自动生成）</p>')
    return (f'<div class="qr-ph"><b>{esc(label)}</b><span>二维码待上传<br>放入 site/assets/ 并配置 site_config.toml</span></div>')


def build_about_page(as_of: str) -> str:
    brand = _cfg("brand", "name", "量化策略研究平台")
    en = _cfg("brand", "en", "Quantitative Research Platform")
    tagline = _cfg("brand", "tagline", "")
    intro_title = _cfg("intro", "title", "关于我们")
    intro_desc = _cfg("intro", "desc", "")
    intro_desc2 = _cfg("intro", "desc2", "")

    email = _cfg("contact", "email", "")
    wechat = _cfg("contact", "wechat", "")
    wechat_qr = _cfg("contact", "wechat_qr", "")
    xe_name = _cfg("xiaoe", "name", "小鹅通店铺")
    xe_title = _cfg("xiaoe", "title", "小鹅通店铺")
    xe_url = _cfg("xiaoe", "url", "")
    xe_desc = _cfg("xiaoe", "desc", "")
    xe_qr = _cfg("xiaoe", "qr", "")
    qq_name = _cfg("qq", "name", "QQ 交流群")
    qq_group = _cfg("qq", "group", "")
    qq_desc = _cfg("qq", "desc", "")
    qq_qr = _cfg("qq", "qr", "")
    per_qq = _cfg("personal", "qq", "")
    per_qr = _cfg("personal", "qr", "")
    per_desc = _cfg("personal", "desc", "商务合作 · 问题反馈 · 策略交流")

    cards: List[str] = []

    if xe_name and (xe_url or xe_qr or xe_desc):
        qr = _qr_block(xe_qr, xe_url, "访问店铺")
        url_html = f'<div class="val"><a href="{esc(xe_url)}" target="_blank" rel="noopener">{esc(xe_name)} →</a></div>' if xe_url else f'<div class="val">{esc(xe_name)}</div>'
        cards.append(f"""
        <div class="contact-card">
          <div class="ico">店</div>
          <h3>{esc(xe_title)}</h3>
          {url_html}
          <p>{esc(xe_desc)}</p>
          {qr}
        </div>""")

    if qq_group or qq_qr:
        qr = _qr_block(qq_qr, "", "QQ群二维码")
        val = f'<div class="val">群号 {esc(qq_group)}</div>' if qq_group else ''
        cards.append(f"""
        <div class="contact-card">
          <div class="ico">Q</div>
          <h3>{esc(qq_name)}</h3>
          {val}
          <p>{esc(qq_desc)}</p>
          {qr}
        </div>""")

    if wechat or email or per_qq:
        if wechat:
            qr = _qr_block(wechat_qr, wechat, "添加微信")
            title = "微信联系"
            val = f'<div class="val">{esc(wechat)}</div>'
        else:
            qr = _qr_block(per_qr, "", "QQ好友二维码") if (per_qr or per_qq) else ""
            title = "QQ / 邮箱联系"
            val = f'<div class="val">QQ {esc(per_qq)}</div>' if per_qq else f'<div class="val">{esc(email)}</div>'
        mail_html = f'<p>邮箱：<a href="mailto:{esc(email)}">{esc(email)}</a></p>' if email else ""
        cards.append(f"""
        <div class="contact-card">
          <div class="ico">{'微' if wechat else '联'}</div>
          <h3>{esc(title)}</h3>
          {val}
          {mail_html}
          <p>{esc(per_desc)}</p>
          {qr}
        </div>""")

    cards_html = "".join(cards) if cards else '<p class="muted">暂未配置联系方式，请在 site_config.toml 中填写。</p>'

    body = f"""
<div class="masthead">
  <div class="wrap masthead-in" style="padding-top:96px;padding-bottom:44px">
    <div class="crumb" style="color:rgba(255,255,255,.5);margin-bottom:14px"><a href="index.html" style="color:rgba(255,255,255,.55)">总览</a> / 关于我们</div>
    <div class="eyebrow">{esc(en)}</div>
    <h1 style="font-size:34px;margin:14px 0 12px">{esc(intro_title)}</h1>
    <p class="lead">{esc(tagline)}</p>
  </div>
</div>

<div class="wrap landing">
  <div class="card flat">
    <div class="card-h"><h2>{esc(brand)}</h2><span class="hint">About Us</span></div>
    <div class="card-b">
      <div class="about-block">
        <p>{esc(intro_desc)}</p>
        <p>{esc(intro_desc2)}</p>
      </div>
    </div>
  </div>

  <div class="sec">
    <div class="sec-head"><h2>联系我们</h2><span class="hint" style="color:var(--muted);font-size:12.5px">扫码或点击链接</span></div>
    <div class="contact-grid">{cards_html}</div>
  </div>

  <div class="note blue" style="margin-top:22px">
    商务合作、内容授权或问题反馈，也可直接发邮件至 <a href="mailto:{esc(email)}">{esc(email)}</a>。
  </div>
</div>
{footer_block(brief=True)}
"""

    # 自动生成二维码（无真实图片时）
    qr_js = []
    if wechat and not (wechat_qr and (SITE_DIR / wechat_qr).exists()):
        qr_js.append(f'new QRCode(document.getElementById("qr_添加微信"), {{text: "weixin://add/{wechat.replace(chr(34), "")}", width: 150, height: 150, correctLevel: QRCode.CorrectLevel.M}});')
    if xe_url and not (xe_qr and (SITE_DIR / xe_qr).exists()):
        qr_js.append(f'new QRCode(document.getElementById("qr_访问店铺"), {{text: {json.dumps(xe_url)}, width: 150, height: 150, correctLevel: QRCode.CorrectLevel.M}});')

    scripts = "\n".join(qr_js)
    ab_desc = (
        f"{intro_desc} {tagline} 联系方式：邮箱 {email}"
        + (f"，QQ 交流群 {qq_group}" if qq_group else "")
        + "。"
    )
    return page_shell(
        f"{brand} · 关于我们与联系方式",
        as_of, "about", body, scripts,
        desc=ab_desc,
        keywords="关于我们,联系方式,量化课程,量化交流群,策略交流",
        canonical="about.html",
        crumbs=[("总览", "index.html"), ("关于我们", "about.html")],
        jsonld={
            "@context": "https://schema.org",
            "@type": "AboutPage",
            "name": f"{brand} · 关于我们",
            "description": ab_desc,
            "url": site_url() + "about.html",
            "inLanguage": "zh-CN",
            "mainEntity": {
                "@type": "Organization",
                "name": brand,
                "email": email,
                "description": intro_desc,
            },
        },
    )


# ---------------------------------------------------------------------------
# 页面：场内 ETF 筛选（v11_plus 标的池）
# ---------------------------------------------------------------------------

SCREEN_CSS = """
.screen-table th.sortable { cursor: pointer; user-select: none; }
.screen-table th.sortable:hover { color: var(--accent); }
.screen-table th .arrow { font-size: 10px; margin-left: 3px; color: var(--accent); }
.screen-table td.sym { text-align: left; }
.screen-table td.sym .code { font-family: "SFMono-Regular", Consolas, monospace; font-size: 11.5px; color: var(--muted); margin-right: 6px; }
.screen-table tr.cash-row td { background: #fafcfe; }
.screen-table tr.is-hold td:first-child { border-left: 3px solid var(--up); }
.pill { display: inline-block; padding: 1px 7px; border-radius: 3px; font-size: 11px; }
.pill.hold { background: rgba(192,57,43,.1); color: var(--up); }
.pill.flat { background: #eef2f7; color: var(--muted); }
.pill.ok { background: rgba(30,142,106,.1); color: var(--down); }
.pill.no { background: #f1f4f8; color: var(--muted); }
.rule-list { margin: 0; padding-left: 18px; font-size: 13px; line-height: 1.9; }
.rule-list code { font-family: "SFMono-Regular", Consolas, monospace; font-size: 12px; background: #f1f4f8; padding: 1px 5px; border-radius: 3px; }
.screen-table td.sym a { display: inline-flex; align-items: baseline; gap: 0; color: var(--text); }
.screen-table td.sym a:hover { text-decoration: none; }
.screen-table td.sym a:hover b { color: var(--accent); text-decoration: underline; }
.two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
.chart-box.strip { height: 96px; }
.mini-h { font-size: 12px; color: var(--muted); margin-bottom: 4px; font-family: "SFMono-Regular", Consolas, monospace; }
@media (max-width: 860px) { .two-col { grid-template-columns: 1fr; } }
"""


def build_screen_etf_page(data: Dict[str, Any], as_of: str) -> str:
    name = data.get("toml", "v11_plus.toml")

    def cell_pct(v: Optional[float]) -> str:
        if v is None:
            return '<td class="muted">—</td>'
        return f'<td class="{cls_of(v)}">{v * 100:+.2f}%</td>'

    rows_html = []
    for r in data["rows"]:
        sid = "is-hold" if r["signal"] == 1 else ""
        hold_pill = '<span class="pill hold">持仓</span>' if r["signal"] == 1 else '<span class="pill flat">空仓</span>'
        # 买入/卖出条件满足数（如 "2/2"）
        buy_pill = (f'<span class="pill ok">{r["buy_count"]}/{r["buy_need"]} 满足</span>'
                    if r["buy_ok"] else f'<span class="pill no">{r["buy_count"]}/{r["buy_need"]}</span>')
        sell_pill = (f'<span class="pill ok">{r["sell_count"]}/{r["sell_need"]} 触发</span>'
                     if r["sell_ok"] else f'<span class="pill no">{r["sell_count"]}/{r["sell_need"]}</span>')
        rows_html.append(
            f'<tr class="{sid}" data-sym="{esc(r["symbol"])}">'
            f'<td class="right muted">{r["rank"]}</td>'
            f'<td class="sym"><a href="{esc(etf_page_name(r["symbol"]))}"><span class="code">{esc(r["symbol"])}</span><b>{esc(r["name"])}</b></a></td>'
            f'<td class="{cls_of(r["cs"])}"><b>{num(r["cs"], 2)}</b></td>'
            f'<td>{num(r["trend_score2"], 3)}</td>'
            f'<td class="{cls_of(r["rsrs_right"])}">{num(r["rsrs_right"], 2)}</td>'
            f'<td style="text-align:center">{buy_pill}</td>'
            f'<td style="text-align:center">{sell_pill}</td>'
            f'<td style="text-align:center">{hold_pill}</td>'
            f'{cell_pct(r["r1"])}{cell_pct(r["r5"])}{cell_pct(r["r20"])}{cell_pct(r["r120"])}'
            f'</tr>'
        )

    cash_html = ""
    cash = data.get("cash")
    if cash:
        cash_html = (
            f'<tr class="cash-row">'
            f'<td class="right muted">—</td>'
            f'<td class="sym"><a href="{esc(etf_page_name(cash["symbol"]))}"><span class="code">{esc(cash["symbol"])}</span><b>{esc(cash["name"])}</b></a> '
            f'<span class="tag">承接腿 · 不参与候选/排序</span></td>'
            f'<td class="muted">—</td><td class="muted">—</td><td class="muted">—</td>'
            f'<td style="text-align:center" class="muted">—</td>'
            f'<td style="text-align:center" class="muted">—</td>'
            f'<td style="text-align:center"><span class="pill flat">资金池</span></td>'
            f'{cell_pct(cash["r1"])}{cell_pct(cash["r5"])}{cell_pct(cash["r20"])}{cell_pct(cash["r120"])}'
            f'</tr>'
        )

    buy_rules = "".join(f"<li><code>{esc(x)}</code></li>" for x in data.get("buy_rules", []))
    sell_rules = "".join(f"<li><code>{esc(x)}</code></li>" for x in data.get("sell_rules", []))

    body = f"""
<style>{SCREEN_CSS}</style>
<div class="wrap">
  <div class="crumb"><a href="index.html">总览</a> / ETF 筛选</div>
  <div class="hero">
    <div>
      <h1>场内 ETF 筛选</h1>
      <div class="sub">标的池与指标来自 <span class="mono">{esc(name)}</span> · {esc(data.get("strategy_name", ""))} · 数据截至 {esc(data.get("as_of", as_of))}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-h">
      <h2>候选标的排名</h2>
      <span class="hint">默认按 TOML 的 order_by 降序 · 点击表头可切换排序 · 点击标的查看详情页（序列图对比 {BENCH_CODE}）</span>
    </div>
    <div class="card-b scroll">
      <table class="screen-table" id="etfTable">
        <thead>
          <tr>
            <th class="sortable" data-key="rank">#<span class="arrow"></span></th>
            <th style="text-align:left">标的</th>
            <th class="sortable" data-key="cs">排序分 cs_zscore<span class="arrow"></span></th>
            <th class="sortable" data-key="trend_score2">trend_score2<span class="arrow"></span></th>
            <th class="sortable" data-key="rsrs_right">rsrs_right<span class="arrow"></span></th>
            <th>买入条件</th>
            <th>卖出条件</th>
            <th>状态</th>
            <th class="sortable" data-key="r1">昨日<span class="arrow"></span></th>
            <th class="sortable" data-key="r5">一周<span class="arrow"></span></th>
            <th class="sortable" data-key="r20">20 日<span class="arrow"></span></th>
            <th class="sortable" data-key="r120">半年<span class="arrow"></span></th>
          </tr>
        </thead>
        <tbody>{"".join(rows_html)}{cash_html}</tbody>
      </table>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <div class="card-h"><h2>信号规则</h2><span class="hint">与回测引擎逐字一致</span></div>
      <div class="card-b">
        <div class="stat-row">
          <span>topk <b>{data.get("topk", 4)}</b></span>
          <span>buffer <b>{data.get("buffer", 1)}</b></span>
          <span>RSRS <b>n={data.get("rsrs", {}).get("n", 18)} / m={data.get("rsrs", {}).get("m", 600)}</b></span>
          <span>trend_score2 窗口 <b>{data.get("trend_period", 20)}</b></span>
        </div>
        <p class="note blue" style="margin:0 0 12px">
          买入需同时满足以下 <b>{data.get("buy_at_least_count", 2)}</b> 条：
          <ul class="rule-list">{buy_rules}</ul>
        </p>
        <p class="note" style="margin:0 0 12px">
          卖出满足以下任意 <b>{data.get("sell_at_least_count", 1)}</b> 条：
          <ul class="rule-list">{sell_rules}</ul>
        </p>
        <p class="muted" style="font-size:12px;line-height:1.8;margin:0">
          「买入条件」列显示当前满足条件的条数 / 要求条数；「卖出条件」同理。
          排序分 = TOML 中的 <span class="mono">{esc(data.get("order_by", ""))}</span>，
          即 trend_score2 在当日截面上的 zscore。
        </p>
      </div>
    </div>
    <div class="card">
      <div class="card-h"><h2>口径说明</h2><span class="hint">收益为后复权（adj_close）计算</span></div>
      <div class="card-b">
        <ul class="rule-list">
          <li>昨日：最近 1 个交易日收益</li>
          <li>一周：最近 5 个交易日收益</li>
          <li>20 日 / 半年：最近 20 / 120 个交易日收益</li>
          <li>trend_score2 = 对数价格加权最小二乘的年化收益 × R²（周期 {data.get("trend_period", 20)}）</li>
          <li>rsrs_right = RSRS 右偏标准分（β 的 n 日回归、标准化窗口 m 日）</li>
          <li>承接腿 <span class="mono">{esc(data.get("cash_symbol", ""))}</span> 只做闲置资金配置，不参与候选与排序</li>
          <li>全部数据来自本地 CSV，与页面「策略详情」同源；不构成投资建议</li>
        </ul>
      </div>
    </div>
  </div>
</div>
{footer_block(brief=True)}
"""

    scripts = r"""
(function () {
  var table = document.getElementById('etfTable');
  if (!table) return;
  var tbody = table.querySelector('tbody');
  var rows = Array.prototype.slice.call(tbody.querySelectorAll('tr'));
  var cashRows = rows.filter(function (r) { return r.classList.contains('cash-row'); });
  var dataRows = rows.filter(function (r) { return !r.classList.contains('cash-row'); });
  var state = { key: null, dir: -1 };

  function val(row, key) {
    var cell = row.children[{
      rank: 0, cs: 2, trend_score2: 3, rsrs_right: 4,
      r1: 8, r5: 9, r20: 10, r120: 11
    }[key]];
    if (!cell) return null;
    var t = cell.textContent.trim();
    if (t === '—' || t === '') return null;
    var n = parseFloat(t.replace(/[+%]/g, ''));
    return isNaN(n) ? null : n;
  }

  function sortBy(key, dir) {
    dataRows.sort(function (a, b) {
      var va = val(a, key), vb = val(b, key);
      if (va === null && vb === null) return 0;
      if (va === null) return 1;
      if (vb === null) return -1;
      return (va - vb) * dir;
    });
    dataRows.forEach(function (r) { tbody.appendChild(r); });
    cashRows.forEach(function (r) { tbody.appendChild(r); });
    Array.prototype.slice.call(table.querySelectorAll('th.sortable')).forEach(function (th) {
      var arrow = th.querySelector('.arrow');
      if (arrow) arrow.textContent = (th.dataset.key === key) ? (dir > 0 ? '\u25b2' : '\u25bc') : '';
    });
  }

  table.querySelectorAll('th.sortable').forEach(function (th) {
    th.addEventListener('click', function () {
      var key = th.dataset.key;
      if (state.key === key) { state.dir = -state.dir; } else { state.key = key; state.dir = -1; }
      sortBy(key, state.dir);
    });
  });

  sortBy('cs', -1);
})();
"""
    sc_desc = (
        f"按 {name} 的标的池与指标口径实时计算的场内 ETF 筛选表（数据截至 {data.get('as_of', as_of)}）："
        f"排序分 cs_zscore = {data.get('order_by', '')}，给出 trend_score2、rsrs_right、"
        f"买卖条件满足数、持仓状态与昨日/一周/20日/半年收益，支持表头排序，点击标的查看序列图详情。"
    )
    return page_shell(
        "场内 ETF 筛选 · 按 v11_plus 指标实时排序（trend_score2 / RSRS） - 量化策略研究平台",
        as_of, "screen_etf", body, scripts,
        desc=sc_desc,
        keywords="ETF筛选,场内ETF排名,ETF轮动,RSRS,trend_score2,排序分,ETF收益率,510300",
        canonical="screen_etf.html",
        crumbs=[("总览", "index.html"), ("ETF筛选", "screen_etf.html")],
        jsonld={
            "@context": "https://schema.org",
            "@type": "DataFeed",
            "name": "场内 ETF 筛选排名",
            "description": sc_desc,
            "url": site_url() + "screen_etf.html",
            "inLanguage": "zh-CN",
            "dataFeedElement": [
                {
                    "@type": "DataFeedItem",
                    "position": r.get("rank"),
                    "name": f'{r.get("name", "")} {r.get("symbol", "")}'.strip(),
                    "item": {
                        "@type": "Thing",
                        "name": r.get("name", r.get("symbol", "")),
                        "identifier": r.get("symbol", ""),
                        "description": f'排序分 {num(r.get("cs"), 2)} · 持仓状态 {"持仓" if r.get("signal") == 1 else "空仓"}',
                    },
                }
                for r in data.get("rows", [])[:10]
            ],
        },
    )


# ---------------------------------------------------------------------------
# 页面：ETF 详情（序列图 + 基准对比）
# ---------------------------------------------------------------------------

def etf_page_name(symbol: str) -> str:
    return f"etf_{symbol.replace('.', '_')}.html"


def build_etf_detail_page(
    item: Dict[str, Any], meta: Dict[str, Any], row: Optional[Dict[str, Any]], as_of_all: str,
) -> str:
    """单只 ETF 详情页：累计收益序列（基准 510300.SH）、回撤、TOML 指标序列、逐年收益"""
    symbol = item["symbol"]
    name = item.get("name") or symbol
    start = item.get("start", "")
    end = item.get("end", as_of_all)
    m = item["metrics"]
    bm = item.get("bench_metrics")
    bench_label = f"{BENCH_NAME} {BENCH_CODE}"
    tp = int(meta.get("trend_period", 20))
    rsrs_cfg = meta.get("rsrs", {}) or {}
    is_cash = item.get("role") == "cash"
    is_bench_self = symbol == BENCH_CODE

    def _sub(pair: str, diff: Optional[float] = None, pp: bool = True) -> str:
        if not bm or is_bench_self:
            return ""
        txt = f'基准 <b class="muted">{esc(pair)}</b>'
        if diff is not None:
            d = f"{diff*100:+.2f}pp" if pp else f"{diff:+.2f}"
            txt += f' · <b class="{cls_of(diff)}">{d}</b>'
        return txt

    calmar = m["annual_return"] / abs(m["max_drawdown"]) if m["max_drawdown"] else 0.0
    b_calmar = (bm["annual_return"] / abs(bm["max_drawdown"])) if (bm and bm["max_drawdown"]) else None

    # 当前状态（来自筛选截面行）
    status_html = ""
    if row:
        hold = int(row.get("signal", 0)) == 1
        pill = '<span class="pill hold">持仓</span>' if hold else '<span class="pill flat">空仓</span>'
        buy_pill = (f'<span class="pill ok">{row["buy_count"]}/{row["buy_need"]} 满足</span>'
                    if row["buy_ok"] else f'<span class="pill no">{row["buy_count"]}/{row["buy_need"]}</span>')
        sell_pill = (f'<span class="pill ok">{row["sell_count"]}/{row["sell_need"]} 触发</span>'
                     if row["sell_ok"] else f'<span class="pill no">{row["sell_count"]}/{row["sell_need"]}</span>')
        status_html = f"""
  <div class="card">
    <div class="card-h"><h2>当前截面指标（{esc(row.get("_as_of", end))}）</h2><span class="hint">与 ETF 筛选页同一口径 · 排序分 = {esc(meta.get("order_by", ""))}</span></div>
    <div class="card-b">
      <div class="stat-row">
        <span>状态 {pill}</span>
        <span>买入条件 {buy_pill}</span>
        <span>卖出条件 {sell_pill}</span>
        <span>排名 <b>{row.get("rank", "—")}</b></span>
      </div>
      <div class="scroll"><table>
        <thead><tr><th>排序分 cs_zscore</th><th>trend_score2（{tp} 日）</th><th>rsrs_right（n={rsrs_cfg.get("n", 18)} / m={rsrs_cfg.get("m", 600)}）</th></tr></thead>
        <tbody><tr>
          <td class="{cls_of(row.get("cs"))}"><b>{num(row.get("cs"), 2)}</b></td>
          <td>{num(row.get("trend_score2"), 3)}</td>
          <td class="{cls_of(row.get("rsrs_right"))}">{num(row.get("rsrs_right"), 2)}</td>
        </tr></tbody>
      </table></div>
    </div>
  </div>"""

    # 区间收益（ETF vs 基准，同一组窗口）
    dates = item["dates"]
    bcum = item.get("bench_cum") or []
    def _bret(w: int) -> Optional[float]:
        if len(bcum) > w and bcum[-1] is not None and bcum[-1 - w] is not None:
            return (1 + bcum[-1]) / (1 + bcum[-1 - w]) - 1.0
        return None
    rets = item.get("returns", {})
    rrows = []
    for label, key, w in [("昨日", "r1", 1), ("近一周", "r5", 5), ("20 日", "r20", 20), ("近半年", "r120", 120)]:
        v = rets.get(key)
        bv = _bret(w)
        c1 = f'<td class="{cls_of(v)}">{pct(v)}</td>' if v is not None else '<td class="muted">—</td>'
        c2 = (f'<td class="{cls_of(bv)}">{pct(bv)}</td>' if bv is not None else '<td class="muted">—</td>')
        c3 = (f'<td class="{cls_of(v - bv)}">{pct(v - bv)}</td>' if (v is not None and bv is not None)
              else '<td class="muted">—</td>')
        rrows.append(f'<tr><td><b>{label}</b></td>{c1}{c2}{c3}</tr>')
    ret_card = f"""
  <div class="card">
    <div class="card-h"><h2>区间收益</h2><span class="hint">后复权净值计算，未年化{' · 基准 ' + BENCH_CODE if bm else ''}</span></div>
    <div class="card-b scroll">
      <table class="year-table"><thead><tr><th>区间</th><th>{esc(name)}</th><th>基准 {BENCH_CODE}</th><th>超额</th></tr></thead>
      <tbody>{"".join(rrows)}</tbody></table>
    </div>
  </div>"""

    # 逐年收益
    yrs = sorted(set(m.get("yearly", {}).keys()) | set((bm or {}).get("yearly", {}).keys()))
    by_yearly = bm.get("yearly", {}) if bm else {}
    yrows = []
    for y in yrs:
        v = m.get("yearly", {}).get(y)
        bv = by_yearly.get(y)
        cells = (f'<td class="{cls_of(v)}" style="{heat_bg(v)}">{pct(v)}</td>' if v is not None
                 else '<td class="muted">—</td>')
        if bm:
            cells += (f'<td class="{cls_of(bv)}" style="{heat_bg(bv)}">{pct(bv)}</td>' if bv is not None
                      else '<td class="muted">—</td>')
        yrows.append(f'<tr><td><b>{y}</b></td>{cells}</tr>')
    yhead = '<th>年份</th><th>ETF 收益</th>' + (f'<th>基准 {BENCH_CODE}</th>' if bm else '')
    yearly_card = f"""
  <div class="card">
    <div class="card-h"><h2>逐年收益</h2><span class="hint">单年度区间收益，未年化{' · 基准 ' + BENCH_CODE if bm else ''}</span></div>
    <div class="card-b scroll">
      <table class="year-table"><thead><tr>{yhead}</tr></thead><tbody>{"".join(yrows)}</tbody></table>
    </div>
  </div>"""

    # KPI
    kpi_html = "".join([
        kpi_item("年化收益", pct(m["annual_return"]), cls_of(m["annual_return"]),
                 sub=_sub(pct(bm["annual_return"]), m["annual_return"] - bm["annual_return"]) if bm else ""),
        kpi_item("年化波动", pct(m["annual_vol"]),
                 sub=_sub(pct(bm["annual_vol"])) if bm else ""),
        kpi_item("夏普比率", num(m["sharpe"]),
                 sub=_sub(num(bm["sharpe"]), m["sharpe"] - bm["sharpe"], pp=False) if bm else ""),
        kpi_item("最大回撤", pct(m["max_drawdown"]), "down",
                 sub=_sub(pct(bm["max_drawdown"]), m["max_drawdown"] - bm["max_drawdown"]) if bm else ""),
        kpi_item("累计收益", pct(m["total_return"], 1), cls_of(m["total_return"]),
                 sub=_sub(pct(bm["total_return"], 1), m["total_return"] - bm["total_return"]) if bm else ""),
        kpi_item("Calmar", num(calmar),
                 sub=_sub(num(b_calmar), calmar - b_calmar, pp=False) if b_calmar is not None else ""),
        kpi_item("数据起点", start, small=True),
        (kpi_item("当前状态", "承接腿", "muted", small=True, sub="资金池 · 不参与候选与信号")
         if is_cash else
         kpi_item("当前状态", "持仓" if (row and row.get("signal") == 1) else "空仓",
                  "up" if (row and row.get("signal") == 1) else "muted", small=True,
                  sub=f"排名 {row.get('rank', '—')} / {meta.get('_n_rows', len(meta.get('rows', [])))}" if row else "")),
    ])

    # 指标序列（承接腿不参与信号计算 → 无指标序列，整卡隐藏）
    tp_series0 = (item.get("series") or {}).get("ts2") or []
    has_ind = any(v is not None for v in tp_series0)
    ind_card = ""
    if has_ind:
        rsrs_n = rsrs_cfg.get("n", 18)
        rsrs_m = rsrs_cfg.get("m", 600)
        ind_card = f"""
  <div class="card">
    <div class="card-h"><h2>TOML 指标序列</h2><span class="hint">trend_score2（{tp} 日）与 rsrs_right（n={rsrs_n} / m={rsrs_m}）· 来自 {esc(meta.get("toml", ""))}</span></div>
    <div class="card-b">
      <div class="two-col">
        <div>
          <div class="mini-h">trend_score2（{tp} 日）</div>
          <div class="chart-box"><canvas id="tsChart"></canvas></div>
        </div>
        <div>
          <div class="mini-h">rsrs_right</div>
          <div class="chart-box"><canvas id="rsChart"></canvas></div>
        </div>
      </div>
      <div class="mini-h" style="margin-top:14px">持仓状态（1=持仓 / 0=空仓）</div>
      <div class="chart-box strip"><canvas id="sigChart"></canvas></div>
      <p class="muted" style="font-size:12px;margin:8px 0 0">
        持仓状态由 TOML 的买卖规则在历史上逐日推演得到（与回测引擎同一语义：买入条件满足即获资格并保持，卖出信号触发即清仓）。
      </p>
    </div>
  </div>"""

    tag = '<span class="tag">承接腿 · 资金池</span>' if is_cash else (
        '<span class="tag">基准自身</span>' if is_bench_self else '<span class="tag">ETF 候选</span>')

    body = f"""
<style>{SCREEN_CSS}</style>
<div class="wrap">
  <div class="crumb"><a href="index.html">总览</a> / <a href="screen_etf.html">ETF 筛选</a> / {esc(symbol)}</div>
  <div class="hero">
    <div>
      <h1>{esc(name)} <span class="mono" style="font-size:15px;color:var(--muted);font-weight:500">{esc(symbol)}</span></h1>
      <div class="sub">数据截至 {esc(end)} · 起点 {esc(start)} · 共 {len(dates)} 个交易日 · 复权净值口径 · 对比基准 {esc(bench_label)}</div>
    </div>
    <div>{tag}</div>
  </div>

  <div class="kpis">{kpi_html}</div>

  <div class="card">
    <div class="card-h"><h2>累计收益曲线</h2><span class="hint">{esc(start)} 起，起点归一为 0% · 虚线为基准 {BENCH_CODE}（沪深300ETF）{' · 本标的即基准' if is_bench_self else ''}</span></div>
    <div class="card-b"><div class="chart-box tall"><canvas id="cumChart"></canvas></div></div>
  </div>

  <div class="card">
    <div class="card-h"><h2>回撤曲线</h2><span class="hint">相对历史最高点的回撤幅度 · 含基准 {BENCH_CODE}</span></div>
    <div class="card-b"><div class="chart-box"><canvas id="ddChart"></canvas></div></div>
  </div>

  {ind_card}

  {status_html}

  {ret_card}

  {yearly_card}
</div>
{footer_block(brief=True)}
"""

    tp_series = (item.get("series") or {}).get("ts2") or []
    rs_series = (item.get("series") or {}).get("rsrs") or []
    sg_series = (item.get("series") or {}).get("sig") or []

    scripts = CHART_HELPERS + f"""
var labels = {json.dumps(dates)};
var etfCum = {json.dumps(item.get("cum") or [])};
var benchCum = {json.dumps(bcum if bm else [])};
var etfDd = {json.dumps(item.get("dd") or [])};
var benchDd = {json.dumps(item.get("bench_dd") or [])};
var etfColor = "{'#0b6e8f' if is_cash else ('#b98b2e' if is_bench_self else '#1f6fb2')}";

var cumData = [{{label: "{esc(name)}", data: etfCum, borderColor: etfColor, backgroundColor: etfColor,
  borderWidth: 1.8, fill: false, tension: 0.1, pointRadius: 0, pointHoverRadius: 3}}];
if (!{str(is_bench_self).lower()} && benchCum.length) {{
  cumData.push({{label: "基准 {BENCH_CODE}", data: benchCum, borderColor: "#9aa7b4", backgroundColor: "#9aa7b4",
    borderWidth: 1.5, borderDash: [5, 4], fill: false, tension: 0.1, pointRadius: 0, pointHoverRadius: 3}});
}}
makeLineChart('cumChart', labels, cumData, {{maxTicks: 10}});

var ddData = [{{label: "回撤", data: etfDd, borderColor: "#c0392b", backgroundColor: "rgba(192,57,43,0.10)",
  borderWidth: 1.5, fill: true, tension: 0.1, pointRadius: 0, pointHoverRadius: 3}}];
if (!{str(is_bench_self).lower()} && benchDd.length) {{
  ddData.push({{label: "基准 {BENCH_CODE}", data: benchDd, borderColor: "#9aa7b4", backgroundColor: "rgba(154,167,180,0.10)",
    borderWidth: 1.4, borderDash: [5, 4], fill: true, tension: 0.1, pointRadius: 0, pointHoverRadius: 3}});
}}
makeLineChart('ddChart', labels, ddData, {{maxTicks: 10}});

function makeIndChart(canvasId, name, color, data, opts) {{
  var el = document.getElementById(canvasId);
  if (!el) return null;
  opts = opts || {{}};
  var ds = [{{label: name, data: data, borderColor: color, backgroundColor: color, borderWidth: 1.3,
    fill: opts.fill || false, tension: 0.1, pointRadius: 0, pointHoverRadius: 3, spanGaps: true, stepped: opts.stepped || false}}];
  return new Chart(el, {{
    type: 'line',
    data: {{ labels: labels, datasets: ds }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      interaction: {{ mode: 'index', intersect: false }},
      plugins: {{ legend: {{ display: false }},
        tooltip: {{ callbacks: {{ label: function (ctx) {{ var v = ctx.parsed.y; return ctx.dataset.label + ': ' + (v === null || v === undefined ? '—' : (+v).toFixed(3)); }} }} }} }},
      scales: {{
        x: {{ ticks: {{ maxRotation: 0, autoSkip: true, maxTicksLimit: opts.maxTicks || 6, font: {{ size: 10 }} }}, grid: {{ display: false }} }},
        y: {{ grid: {{ color: '#eef1f5' }}, ticks: {{ font: {{ size: 10 }} }}, suggestedMin: opts.yMin, suggestedMax: opts.yMax }}
      }}
    }}
  }});
}}

var tpS = {json.dumps(tp_series)};
var rsS = {json.dumps(rs_series)};
var sgS = {json.dumps(sg_series)};
if (document.getElementById('tsChart')) {{
  makeIndChart('tsChart', 'trend_score2', '#1f6fb2', tpS, {{}});
  makeIndChart('rsChart', 'rsrs_right', '#b98b2e', rsS, {{}});
  makeIndChart('sigChart', '持仓状态', 'rgba(192,57,43,0.8)', sgS, {{fill: true, stepped: true, maxTicks: 10, yMin: 0, yMax: 1}});
}}
"""
    etf_desc = (
        f"{name}（{symbol}）历史行情序列与指标详情（{start} ~ {end}）：年化收益 {pct(m['annual_return'])}、"
        f"最大回撤 {pct(m['max_drawdown'])}、夏普 {num(m['sharpe'])}；"
        f"累计收益与回撤曲线对比基准 {BENCH_CODE}（沪深300ETF），并附 trend_score2 / rsrs_right 指标序列、"
        f"区间收益与逐年收益。"
    )
    etf_ld = {
        "@context": "https://schema.org",
        "@type": "WebPage",
        "name": f"{name}（{symbol}）· ETF 详情",
        "description": etf_desc,
        "url": site_url() + etf_page_name(symbol),
        "inLanguage": "zh-CN",
        "dateModified": f"{end}T18:00:00+08:00",
        "mainEntity": {
            "@type": "Thing",
            "name": name,
            "identifier": symbol,
            "description": f"{name} 为场内 ETF，{start} 起共 {len(dates)} 个交易日数据，基准对比为 {BENCH_CODE}（沪深300ETF）。",
        },
        "isPartOf": {"@type": "WebSite", "name": _cfg("brand", "name", "量化策略研究平台"), "url": site_url()},
    }
    return page_shell(
        f"{name}（{symbol}）· ETF 累计收益/回撤序列对比 {BENCH_CODE} - 量化策略研究平台",
        as_of_all, "screen_etf", body, scripts,
        desc=etf_desc,
        keywords=f"{symbol},{name},ETF详情,累计收益,回撤曲线,trend_score2,RSRS,基准510300",
        canonical=etf_page_name(symbol),
        crumbs=[("总览", "index.html"), ("ETF筛选", "screen_etf.html"), (f"{name} {symbol}", etf_page_name(symbol))],
        jsonld=etf_ld,
    )


# ---------------------------------------------------------------------------
# summary.json
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# SEO 配套：sitemap.xml / robots.txt / favicon.svg / og_cover.png
# ---------------------------------------------------------------------------

FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <rect width="64" height="64" rx="12" fill="#0b2239"/>
  <path d="M12 44 L24 30 L34 38 L52 16" fill="none" stroke="#4da3e8" stroke-width="5"
        stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="52" cy="16" r="4.5" fill="#f0c05a"/>
</svg>
"""

ROBOTS_TXT = """User-agent: *
Allow: /
Disallow: /data/

Sitemap: {base}sitemap.xml
"""


def _write_og_cover() -> bool:
    """用 Pillow 生成 1200x630 的站点分享封面（无 Pillow 或字体缺失时静默跳过）"""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return False
    out = SITE_DIR / "assets" / "og_cover.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    W, H = 1200, 630
    img = Image.new("RGB", (W, H), "#0b2239")
    d = ImageDraw.Draw(img)
    # 顶部渐变装饰
    for y in range(H):
        t = y / H
        c = (int(11 + 12 * t), int(34 + 26 * t), int(57 + 46 * t))
        d.line([(0, y), (W, y)], fill=c)
    # 网格线
    for x in range(0, W, 60):
        d.line([(x, 0), (x, H)], fill=(20, 52, 82), width=1)
    for y in range(0, H, 60):
        d.line([(0, y), (W, y)], fill=(20, 52, 82), width=1)

    def font(name: str, size: int):
        for p in (f"C:/Windows/Fonts/{name}", f"/usr/share/fonts/truetype/{name}"):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
        return ImageFont.load_default()

    f_brand = font("msyhbd.ttc", 66)
    f_en = font("msyh.ttc", 28)
    f_desc = font("msyh.ttc", 26)
    f_small = font("msyh.ttc", 22)

    brand = _cfg("brand", "name", "量化策略研究平台")
    en = _cfg("brand", "en", "Quantitative Research Platform")
    tagline = _cfg("brand", "tagline", "可追溯、可复现的量化回测与策略研究")

    d.text((80, 120), brand, font=f_brand, fill=(255, 255, 255))
    d.text((82, 210), en, font=f_en, fill=(120, 180, 235))
    d.line([(80, 270), (620, 270)], fill=(77, 163, 232), width=4)
    d.text((80, 300), tagline, font=f_desc, fill=(206, 220, 235))
    d.text((80, 352), "ETF 趋势轮动 · RSRS · trend_score · 每日自动更新回测", font=f_small, fill=(150, 172, 196))

    # 右下角迷你走势线
    pts = [(620, 520), (680, 470), (730, 500), (790, 430), (850, 462),
           (910, 380), (970, 415), (1030, 330), (1090, 300), (1140, 250)]
    d.line(pts, fill=(77, 163, 232), width=6, joint="curve")
    d.ellipse([1132, 242, 1148, 258], fill=(240, 192, 90))

    d.text((80, 540), "ailabx.github.io/agilab/quant", font=f_small, fill=(120, 150, 180))
    try:
        img.save(out, "PNG", optimize=True)
    except Exception:
        return False
    return True


def write_seo_files(pages: List[str]) -> Dict[str, int]:
    """写 sitemap.xml、robots.txt、favicon.svg；pages 为除固定入口外的页面文件名"""
    base = site_url()
    # 站点固定入口（权重/更新频率单独给）
    fixed = [
        ("index.html", "1.0", "daily"),
        ("all.html", "0.9", "daily"),
        ("screen_etf.html", "0.9", "daily"),
        ("about.html", "0.5", "monthly"),
    ]
    seen = {p for p, _, _ in fixed}
    all_pages: List[Tuple[str, str, str]] = list(fixed)
    for p in pages:
        if p in seen:
            continue
        seen.add(p)
        prio = "0.8" if p.startswith("strategy_") else "0.6"
        all_pages.append((p, prio, "daily"))
    today = now_cn()[:10]
    xml = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
    for path, prio, freq in all_pages:
        xml.append(
            f'  <url><loc>{esc(base + path)}</loc>'
            f'<lastmod>{today}</lastmod>'
            f'<changefreq>{freq}</changefreq>'
            f'<priority>{prio}</priority></url>'
        )
    xml.append("</urlset>")
    (SITE_DIR / "sitemap.xml").write_text("\n".join(xml) + "\n", encoding="utf-8")
    (SITE_DIR / "robots.txt").write_text(ROBOTS_TXT.format(base=base), encoding="utf-8")
    (SITE_DIR / "assets" / "favicon.svg").write_text(FAVICON_SVG, encoding="utf-8")
    open_ok = _write_og_cover()
    return {"pages": len(all_pages), "og": int(open_ok)}


def build_summary(results: List[Dict[str, Any]], status: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    def ser(res: Dict[str, Any]) -> Dict[str, Any]:
        m = res["metrics"]
        return {
            "slug": slug_of(res),
            "name": res["name"],
            "start": start_of(res),
            "end": as_of_of(res),
            "freq_note": res.get("freq_note", ""),
            "annual_return": round(float(m["annual_return"]), 6),
            "annual_vol": round(float(m["annual_vol"]), 6),
            "sharpe": round(float(m["sharpe"]), 4),
            "max_drawdown": round(float(m["max_drawdown"]), 6),
            "total_return": round(float(m["total_return"]), 6),
            "n_rebalance": int(m["n_rebalance"]),
            "yearly": {str(k): round(float(v), 6) for k, v in m["yearly"].items()},
            "positions": [
                {"symbol": p["symbol"], "name": p["name"], "weight": round(float(p["weight"]), 4)}
                for p in sorted(res.get("positions", []), key=lambda x: -x["weight"])
            ],
        }

    return {
        "generated_at": now_cn(),
        "as_of": max(as_of_of(r) for r in results) if results else "",
        "update_status": status,
        "strategies": [ser(r) for r in results],
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def collect_needs() -> Dict[str, List[str]]:
    all_needs = []
    for path in sorted(STRATEGIES_DIR.glob("*.toml")):
        try:
            cfg = load_strategy_config(path)
            if _is_futures_strategy(cfg):
                continue
            all_needs.append(_collect_extra_data_needs(cfg))
        except Exception as exc:
            print(f"[warn] 读取 {path.name} 失败: {exc}")
    return _merge_needs(all_needs)


def main() -> int:
    parser = argparse.ArgumentParser(description="构建量化策略研究看板静态站点")
    parser.add_argument("--no-data", action="store_true", help="跳过数据下载，只回测并生成站点")
    parser.add_argument("--start", default="20200101", help="回测起始日期（默认 20200101）")
    parser.add_argument("--end", default="20991231", help="回测结束日期（默认至今）")
    args = parser.parse_args()

    SITE_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_OUT.mkdir(parents=True, exist_ok=True)

    # 1) 数据增量更新
    status: Optional[Dict[str, Any]] = None
    if not args.no_data:
        print("=" * 60)
        print("[site] 1/3 增量更新数据")
        print("=" * 60)
        needs = collect_needs()
        status = update_all(needs, start=args.start)
        if not status.get("ok"):
            print(f"[site] 数据更新有告警: {status.get('error') or status.get('steps')}")

    # 2) 回测全部策略
    print("=" * 60)
    print("[site] 2/3 回测策略")
    print("=" * 60)
    results = run_all_strategies(args.start, args.end)
    if not results:
        print("[site] 没有策略成功运行，退出")
        return 1
    results.sort(key=lambda r: r["metrics"]["annual_return"], reverse=True)
    for r in results:
        kind = "signal" if "positions" in r and r.get("_toml_path") and _is_signal_toml(r.get("_toml_path")) else "static"
        r["_kind"] = "信号轮动" if kind == "signal" else "恒定权重"

    if args.no_data:
        # 未更新数据时，回显上次的更新状态，方便页面展示
        if STATUS_FILE.exists():
            try:
                status = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
            except Exception:
                status = None

    # 3) 生成站点
    print("=" * 60)
    print("[site] 3/3 生成站点")
    print("=" * 60)

    colors = [PALETTE[i % len(PALETTE)] for i in range(len(results))]
    as_of_all = max(as_of_of(r) for r in results)

    written: List[Path] = []
    for res, color in zip(results, colors):
        slug = slug_of(res)
        out = SITE_DIR / f"strategy_{slug}.html"
        out.write_text(build_strategy_page(res, as_of_all, color), encoding="utf-8")
        written.append(out)

    index_html = build_index_page(results, status)
    (SITE_DIR / "index.html").write_text(index_html, encoding="utf-8")
    (SITE_DIR / "all.html").write_text(build_all_page(results), encoding="utf-8")
    (SITE_DIR / "about.html").write_text(build_about_page(as_of_all), encoding="utf-8")

    summary = build_summary(results, status)
    (DATA_OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # ETF 筛选（v11_plus 标的池）：数据在任何环境下都能从本地 CSV 现算，不依赖网络
    etf_pages: List[str] = []
    try:
        from screen_etf import _json_safe, compute_etf_details, compute_etf_screen

        etf_screen = compute_etf_screen()
        (DATA_OUT / "screen_etf.json").write_text(
            json.dumps(etf_screen, ensure_ascii=False, indent=2), encoding="utf-8")
        (SITE_DIR / "screen_etf.html").write_text(
            build_screen_etf_page(etf_screen, as_of_all), encoding="utf-8")
        print(f"[site] 已生成 ETF 筛选页 screen_etf.html（{len(etf_screen.get('rows', []))} 只候选，截至 {etf_screen.get('as_of')}）")

        # ETF 详情页：每只候选 + 承接腿各一页
        row_by_sym = {r["symbol"]: r for r in etf_screen.get("rows", [])}
        if etf_screen.get("cash"):
            row_by_sym.setdefault(etf_screen["cash"]["symbol"], None)
        detail = _json_safe(compute_etf_details())
        meta = {
            "toml": etf_screen.get("toml", ""),
            "strategy_name": etf_screen.get("strategy_name", ""),
            "order_by": etf_screen.get("order_by", ""),
            "trend_period": etf_screen.get("trend_period", 20),
            "rsrs": etf_screen.get("rsrs", {}),
            "_n_rows": len(etf_screen.get("rows", [])),
        }
        n_pages = 0
        for sym, item in detail.get("items", {}).items():
            row = row_by_sym.get(sym)
            if row is not None:
                row = dict(row)
                row["_as_of"] = etf_screen.get("as_of", "")
            html = build_etf_detail_page(item, meta, row, as_of_all)
            page_name = etf_page_name(sym)
            (SITE_DIR / page_name).write_text(html, encoding="utf-8")
            etf_pages.append(page_name)
            n_pages += 1
        print(f"[site] 已生成 ETF 详情页 {n_pages} 个（etf_*.html，基准 {BENCH_CODE}）")
    except Exception as exc:
        print(f"[warn] ETF 筛选/详情页生成失败: {exc}")

    # SEO 配套文件：sitemap.xml / robots.txt / favicon.svg / og 封面
    try:
        page_list = [p.name for p in written] + etf_pages
        st = write_seo_files(page_list)
        print(f"[site] 已生成 sitemap.xml（{st['pages']} 个 URL）/ robots.txt / assets/favicon.svg"
              + ("/ assets/og_cover.png" if st["og"] else "（未生成 og 封面，缺 Pillow 或字体）"))
    except Exception as exc:
        print(f"[warn] SEO 配套文件生成失败: {exc}")

    print(f"[site] 已生成 {len(written)} 个策略页 + index.html + all.html + about.html + screen_etf.html")
    print(f"[site] 数据截至 {as_of_all}，输出目录: {SITE_DIR}")
    return 0


def _is_signal_toml(path: Any) -> bool:
    try:
        cfg = load_strategy_config(Path(path))
        return "signal" in cfg
    except Exception:
        return False


if __name__ == "__main__":
    sys.exit(main())

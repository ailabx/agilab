"""
CTA 时序策略回测器：唐奇安通道突破（海龟式）+ 波动率倒数仓位

直接消费 fut_main 主连复权序列（加法后复权，跨换月无水平跳变），
独立轻量回测器（逐日事件循环，多空对称，日频），输出净值曲线与绩效指标。

策略定义（donchian_breakout）:
    1. 入场: close 突破前 N 日最高价（不含当日）→ 做多；
             close 跌破前 N 日最低价（不含当日）→ 做空
    2. 出场: 反向通道（M 日，海龟 M=N/2）反向突破平仓；
             可选 ATR 移动止损（吊灯退出 chandelier exit）
    3. 仓位: 目标组合波动率 ÷ 单品种波动率，多品种等风险加总后
             按总目标杠杆归一（无杠杆默认 1.0x）
    4. 信号 T 日收盘生成，T+1 日以收盘价成交（与可转债 runner 同口径）

数据口径:
    - 价格用主连复权价（settle 为 CTA 正确价格基准，但复权序列的
      settle 已含换月位移；本 runner 统一用 close 复权价算信号与成交，
      close 在商品期货中与 settle 差异为日内小量，对日频回测影响可忽略）
    - 每品种起始日期不同（铁矿 2013、原油 2018 上市），上市前不计入仓位

成本口径:
    - 单边 0.08%（商品期货主力合约手续费 + 1 跳滑点的粗略折算）

用法:
    from alphalab.lab.strategies.cta.runner import run
    result = run(start="20130101")

    或命令行:
    python alphalab/lab/strategies/cta/run_cta.py alphalab/lab/strategies/cta/cta_donchian_v1.toml --output-dir reports/
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from alphalab.data.future_downloader import FUT_MAIN_DIR

# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------


def load_main_wide(symbols: List[str], start: str, end: Optional[str] = None) -> pd.DataFrame:
    """加载品种主连复权序列 → 宽表 close（index=trade_date str, columns=symbol）

    只保留有真实 OHLC 的行（无成交日/连续合约 0 填充已在下载器归一为 NaN）。
    """
    parts = []
    for code in symbols:
        path = FUT_MAIN_DIR / f"{code.replace('.', '_')}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"主连文件不存在: {path}，请先构建期货数据")
        df = pd.read_parquet(path)
        df = df[["symbol", "trade_date", "close", "adj_factor"]].dropna(subset=["close"])
        parts.append(df)

    long_df = pd.concat(parts, ignore_index=True)
    wide = long_df.pivot(index="trade_date", columns="symbol", values="close").sort_index()
    raw_wide = long_df.pivot(index="trade_date", columns="symbol", values="adj_factor")
    # 原始价 = 复权价 - 累计位移（adj_factor 存的是累计位移，见 future_downloader）
    raw_wide = wide - raw_wide.reindex_like(wide)
    if end:
        wide = wide[wide.index <= end]
        raw_wide = raw_wide.loc[wide.index]
    wide = wide[wide.index >= start]
    raw_wide = raw_wide.loc[wide.index]

    # 收益率必须用 (adj[t] - adj[t-1]) / raw[t-1]：
    # 加法复权序列的 pct_change 在历史端（复权价被位移推到接近 0/负值）会爆炸。
    ret = wide.diff() / raw_wide.shift(1)

    _RET_CACHE[symbols_key(symbols, start, end)] = (wide, ret)
    return wide


def load_main_ohlc(symbols: List[str], start: str, end: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    """加载主连 OHLC 宽表（ATR/吊灯止损用），复用 _RET_CACHE 的 close 对齐索引

    返回 {"close": ..., "high": ..., "low": ...}，均只保留有真实 OHLC 的行。
    """
    key = symbols_key(symbols, start, end)
    parts = []
    for code in symbols:
        path = FUT_MAIN_DIR / f"{code.replace('.', '_')}.parquet"
        df = pd.read_parquet(path)
        df = df[["symbol", "trade_date", "high", "low"]].dropna(subset=["high", "low"])
        parts.append(df)
    long_df = pd.concat(parts, ignore_index=True)

    high = long_df.pivot(index="trade_date", columns="symbol", values="high").sort_index()
    low = long_df.pivot(index="trade_date", columns="symbol", values="low").sort_index()

    close = _RET_CACHE[key][0] if key in _RET_CACHE else None
    if close is None:
        close = load_main_wide(symbols, start, end)
    high = high.reindex(close.index).reindex(columns=close.columns)
    low = low.reindex(close.index).reindex(columns=close.columns)
    return {"close": close, "high": high, "low": low}


_RET_CACHE: dict = {}


def symbols_key(symbols: List[str], start: str, end: Optional[str]) -> str:
    return f"{'-'.join(symbols)}|{start}|{end or ''}"


# ---------------------------------------------------------------------------
# 策略参数与结果
# ---------------------------------------------------------------------------


@dataclass
class CTAConfig:
    """唐奇安突破策略参数

    多周期: systems 非空时启用双/多系统复合（海龟 S1/S2 式），
            每个系统 (entry, exit) 独立状态机，品种方向 = 各系统方向的平均
            （S1 多 + S2 空 → 0.5 仓位）。
    吊灯止损: atr_stop 非 None 时，多头出场价 = 持仓期间最高 adj_close - k×ATR，
            空头对称；先于通道出场触发。
    截面过滤: cs_mom_days > 0 时，只交易过去 K 日动量（ret 累计）排名
            前 cs_top_frac / 后 cs_top_frac 的品种（截面强者恒强 + 弱者恒弱），
            中间名次空仓。
    """
    entry_window: int = 20            # 单系统: 入场通道（N 日突破）
    exit_window: int = 10             # 单系统: 出场通道（M 日反向突破）
    systems: Optional[List[tuple]] = None  # 多系统: [(entry, exit), ...]，覆盖单系统参数
    vol_window: int = 60              # 单品种波动率估计窗口（收益率 std）
    target_vol: float = 0.15          # 旧口径: 单品种目标年化波动（port_target_vol 为空时用）
    port_target_vol: float = 0.12     # 组合目标年化波动（主口径，None 关闭走旧口径）
    port_vol_window: int = 60         # 组合波动回看窗口
    vol_cap: float = 1.0              # 单品种仓位上限（占组合）
    max_leverage: float = 3.0         # 名义总敞口上限（保证金交易常态 >1）
    atr_stop: Optional[float] = None  # 吊灯止损 ATR 倍数（None = 不启用）
    atr_window: int = 22              # ATR 窗口
    cs_mom_days: int = 0              # 截面动量过滤天数（0 = 不启用）
    cs_top_frac: float = 0.5          # 截面过滤: 多头取动量前 frac，空头取后 frac
    cost: float = 0.0008              # 单边成本 0.08%
    capital: float = 1_000_000.0


@dataclass
class CTABacktestResult:
    """回测结果"""
    strategy_name: str
    config: CTAConfig
    symbols: List[str]
    dates: List[str] = field(default_factory=list)
    nav: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    daily_return: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    positions: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())   # 逐日目标仓位（多空）
    trades: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())
    metrics: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 信号与仓位计算
# ---------------------------------------------------------------------------


def _single_system_direction(close: pd.DataFrame, n: int, m: int) -> pd.DataFrame:
    """单系统唐奇安状态机（+1 多 / -1 空 / 0 空仓）

    状态机（逐日事件式，与海龟规则一致）:
        空仓时: close > 上轨(N) → +1; close < 下轨(N) → -1
        持多时: close < 出场下轨(M) → 平仓（0 或直接翻空，取决于后续信号）
        持空时: close > 出场上轨(M) → 平仓
    轨道值为"不含当日"的前 N/M 日极值。
    """
    upper = close.rolling(n).max().shift(1)
    lower = close.rolling(n).min().shift(1)
    exit_upper = close.rolling(m).max().shift(1)
    exit_lower = close.rolling(m).min().shift(1)

    direction = pd.DataFrame(0, index=close.index, columns=close.columns, dtype=float)

    up_vals = upper.values
    lo_vals = lower.values
    exit_up_vals = exit_upper.values
    exit_lo_vals = exit_lower.values

    for j, sym in enumerate(close.columns):
        c = close[sym].values
        state = 0
        states = np.zeros(len(c), dtype=float)
        prev_valid = False
        for t in range(len(c)):
            price = c[t]
            up, lo = up_vals[t, j], lo_vals[t, j]
            if np.isnan(price) or np.isnan(up) or np.isnan(lo) or not prev_valid:
                # 未上市/上市不足 N 日/数据中断 → 空仓
                state = 0
                states[t] = 0
                prev_valid = not np.isnan(price)
                continue
            if state == 0:
                if price > up:
                    state = 1
                elif price < lo:
                    state = -1
            elif state == 1:
                if price < exit_lo_vals[t, j]:
                    state = -1 if price < lo else 0
            elif state == -1:
                if price > exit_up_vals[t, j]:
                    state = 1 if price > up else 0
            states[t] = state
            prev_valid = True
        direction[sym] = states
    return direction


def calc_signals(close: pd.DataFrame, cfg: CTAConfig) -> pd.DataFrame:
    """多系统复合方向。

    systems 为空 → 单系统 (entry_window, exit_window)；
    否则各系统独立跑状态机后取平均（S1 多 + S2 空 → +0.5），
    等效海龟 S1/S2 双系统的分数仓位（连续值方向）。
    """
    systems = cfg.systems or [(cfg.entry_window, cfg.exit_window)]
    combined = None
    for (n, m) in systems:
        d = _single_system_direction(close, n, m)
        combined = d if combined is None else combined + d
    if len(systems) > 1:
        combined = combined / len(systems)
    return combined


def calc_atr(ohlc: Dict[str, pd.DataFrame], window: int) -> pd.DataFrame:
    """ATR（Average True Range，绝对价格单位）

    TR = max(high-low, |high-prev_close|, |low-prev_close|)，rolling mean。
    加法复权下 TR 与原始合约一致（位移在差分中相消）。
    """
    high, low, close = ohlc["high"], ohlc["low"], ohlc["close"]
    prev_close = close.shift(1)
    # 逐元素取三个候选 TR 的最大值（NaN 传播）
    tr = pd.DataFrame(
        np.maximum.reduce([
            (high - low).values,
            (high - prev_close).abs().values,
            (low - prev_close).abs().values,
        ]),
        index=high.index, columns=high.columns,
    )
    return tr.rolling(window).mean()


def apply_chandelier_stop(
    direction: pd.DataFrame,
    ohlc: Dict[str, pd.DataFrame],
    cfg: CTAConfig,
) -> pd.DataFrame:
    """吊灯止损: 多头出场价 = 持仓期最高 close - k×ATR；空头对称。

    与通道出场并行生效（任一触发即平仓），方向回到 0；
    下一日可重新按入场通道进场（正常信号流程）。
    """
    k = cfg.atr_stop
    if k is None:
        return direction

    atr = calc_atr(ohlc, cfg.atr_window)
    close, high, low = ohlc["close"], ohlc["high"], ohlc["low"]

    d = direction.copy()
    d_vals = d.values.copy()
    n_rows, n_cols = d.shape
    high_vals, low_vals, close_vals = high.values, low.values, close.values
    atr_vals = atr.values

    for j in range(n_cols):
        state = 0
        ext_hi = np.nan   # 持仓期间极值（多头用 high，空头用 low）
        ext_lo = np.nan
        for t in range(n_rows):
            cur = d_vals[t, j]
            if np.isnan(close_vals[t, j]):
                state = 0
                ext_hi = ext_lo = np.nan
                d_vals[t, j] = 0
                continue
            # 状态切换时重置持仓极值
            if cur != state:
                state = int(cur) if not np.isnan(cur) else 0
                ext_hi = high_vals[t, j]
                ext_lo = low_vals[t, j]
            else:
                ext_hi = max(ext_hi, high_vals[t, j]) if not np.isnan(ext_hi) else high_vals[t, j]
                ext_lo = min(ext_lo, low_vals[t, j]) if not np.isnan(ext_lo) else low_vals[t, j]
            a = atr_vals[t, j]
            if np.isnan(a) or state == 0:
                continue
            if state > 0 and close_vals[t, j] < ext_hi - k * a:
                d_vals[t, j] = 0
                state = 0
            elif state < 0 and close_vals[t, j] > ext_lo + k * a:
                d_vals[t, j] = 0
                state = 0
    return pd.DataFrame(d_vals, index=d.index, columns=d.columns)


def apply_cs_momentum_filter(
    direction: pd.DataFrame,
    ret: pd.DataFrame,
    cfg: CTAConfig,
) -> pd.DataFrame:
    """截面动量过滤: 只保留动量排名前/后 frac 的品种方向，中间名次置 0。

    动量 = 过去 cs_mom_days 日累计收益率（正确口径 ret 求和），
    排名按当日截面（shift 1 防未来）。
    """
    if not cfg.cs_mom_days:
        return direction
    mom = ret.rolling(cfg.cs_mom_days).sum()
    rank = mom.rank(axis=1, pct=True)
    # 多头: 排名 >= 1 - frac; 空头: 排名 <= frac
    long_ok = (rank >= 1 - cfg.cs_top_frac)
    short_ok = (rank <= cfg.cs_top_frac)
    mask = (direction > 0) & long_ok | (direction < 0) & short_ok
    return direction.where(mask.fillna(False), 0.0)


def calc_positions(close: pd.DataFrame, direction: pd.DataFrame, cfg: CTAConfig, ret: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """由方向状态 → 目标仓位（两档约束）

    1. 单品种: pos = direction × min(target_vol/vol_sym, vol_cap)
       波动率倒数加权，各品种等风险贡献
    2. 组合: 目标组合年化波动 port_target_vol。
       动态观察组合历史波动（回看 port_vol_window），杠杆 = 目标/实际，
       上限 max_leverage。商品期货保证金交易，名义总敞口 >1 属常态。

    ret: 正确口径收益率（diff/raw），不传时回退 pct_change（仅限测试）。
    """
    if ret is None:
        ret = close.pct_change()

    # 信号 T 日，T+1 起生效（防未来）
    d = direction.shift(1)

    if cfg.port_target_vol:
        # 等风险权重: w_i = 1/vol_i，归一化到 Σ|w| = 1（单位总敞口）
        vol = ret.rolling(cfg.vol_window).std() * np.sqrt(252)
        inv_vol = (1.0 / vol).replace([np.inf], np.nan)
        w = inv_vol.div(inv_vol.abs().sum(axis=1), axis=0).fillna(0.0)
        unit_pos = d * w  # 单位总敞口下的仓位

        # 单位敞口组合的滚动波动 → 动态杠杆（滞后 1 日防未来）
        unit_ret = (unit_pos * ret.fillna(0)).sum(axis=1)
        realized_vol = unit_ret.rolling(cfg.port_vol_window).std() * np.sqrt(252)
        leverage = (cfg.port_target_vol / realized_vol.shift(1)).clip(
            upper=cfg.max_leverage
        ).fillna(0.0)

        pos = unit_pos.mul(leverage, axis=0)
    else:
        vol = ret.rolling(cfg.vol_window).std() * np.sqrt(252)
        inv_vol = (cfg.target_vol / vol).clip(upper=1.0).fillna(0.0)
        raw_pos = d * inv_vol
        total_abs = raw_pos.abs().sum(axis=1)
        scale = (cfg.max_leverage / total_abs.replace(0, np.nan)).clip(upper=1.0).fillna(1.0)
        pos = raw_pos.mul(scale, axis=0)
    return pos


# ---------------------------------------------------------------------------
# 回测主循环
# ---------------------------------------------------------------------------


def run(
    symbols: Optional[List[str]] = None,
    start: str = "20130101",
    end: Optional[str] = None,
    config: Optional[CTAConfig] = None,
) -> CTABacktestResult:
    """执行唐奇安突破 CTA 回测"""
    cfg = config or CTAConfig()
    if symbols is None:
        symbols = DEFAULT_SYMBOLS

    close = load_main_wide(symbols, start, end)
    if close.empty:
        raise RuntimeError("主连数据为空")

    # 正确口径收益率（加法复权 → diff/raw），来自 load_main_wide 缓存
    _, ret = _RET_CACHE[symbols_key(symbols, start, end)]

    direction = calc_signals(close, cfg)

    # 吊灯止损（可选，需 OHLC）
    if cfg.atr_stop is not None:
        ohlc = load_main_ohlc(symbols, start, end)
        direction = apply_chandelier_stop(direction, ohlc, cfg)

    # 截面动量过滤（可选）
    if cfg.cs_mom_days:
        direction = apply_cs_momentum_filter(direction, ret, cfg)

    positions = calc_positions(close, direction, cfg, ret=ret)

    # 组合收益: T 日收益 = pos[T] * ret[T]，pos 已含 shift(1) 防未来
    ret_clean = ret.fillna(0.0)
    gross = (positions * ret_clean).sum(axis=1)

    # 成本: 仓位变动量 × 单边成本
    turnover = positions.diff().abs().sum(axis=1).fillna(0.0)
    net = gross - turnover * cfg.cost

    nav = (1 + net).cumprod()
    nav.iloc[0] = 1.0

    metrics = _calc_metrics(net, nav, symbols)

    return CTABacktestResult(
        strategy_name="donchian_breakout",
        config=cfg,
        symbols=symbols,
        dates=list(close.index),
        nav=nav,
        daily_return=net,
        positions=positions,
        metrics=metrics,
    )


DEFAULT_SYMBOLS = [
    "CU.SHF", "AL.SHF", "ZN.SHF", "RB.SHF", "RU.SHF",
    "I.DCE", "TA.ZCE", "MA.ZCE", "M.DCE", "Y.DCE",
    "CF.ZCE", "SR.ZCE", "AU.SHF", "AG.SHF", "SC.INE",
]


def _calc_metrics(daily_ret: pd.Series, nav: pd.Series, symbols: List[str]) -> Dict[str, float]:
    """绩效指标（与项目其他 runner 口径一致）"""
    n = len(daily_ret)
    if n == 0:
        return {}
    total_return = nav.iloc[-1] - 1
    annual_return = (1 + total_return) ** (252 / n) - 1
    vol = daily_ret.std() * np.sqrt(252)
    sharpe = annual_return / vol if vol > 0 else 0.0
    dd = (nav - nav.cummax()) / nav.cummax()
    mdd = dd.min()
    calmar = annual_return / abs(mdd) if mdd != 0 else 0.0
    win = (daily_ret > 0).sum() / max(1, (daily_ret != 0).sum())
    # 年度收益分解
    yearly = nav.groupby(nav.index.str[:4]).last() / nav.groupby(nav.index.str[:4]).first() - 1
    yearly = yearly.dropna()
    return {
        "total_return": float(total_return),
        "annual_return": float(annual_return),
        "annual_volatility": float(vol),
        "sharpe_ratio": float(sharpe),
        "max_drawdown": float(mdd),
        "calmar_ratio": float(calmar),
        "win_rate": float(win),
        "trading_days": int(n),
        "symbols_count": len(symbols),
        "yearly": {k: float(v) for k, v in yearly.items()},
    }


def load_toml(path: str | Path) -> tuple[CTAConfig, dict, List[str]]:
    """读取 TOML 策略配置 → (CTAConfig, 原始 dict, symbols)"""
    with open(path, "rb") as f:
        data = tomllib.load(f)

    universe = data.get("universe", {})
    sig = data.get("signal", {})
    pos_cfg = data.get("position", {})
    bt = data.get("backtest", {})

    # 多系统: signal.systems = [[30, 15], [55, 20]]（TOML 数组的数组）
    systems = sig.get("systems")
    if systems:
        systems = [tuple(s) for s in systems]

    cfg = CTAConfig(
        entry_window=sig.get("entry_window", 20),
        exit_window=sig.get("exit_window", 10),
        systems=systems,
        vol_window=pos_cfg.get("vol_window", 60),
        target_vol=pos_cfg.get("target_vol", 0.15),
        port_target_vol=pos_cfg.get("port_target_vol", 0.12),
        port_vol_window=pos_cfg.get("port_vol_window", 60),
        max_leverage=pos_cfg.get("max_leverage", 3.0),
        atr_stop=pos_cfg.get("atr_stop"),
        atr_window=pos_cfg.get("atr_window", 22),
        cs_mom_days=sig.get("cs_mom_days", 0),
        cs_top_frac=sig.get("cs_top_frac", 0.5),
        cost=bt.get("cost", 0.0008),
        capital=bt.get("capital", 1_000_000.0),
    )
    symbols = universe.get("symbols", DEFAULT_SYMBOLS)
    return cfg, data, symbols


def run_from_toml(path: str | Path, output_dir: Optional[str] = None) -> CTABacktestResult:
    """从 TOML 运行回测并导出报告"""
    cfg, data, symbols = load_toml(path)
    start = data.get("backtest", {}).get("start_date", "20130101")
    end = data.get("backtest", {}).get("end_date") or None

    result = run(symbols=symbols, start=start, end=end, config=cfg)

    _print_report(result, data.get("id", {}).get("name", Path(path).stem))
    if output_dir:
        _export_csv(result, Path(output_dir), data.get("id", {}).get("name", Path(path).stem))
    return result


def _print_report(result: CTABacktestResult, name: str) -> None:
    m = result.metrics
    print("=" * 60)
    print(f"策略: {name}（{result.strategy_name}）")
    print(f"品种数: {m['symbols_count']}   交易日: {m['trading_days']}")
    print("-" * 60)
    print(f"{'总收益':<10}: {m['total_return']:.2%}")
    print(f"{'年化收益':<10}: {m['annual_return']:.2%}")
    print(f"{'年化波动':<10}: {m['annual_volatility']:.2%}")
    print(f"{'最大回撤':<10}: {m['max_drawdown']:.2%}")
    print(f"{'夏普比率':<10}: {m['sharpe_ratio']:.2f}")
    print(f"{'卡玛比率':<10}: {m['calmar_ratio']:.2f}")
    print(f"{'日胜率':<10}: {m['win_rate']:.2%}")
    print("-" * 60)
    print("年度收益:")
    for y, r in m.get("yearly", {}).items():
        bar = "█" * max(0, int(r * 50)) if r > 0 else "▒" * min(20, int(abs(r) * 50))
        print(f"  {y}: {r:+.2%}  {bar}")
    print("-" * 60)

    # 当前持仓方向
    pos_last = result.positions.iloc[-1] if len(result.positions) else pd.Series(dtype=float)
    held = pos_last[pos_last != 0]
    print(f"当前持仓 ({len(held)}/15):")
    for sym, p in held.sort_values(key=lambda s: -s.abs()).items():
        side = "多" if p > 0 else "空"
        print(f"  {sym:<8} {side}  {abs(p):.3f}")


def _export_csv(result: CTABacktestResult, outdir: Path, stem: str) -> None:
    """导出 CSV 报告（对齐项目 reports/ 习惯）"""
    outdir.mkdir(parents=True, exist_ok=True)
    nav_s = result.nav.copy()
    nav_s.index = pd.to_datetime(nav_s.index, format="%Y%m%d")
    nav_s.to_csv(outdir / f"{stem}_nav.csv", header=["nav"])

    dd = (result.nav - result.nav.cummax()) / result.nav.cummax()
    dd.index = pd.to_datetime(dd.index, format="%Y%m%d")
    dd.to_csv(outdir / f"{stem}_drawdown.csv", header=["drawdown"])

    result.positions.to_csv(outdir / f"{stem}_positions.csv")

    m = result.metrics
    yearly = m.pop("yearly", {})
    pd.Series(m).to_csv(outdir / f"{stem}_summary.csv", header=["value"])
    if yearly:
        pd.Series(yearly).to_csv(outdir / f"{stem}_yearly.csv", header=["return"])

    print(f"\n报告已导出到: {outdir}")

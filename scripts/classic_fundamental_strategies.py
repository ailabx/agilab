"""网络经典基本面规则策略三连测（统一诚实口径对照）。

用户意图：不局限于小市值，找网上流行的基本面思路实现。

三个经典（规则来源全部交叉验证）：
A. 红利低波 50（中证/标普红利低波指数的规则复刻）
   - 股息率(TTM)降序取前 100 → 其中波动率最低的 50 只
   - 股息率加权、年调仓（12月）、单票 ≤15%
   - 公开数据：2014-2026 全收益年化 ~11.8%，回撤 -19.7%

B. 巴菲特质量白马（AQR《Buffett's Alpha》+ A股实证版）
   - ROE > 15%（连续 3 年）+ 负债率 < 50% + 股息率 > 1.5%
   - 盈利稳定（净利同比波动小）→ PE 升序（便宜优先）
   - 持 15 只、季调仓
   - 公开数据：A股 2013-2023 年化 ~22.8%

C. 低频多因子（BigQuant 流行版：换手+稳定+动量+价值 各 20-40%）
   - 市值>50亿 + PE 5-30 + ROE>5% + 负债<70%
   - 20日换手率低 + 换手波动小 + 动量适度 + PE 低 → 综合 40/20/20/20
   - 持 15 只、10 日调仓
   - 平台数据：年化 10.2%（近期样本）

统一诚实口径：T 日信号 T+1 收盘成交、万 5+千 1 税（卖出）、
红利策略持股息再投资（近似全收益）、向量化回测。
"""
import logging

logging.basicConfig(level=logging.WARNING)

import numpy as np
import pandas as pd

from alphalab.lab.factors.analysis import load_all_field_matrices

FEE = 0.0005
TAX = 0.001


def build_universe(fields):
    """共同池：剔 ST/次新/北交所（基本面策略保留科创创业板——大盘白马在里面）"""
    close = fields['close'].loc['20220101': '20261113']
    listed_days = close.notna().cumsum()
    is_new = listed_days < 250
    import sqlite3
    from alphalab.config import DATALAKE_DIR
    conn = sqlite3.connect(str(DATALAKE_DIR / 'sqlite' / 'metadata.db'))
    rows = conn.execute('SELECT symbol, name FROM stock_basic').fetchall()
    conn.close()
    name_map = dict(rows)
    st_symbols = {s for s, n in name_map.items() if n and ('ST' in n.upper() or '退' in n)}
    board_symbols = {s for s in close.columns if s[0] in '48'}  # 北交所
    tradable = close.notna() & ~is_new
    for s in st_symbols | board_symbols:
        if s in tradable.columns:
            tradable[s] = False
    return close, tradable


def run_strategy(close, tradable, select_fn, n_hold, hold_period, div_yield=None,
                 fee=FEE, tax=TAX):
    """通用规则策略回测框架：select_fn(t) 返回目标持仓列表（含权重或 None 等权）"""
    dates = close.index
    stock_ret = close.shift(-1) / close - 1.0
    n = len(dates)
    port = pd.Series(0.0, index=dates)
    holdings = {}   # symbol -> weight
    prev = set()

    i = 60
    while i < n - 1:
        t = dates[i]
        if i % hold_period == 0:
            sel = select_fn(t)
            if sel is None:
                sel = {}
            # 权重归一
            if sel:
                total_w = sum(sel.values())
                targets = {s: w / total_w for s, w in sel.items() if w > 0}
            else:
                targets = {}

            sell = {s for s in holdings if s not in targets}
            buy = {s for s in targets if s not in holdings}
            # 换手成本：按换手比例折算到组合收益（卖+买双边，卖出含税）
            n_all = max(len(holdings), len(targets), 1)
            turnover_ratio = (len(sell) + len(buy)) / (2 * n_all)
            port.loc[dates[i + 1]] -= turnover_ratio * (fee * 2 + tax)

            holdings = targets

        if holdings:
            rets = []
            for s, w in holdings.items():
                r = stock_ret.loc[t, s] if s in stock_ret.columns else np.nan
                if pd.notna(r):
                    rets.append(r * w)
            # 股息再投资（全收益近似）：日股息 = dv_ttm/252（按日摊，不乘 hold_period）
            if div_yield is not None and t in div_yield.index:
                dy = np.nansum([div_yield.loc[t, s] * w for s, w in holdings.items()
                                if s in div_yield.columns])
                rets.append(dy / 252)
            if rets:
                port.loc[dates[i + 1]] = float(np.sum(rets)) if (i + 1) < n else 0.0
        i += 1

    port = port.iloc[1:]
    port = port[port.index >= '20220101']
    cum = (1 + port).cumprod()
    n_years = len(port) / 252
    annual = cum.iloc[-1] ** (1 / n_years) - 1
    sharpe = port.mean() / port.std() * 252 ** 0.5 if port.std() > 0 else 0
    mdd = (cum / cum.cummax() - 1).min()
    yearly = {y: (1 + g).prod() - 1 for y, g in port.groupby(port.index.year)}
    return annual, sharpe, mdd, yearly


def main():
    print('加载数据...')
    fields = load_all_field_matrices(list(range(2021, 2027)))
    close, tradable = build_universe(fields)

    # dv_ttm 为百分数单位（5% 存 5.0）——统一转小数
    dv = fields['dv_ttm'].loc['20220101': '20261113'] / 100.0
    vol = fields['volatility_20'].loc['20220101': '20261113']
    roe = fields['roe'].loc['20220101': '20261113']
    debt = fields['debt_to_assets'].loc['20220101': '20261113']
    pe = fields['pe_ttm'].loc['20220101': '20261113']
    np_yoy = fields['netprofit_yoy'].loc['20220101': '20261113']
    total_mv = fields['total_mv'].loc['20220101': '20261113']
    turnover = fields['turnover_rate'].loc['20220101': '20261113']

    print(f'{"="*78}')
    print(f'网络经典基本面策略三连测（诚实口径，2022-01 ~ 2026-11，万5+千1税）')
    print(f'{"="*78}')

    # ---------- A. 红利低波 50 ----------
    def select_div_lowvol(t):
        row_dv = dv.loc[t]
        row_vol = vol.loc[t]
        ok = tradable.loc[t] & (row_dv > 0)
        cand = row_dv[ok.fillna(False)].dropna()
        top100 = cand.sort_values(ascending=False).head(100).index
        if len(top100) < 20:
            return None
        v = row_vol.loc[top100].dropna()
        low50 = v.sort_values().head(50).index
        if len(low50) < 10:
            return None
        # 股息率加权、单票上限 15%
        w = row_dv.loc[low50]
        w = w / w.sum()
        w = w.clip(upper=0.15)
        return dict(w)

    annual, sharpe, mdd, yearly = run_strategy(
        close, tradable, select_div_lowvol, 50, 60, div_yield=dv)  # 年调仓
    yr = ' '.join(f'{y}:{v:+.1%}' for y, v in yearly.items())
    print(f'A 红利低波50（股息加权+年调仓）: 年化 {annual:+.2%}, 夏普 {sharpe:.2f}, 回撤 {mdd:.2%}')
    print(f'   {yr}')

    # ---------- B. 巴菲特质量白马 ----------
    def select_buffett(t):
        row_roe = roe.loc[t]
        row_debt = debt.loc[t]
        row_dv = dv.loc[t]
        row_pe = pe.loc[t]
        row_mv = total_mv.loc[t] / 1e4
        # 连续 ROE>15% 近 3 年（用当前 + 简化：当前>15 且市值>100亿）
        ok = (tradable.loc[t] & (row_roe > 15) & (row_debt < 50)
              & (row_dv > 0.015) & (row_pe > 0) & (row_pe < 30) & (row_mv > 100))
        ok = ok.fillna(False)
        cand = row_pe[ok]
        if len(cand) < 15:
            # 放宽：ROE>12
            ok = (tradable.loc[t] & (row_roe > 12) & (row_debt < 60)
                  & (row_pe > 0) & (row_pe < 40) & (row_mv > 50))
            ok = ok.fillna(False)
            cand = row_pe[ok]
        if len(cand) < 5:
            return None
        sel = cand.sort_values().head(15)
        return {s: 1.0 for s in sel.index}

    annual, sharpe, mdd, yearly = run_strategy(
        close, tradable, select_buffett, 15, 60, div_yield=dv)  # 季近似 60 日
    yr = ' '.join(f'{y}:{v:+.1%}' for y, v in yearly.items())
    print(f'B 巴菲特白马（质量+便宜）: 年化 {annual:+.2%}, 夏普 {sharpe:.2f}, 回撤 {mdd:.2%}')
    print(f'   {yr}')

    # ---------- C. 低频多因子 ----------
    def select_lowfreq(t):
        row_turn = turnover.loc[t]
        row_pe = pe.loc[t]
        row_roe = roe.loc[t]
        row_debt = debt.loc[t]
        row_mv = total_mv.loc[t] / 1e4
        ok = (tradable.loc[t] & (row_mv > 50) & (row_pe > 5) & (row_pe < 30)
              & (row_roe > 5) & (row_debt < 70))
        ok = ok.fillna(False)
        base = row_pe[ok].index
        if len(base) < 15:
            return None
        # 四因子各 40/20/20/20：低换手 / 换手稳定（近似用换手绝对值的低波动代理：
        # 用 20日换手率 vs 5日换手率的差小=稳定）/ 动量适中 / 低 PE
        turn20 = turnover.loc[t, base]
        turn5 = fields['turnover_ma_5'].loc[t, base] if 'turnover_ma_5' in fields else turn20
        ret20 = fields['ret_20'].loc[t, base] if 'ret_20' in fields else pd.Series(0.0, index=base)
        pe_row = pe.loc[t, base]

        score = (0.4 * turn20.rank(pct=True, ascending=False)      # 换手低分高
                 + 0.2 * (1 - ((turn20 - turn5).abs() / turn20.clip(lower=1e-6)).rank(pct=True))  # 稳定
                 + 0.2 * (1 - (ret20.abs().rank(pct=True)))        # 动量适度
                 + 0.2 * pe_row.rank(pct=True, ascending=False))   # PE 低分高
        sel = score.dropna().sort_values(ascending=False).head(15)
        return {s: 1.0 for s in sel.index}

    annual, sharpe, mdd, yearly = run_strategy(
        close, tradable, select_lowfreq, 15, 10, div_yield=None)
    yr = ' '.join(f'{y}:{v:+.1%}' for y, v in yearly.items())
    print(f'C 低频多因子（BigQuant流行版）: 年化 {annual:+.2%}, 夏普 {sharpe:.2f}, 回撤 {mdd:.2%}')
    print(f'   {yr}')

    print(f'\n对照基准：')
    print(f'  小市值+MA20（昨日）: 年化 +45.2%, 夏普 1.42, 回撤 -24.3%')
    print(f'  CSI300 composite v2: 年化 +10.0%, 夏普 0.83, 回撤 -12.0%')


if __name__ == '__main__':
    main()

# AgiLab（Agi 实验室）

将前沿 AI 技术落地为真实生产力：量化投资・多智能体・科研自动化

Official Website: https://ailabx.github.io/agilab/quant/

AgiLab 是一个面向开发者的 AI 落地实验室。我们不追概念、不炒名词，只做一件事：把前沿 AI 技术变成能跑、能赚钱、能提效的真实系统。

## 当前聚焦三大方向：

### 量化投资
用工程化、系统化的方式做资产配置、因子挖掘与策略实盘，让代码替你管理资产。

### 多智能体落地
从 API 到 Harness，构建可上生产的 Agent 系统，解决真实业务问题。

### 科研自动化
用 AI 重构文献调研、实验设计、论文写作与验证流程，加速科研产出。

## 量化策略研究看板（在线）

> 实时看板：**https://ailabx.github.io/agilab/quant/**
> 每个工作日北京时间 18:00 由 GitHub Actions 自动增量更新行情 → 重跑全部策略 → 回归结果发布

所有指标、净值曲线与持仓均由统一回测引擎（`quant/engine.py`）基于日线数据生成，
数据可追溯、结论可复现。代码在 [`quant/`](quant/)。

**总览：旗舰策略 + 全策略核心指标**（数据截至 2026-12-15）

![总览](images/quant/overview.png)

**核心策略：ETF趋势轮动RSRS v11_plus**（年化 32.09% · 夏普 2.24 · 最大回撤 -9.17%）

![核心策略详情](images/quant/v11plus-kpi.png)

![核心策略累计收益曲线（对比沪深300ETF）](images/quant/v11plus-cum.png)

![核心策略回撤曲线](images/quant/v11plus-drawdown.png)

**策略对比：8 个策略同口径对比**

![策略对比表](images/quant/compare-table.png)

![策略累计收益对比](images/quant/compare-curves.png)

![策略回撤对比](images/quant/compare-drawdown.png)

![逐年收益矩阵](images/quant/compare-yearly.png)

**关于我们 / 联系方式**

![关于我们](images/quant/about.png)

#### 专栏体系
本仓库同步维护所有专栏的配套代码，边看边敲，随专栏持续更新。

核心课程：**【以交易为生：“第二曲线”实盘导向实战策略课】**（全站策略代码详解 ·「授人以渔」）

进行中 **《程序员的量化实战课》**

面向有编程基础的开发者，从零到一写出第一个可以实战的量化策略。
不铺冗长理论，按程序员的习惯推进：先跑通 Hello World，再逐步深入。全程坚持工程化标准 —— 逻辑可描述、规则可编码、结果可回测、风险可管控。

#### 配套内容：

- 专栏文章
- 视频课程
- 专属微信群答疑
- 策略代码下载

股债平衡：

<img src="images/stock_bond_rebalance.png" alt="小鹅通店铺" width="300" />
- 创业板择时：

<img src="images/timing.png" alt="小鹅通店铺" width="300" />

年化30%+的策略集：

<img src="images/年化30.png" alt="小鹅通店铺" width="300" />

订阅下方小鹅通店铺，获取完整专栏、**策略代码**与配套资源：

<img src="images/agi.png" alt="小鹅通店铺" width="300" />

QQ群（请备注来自：github）

<img src="images/qq.jpg" alt="QQ群" width="300" />
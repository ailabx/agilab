# 量化策略研究看板（GitHub Pages）

一个**自动更新**的量化回测看板：GitHub Actions 每天定时（工作日北京时间 18:00）
增量下载 Tushare 数据 → 回测 `strategies/` 下全部 TOML 策略 → 重新生成静态站点 → 发布到 GitHub Pages。

推送代码后不用任何服务器、不用打开电脑，页面每天自动长出新数据和新结论。

## 页面结构

| 页面 | 内容 |
|---|---|
| `site/index.html` | 总览：KPI 总览、策略指标表、累计收益/回撤对比、逐年收益热力矩阵、各策略当前持仓、自动重算的结论 |
| `site/all.html` | 策略综合对比（指标 + 净值/回撤 + 逐年矩阵） |
| `site/about.html` | 关于我们：品牌介绍 + 小鹅通课程二维码 / QQ 群二维码 / QQ 与邮箱联系方式 |
| `site/strategy_<slug>.html` | 单策略详情：8 项核心指标、累计收益/回撤、逐年收益、当前持仓、历史调仓记录（可搜索过滤） |
| `site/data/summary.json` | 机器可读汇总（策略指标、持仓、更新状态），供二次消费 |
| `site/assets/chart.umd.min.js` | 随仓库自带的 Chart.js，**不依赖外网 CDN** |

## 部署到 GitHub Pages（作为 agilab 子目录发布）

本目录位于 `ailabx/agilab` 仓库的 `quant/` 下，由仓库根的
`.github/workflows/quant.yml` 定时构建并发布到
`https://ailabx.github.io/agilab/quant/`（根路径 `…/agilab/` 是自动跳转页）。

### 1. 配置 Tushare Token（Secret）

`agilab` 仓库页面 → **Settings → Secrets and variables → Actions → New repository secret**：

- Name: `TUSHARE_TOKEN`
- Secret: 你的 Tushare token（[免费注册](https://tushare.pro/register)后在个人主页复制）

> 不配也能跑：工作流检测到没有 token 会自动降级为 `--no-data`，用仓库自带历史数据回测，
> 页面照常更新（只是数据不推进）。但**要每天拿到新行情，必须配**。

### 2. 开启 Pages 发布源

仓库页面 → **Settings → Pages → Build and deployment**：

- Source 选择 **GitHub Actions**（不要选 Deploy from a branch）

然后在 **Actions** 页找到 **Quant Site Build & Deploy** → **Run workflow** 手动触发一次。
跑完后页面地址是：

```
https://ailabx.github.io/agilab/quant/
```

之后的每个工作日北京时间 18:00 会自动跑一次；随时可在 Actions 页手动重跑。

## 工作流做了什么

`.github/workflows/quant.yml`（在仓库根目录）：

1. **Checkout + Python 3.12 + pip install**（`quant/requirements.txt` 只装 pandas / numpy / pyarrow / tushare）
2. **`python build_site.py`**（`working-directory: quant`；配了 token 时）：增量下载 → 回测全部策略 → 生成 `quant/site/`
3. **回写 `quant/data/` 与 `quant/state/`**：把本次增量下载的 CSV 提交回仓库，下次从最新日期继续，不会重复下载历史
4. **拼装 `_site/`**：`quant/site/` 复制到 `_site/quant/`，根路径写一个跳转页
5. **上传并部署 `_site/`** 到 GitHub Pages

`concurrency: pages` 保证同一时间只会有一个部署在跑，不会互相覆盖。
`_site/` 是临时产物，已在 `.gitignore` 中忽略。

## 本地运行

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python build_site.py --no-data   # 只用仓库自带数据回测并生成站点（不需要 token，约 30 秒）
python build_site.py             # 完整流程：先增量下载数据再回测（需要 TUSHARE_TOKEN）
```

打开 `site/index.html` 即可看页面（`assets/` 里的 Chart.js 已本地化，离线也能渲染图表）。

数据更新逻辑在 `update_data.py`：

- **ETF 日线**：从本地 CSV 最新日期 +1 天增量拉取（按年分批规避接口上限）；
  复权因子全量拉一次后重算 `adj_close = close × adj_factor`，保证分红除权后历史复权价连续
- **场外基金净值**：每只从本地最新日期次日增量
- **ETF 份额 / SW 行业估值**：从本地最新日期（含当日）增量
- 单只失败只记入 `state/update_status.json` 的 `failed`，不影响其余数据和回测继续


## 修改「关于我们」与联系方式

所有联系方式集中在根目录 **`site_config.toml`**，改完重新 `python build_site.py --no-data` 即可：

```toml
[brand]
name = "量化策略研究平台"
tagline = "可追溯、可复现的量化回测与策略研究"

[intro]
title = "关于我们"
desc = "首段介绍……"

[contact]
email = "hello@example.com"
wechat = "quant-research"
wechat_qr = ""              # 可选：site/assets/qr_wechat.png，留空则按微信号自动生成二维码

[xiaoe]
title = "核心课程"           # 卡片小标题（留空默认「小鹅通店铺」）
name = "以交易为生：“第二曲线”实盘导向实战策略课"
url = ""                     # 店铺主页链接（可点击）；留空则仅展示二维码
desc = "全站策略代码详解课程 ·「授人以渔」"
qr = "assets/qr_xiaoe.png"   # 课程二维码图片

[qq]
name = "QQ 交流群"
group = "123456789"
desc = "策略交流、问题答疑、更新通知"
qr = "assets/qr_qq.png"     # 真实群二维码：把图片放到 site/assets/qr_qq.png
```

- 任何字段留空，对应卡片自动隐藏
- 小鹅通 / 微信没传图片时会用 **`qrcode.min.js`（已本地化到 `site/assets/`）按文本自动生成二维码**
- 二维码图片放在 `site/assets/`：`qr_xiaoe.png`（课程）、`qr_qq.png`（群）、`qr_qq_personal.png`（个人 QQ）
- 关于我们页顶部导航栏右侧有入口；总览页首屏「核心策略」按钮右侧也有「联系我们」按钮直达

## 加策略 / 改策略

往 `strategies/` 丢一个新 `*.toml`，重新触发工作流即可——下一次构建会自动把它
纳入回测、指标表、净值/回撤曲线、逐年矩阵，并生成独立详情页。
策略写法见 `strategies/` 内各 TOML 的注释（引擎支持 `[signal]` 信号轮动与
`[weights]` 恒定权重两类；期货 `[[leg]]` 策略不在本看板内，会被自动跳过）。

## 目录结构

```
├─ .github/workflows/quant.yml   定时任务（在仓库根）：更新数据 → 回测 → 发布 Pages 到 /quant/
├─ engine.py                     统一回测引擎（TOML 驱动，场内/场外通吃）
├─ indicators.py                 指标与因子唯一出处
├─ pos_report.py                 持仓/调仓 HTML 片段
├─ tushare_utils.py              Tushare 数据下载与本地存储
├─ update_data.py                增量数据更新（Actions 友好版）
├─ build_site.py                 站点生成器（总览 + 策略详情 + 对比）
├─ daily_update.py              策略遍历（被 build_site 复用）
├─ config.py                     Tushare token 配置读取
├─ strategies/                   声明式策略 TOML
├─ data/                         本地行情 CSV（随仓库分发，供离线回测）
├─ state/update_status.json      最近一次数据更新状态（页面顶部展示）
└─ site/                         生成的静态站点（发布到 GitHub Pages 的 /quant/ 子路径）
```

## 口径约定

- T 收盘信号 T 收盘成交，无未来函数
- 年化收益 = CAGR = (终值/初值)^(252/交易日数)
- 夏普 = CAGR / 年化波动（无风险利率按 0）；佣金 = 换手 × 单边成本
- 涨红跌绿（A 股习惯）；所有业绩均为历史回测，不构成投资建议

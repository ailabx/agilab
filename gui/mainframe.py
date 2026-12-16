"""AgiLab 主窗口"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import wx
import wx.html2


DEFAULT_TITLE = "AGI智能投研平台 - AGI实验室出品"

# 工具栏按钮配色（与页面主题协调）
_TOOL_COLORS = [
    (79, 70, 229),    # 设置 - indigo
    (16, 185, 129),    # 因子库 - emerald
    (245, 158, 11),    # 仪表盘 - amber
    (236, 72, 153),    # 因子挖掘 - pink
    (59, 130, 246),    # 策略回测 - blue
    (100, 116, 139),   # 日志 - slate
]


class MainFrame(wx.Frame):
    def __init__(self, url: str = "http://127.0.0.1:8765", title: str = DEFAULT_TITLE) -> None:
        super().__init__(None, title=title, size=(1440, 900))
        self.url = url

        panel = wx.Panel(self)
        self._main_sizer = wx.BoxSizer(wx.VERTICAL)

        backend = wx.html2.WebViewBackendEdge if wx.html2.WebView.IsBackendAvailable(wx.html2.WebViewBackendEdge) else wx.html2.WebViewBackendDefault
        self.webview = wx.html2.WebView.New(panel, backend=backend)
        self._main_sizer.Add(self.webview, 1, wx.EXPAND)

        # 日志面板：固定高度 200，可切换显示/隐藏
        self.log_panel = wx.Panel(panel, size=(-1, 200))
        self.log_panel.SetMinSize((-1, 200))
        self.log_panel.SetMaxSize((-1, 200))
        log_sizer = wx.BoxSizer(wx.VERTICAL)
        self.log_text = wx.TextCtrl(
            self.log_panel,
            style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_RICH2 | wx.HSCROLL,
        )
        log_sizer.Add(self.log_text, 1, wx.EXPAND)
        self.log_panel.SetSizer(log_sizer)
        self._main_sizer.Add(self.log_panel, 0, wx.EXPAND)

        panel.SetSizer(self._main_sizer)

        self.statusbar = self.CreateStatusBar(2)
        self.statusbar.SetStatusText("Ready", 0)
        self.statusbar.SetStatusText(url, 1)

        self._setup_toolbar()
        self._setup_menubar()

        self.Maximize(True)
        self.Show()

        self.webview.LoadURL(f"{url}/dashboard")

    # ------------------------------------------------------------------
    # 图标绘制
    # ------------------------------------------------------------------
    @staticmethod
    def _tool_bitmap(art: str, fallback_color: tuple[int, int, int] | None = None) -> wx.Bitmap:
        """获取 wx 内置图标；若失败且提供了颜色，则返回单色占位位图"""
        try:
            return wx.ArtProvider.GetBitmap(art, wx.ART_TOOLBAR, (24, 24))
        except Exception:
            if fallback_color:
                bmp = wx.Bitmap(24, 24)
                dc = wx.MemoryDC(bmp)
                dc.SetBackground(wx.Brush(wx.Colour(*fallback_color)))
                dc.Clear()
                dc.SelectObject(wx.NullBitmap)
                return bmp
            return wx.Bitmap(24, 24)

    def _setup_menubar(self) -> None:
        menubar = wx.MenuBar()

        file_menu = wx.Menu()
        file_menu.Append(wx.ID_REFRESH, "刷新当前页\tF5", "刷新 WebView")
        file_menu.AppendSeparator()
        file_menu.Append(wx.ID_EXIT, "退出\tAlt+F4", "退出应用")
        menubar.Append(file_menu, "文件")

        nav_menu = wx.Menu()
        nav_menu.Append(1001, "首页", "打开首页")
        nav_menu.Append(1002, "量化看板", "打开量化看板")
        nav_menu.Append(1003, "聊天", "打开聊天页")
        nav_menu.Append(1006, "设置", "打开设置页")
        nav_menu.AppendSeparator()
        nav_menu.Append(1004, "在浏览器中打开", "在系统默认浏览器中打开")
        menubar.Append(nav_menu, "导航")

        view_menu = wx.Menu()
        view_menu.Append(1007, "显示/隐藏日志窗口\tCtrl+L", "切换日志窗口的显示与隐藏")
        menubar.Append(view_menu, "查看")

        data_menu = wx.Menu()
        data_menu.Append(3001, "数据增量更新", "增量更新日线、复权因子、日频指标以及 PIT 财务数据")
        data_menu.Append(3003, "ETF 增量更新", "增量更新 ETF 日线数据；本地无历史数据时自动从 20100101 全量构建")
        data_menu.Append(3004, "ETF 全量构建", "从 20100101 起构建 ETF 历史数据（已存在的日期自动跳过），预计 25~30 分钟")
        data_menu.Append(3005, "场外基金 增量更新", "增量更新场外基金净值（配置池：股票指数/债券主动/A类）；无历史时自动全量构建")
        data_menu.Append(3006, "场外基金 全量构建", "从 20100101 起逐只拉取配置池净值（约 5200 只，预计 15~20 分钟）")
        data_menu.Append(3007, "期货 增量更新", "增量更新期货合约日线与主力映射，并重拼主连复权序列")
        data_menu.Append(3008, "期货 全量构建", "从 20100101 起构建全部月合约日线+映射+主连复权（约 30 分钟）")
        data_menu.Append(3009, "可转债 增量更新", "增量更新可转债日线与转股价历史；无历史时自动全量构建")
        data_menu.Append(3010, "可转债 全量构建", "从 20200101 起构建可转债日线+转股价历史（约 12 分钟）")
        data_menu.Append(3002, "因子预计算", "基于本地已有日线数据预计算因子宽表")
        menubar.Append(data_menu, "数据")

        help_menu = wx.Menu()
        help_menu.Append(wx.ID_ABOUT, "关于", "关于 AgiLab")
        menubar.Append(help_menu, "帮助")

        self.SetMenuBar(menubar)

        self.Bind(wx.EVT_MENU, self.on_refresh, id=wx.ID_REFRESH)
        self.Bind(wx.EVT_MENU, self.on_exit, id=wx.ID_EXIT)
        self.Bind(wx.EVT_MENU, self.on_nav_home, id=1001)
        self.Bind(wx.EVT_MENU, self.on_nav_dashboard, id=1002)
        self.Bind(wx.EVT_MENU, self.on_nav_chat, id=1003)
        self.Bind(wx.EVT_MENU, self.on_open_browser, id=1004)
        self.Bind(wx.EVT_MENU, self.on_nav_settings, id=1006)
        self.Bind(wx.EVT_MENU, self.on_toggle_log, id=1007)
        self.Bind(wx.EVT_MENU, self.on_data_update, id=3001)
        self.Bind(wx.EVT_MENU, self.on_etf_update, id=3003)
        self.Bind(wx.EVT_MENU, self.on_etf_build, id=3004)
        self.Bind(wx.EVT_MENU, self.on_fund_update, id=3005)
        self.Bind(wx.EVT_MENU, self.on_fund_build, id=3006)
        self.Bind(wx.EVT_MENU, self.on_future_update, id=3007)
        self.Bind(wx.EVT_MENU, self.on_future_build, id=3008)
        self.Bind(wx.EVT_MENU, self.on_cb_update, id=3009)
        self.Bind(wx.EVT_MENU, self.on_cb_build, id=3010)
        self.Bind(wx.EVT_MENU, self.on_factor_precompute, id=3002)
        self.Bind(wx.EVT_MENU, self.on_about, id=wx.ID_ABOUT)

    def _setup_toolbar(self) -> None:
        toolbar = self.CreateToolBar(wx.TB_HORIZONTAL | wx.NO_BORDER | wx.TB_FLAT | wx.TB_TEXT)
        labels = ("设置", "因子库", "仪表盘", "因子挖掘", "策略回测", "日志")
        ids = [2001, 2002, 2003, 2004, 2005, 2006]
        art_map = [
            wx.ART_EXECUTABLE_FILE,
            wx.ART_FOLDER_OPEN,
            wx.ART_REDO,
            wx.ART_FIND,
            wx.ART_REPORT_VIEW,
            wx.ART_HELP_SETTINGS,
        ]
        for tid, label, art in zip(ids, labels, art_map):
            # 优先使用 wx 内置图标，失败时 fallback 到空位图
            try:
                bmp = wx.ArtProvider.GetBitmap(art, wx.ART_TOOLBAR, (24, 24))
            except Exception:
                bmp = wx.Bitmap(24, 24)
            toolbar.AddTool(tid, label, bmp, shortHelp=label)
        toolbar.Realize()

        self.Bind(wx.EVT_TOOL, self.on_nav_settings, id=2001)
        self.Bind(wx.EVT_TOOL, self.on_nav_factor_library, id=2002)
        self.Bind(wx.EVT_TOOL, self.on_nav_dashboard, id=2003)
        self.Bind(wx.EVT_TOOL, self.on_nav_factor_mining, id=2004)
        self.Bind(wx.EVT_TOOL, self.on_nav_backtest, id=2005)
        self.Bind(wx.EVT_TOOL, self.on_toggle_log, id=2006)

    def log(self, message: str) -> None:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        full = f"[{timestamp}] {message}\n"
        wx.CallAfter(self.log_text.AppendText, full)

    def on_refresh(self, event: wx.Event | None = None) -> None:
        self.webview.Reload()

    def on_exit(self, event: wx.Event | None = None) -> None:
        self.Close()

    def on_nav_home(self, event: wx.Event | None = None) -> None:
        self.webview.LoadURL(f"{self.url}/dashboard")

    def on_nav_dashboard(self, event: wx.Event | None = None) -> None:
        self.webview.LoadURL(f"{self.url}/dashboard")

    def on_nav_chat(self, event: wx.Event | None = None) -> None:
        self.webview.LoadURL(f"{self.url}/chat")

    def on_open_browser(self, event: wx.Event | None = None) -> None:
        import webbrowser
        webbrowser.open(self.url)

    def on_nav_settings(self, event: wx.Event | None = None) -> None:
        self.webview.LoadURL(f"{self.url}/settings")

    def on_nav_factor_library(self, event: wx.Event | None = None) -> None:
        self.webview.LoadURL(f"{self.url}/factor-library")

    def on_nav_factor_mining(self, event: wx.Event | None = None) -> None:
        self.webview.LoadURL(f"{self.url}/factor-mining")

    def on_nav_backtest(self, event: wx.Event | None = None) -> None:
        self.webview.LoadURL(f"{self.url}/strategy/backtest")

    def on_toggle_log(self, event: wx.Event | None = None) -> None:
        """切换日志面板的显示/隐藏，并释放/占用 sizer 空间"""
        show = not self.log_panel.IsShown()
        self.log_panel.Show(show)
        self._main_sizer.Show(self.log_panel, show, recursive=True)
        self._main_sizer.Layout()
        self.Refresh()

    def on_data_update(self, event: wx.Event | None = None) -> None:
        def _run() -> None:
            try:
                from alphalab.data import DataBuilderUtils
                builder = DataBuilderUtils()
                wx.CallAfter(self.log, "开始数据增量更新...")
                builder.update()
                wx.CallAfter(self.log, "个股日线数据更新完成")
                builder.build_pit_events()
                wx.CallAfter(self.log, "PIT 数据更新完成")
                wx.CallAfter(self.log, "历史数据构建完成")
            except Exception as exc:  # noqa: BLE001
                wx.CallAfter(self.log, f"数据更新失败: {exc}")
        threading.Thread(target=_run, daemon=True).start()

    def _run_asset_task(self, title: str, action, building_flag: str) -> None:
        """通用资产数据任务: 后台线程 + 日志回调 + 防重入"""
        if getattr(self, building_flag, False):
            wx.MessageBox(f"{title}正在进行中，请勿重复启动", "提示", wx.OK | wx.ICON_INFORMATION)
            return

        def _run() -> None:
            setattr(self, building_flag, True)
            try:
                from alphalab.data import DataBuilderUtils
                builder = DataBuilderUtils(log=self.log)
                wx.CallAfter(self.log, f"开始 {title}...")
                action(builder)
                wx.CallAfter(self.log, f"{title}完成")
            except Exception as exc:  # noqa: BLE001
                wx.CallAfter(self.log, f"{title}失败: {exc}")
            finally:
                setattr(self, building_flag, False)
        threading.Thread(target=_run, daemon=True).start()

    def _confirm_build(self, title: str, detail: str) -> bool:
        return wx.MessageBox(
            f"{detail}\n\n确认开始？",
            title,
            wx.YES_NO | wx.ICON_QUESTION,
        ) == wx.YES

    def on_etf_update(self, event: wx.Event | None = None) -> None:
        """ETF 增量更新：无本地历史数据时自动从 20100101 全量构建"""
        self._run_asset_task(
            "ETF 数据增量更新",
            lambda b: b.update(asset="etf"),
            "_etf_building",
        )

    def on_etf_build(self, event: wx.Event | None = None) -> None:
        """ETF 全量构建：从 20100101 起补全历史（已存在日期自动跳过）"""
        if not self._confirm_build(
            "ETF 全量构建",
            "将从 20100101 起构建 ETF 历史数据（已存在的日期自动跳过），\n预计需要 25~30 分钟，期间请勿关闭应用。",
        ):
            return
        self._run_asset_task(
            "ETF 全量构建",
            lambda b: b.build("20100101", asset="etf"),
            "_etf_building",
        )

    def on_fund_update(self, event: wx.Event | None = None) -> None:
        """场外基金 增量更新：无本地历史数据时自动全量构建"""
        self._run_asset_task(
            "场外基金净值增量更新",
            lambda b: b.update(asset="fund"),
            "_fund_building",
        )

    def on_fund_build(self, event: wx.Event | None = None) -> None:
        """场外基金 全量构建：逐只拉取配置池全历史净值"""
        if not self._confirm_build(
            "场外基金全量构建",
            "将从 20100101 起逐只拉取配置池（约 5200 只）净值历史，\n预计需要 15~20 分钟，期间请勿关闭应用。",
        ):
            return
        self._run_asset_task(
            "场外基金全量构建",
            lambda b: b.build("20100101", asset="fund"),
            "_fund_building",
        )

    def on_future_update(self, event: wx.Event | None = None) -> None:
        """期货 增量更新：合约日线+映射，并重拼主连复权序列"""
        self._run_asset_task(
            "期货数据增量更新",
            lambda b: b.update(asset="future"),
            "_future_building",
        )

    def on_future_build(self, event: wx.Event | None = None) -> None:
        """期货 全量构建：全部月合约日线 + 映射 + 主连复权"""
        if not self._confirm_build(
            "期货全量构建",
            "将从 20100101 起构建全部月合约日线、主力映射与主连复权序列\n"
            "（约 30 分钟，数据约 300MB），期间请勿关闭应用。",
        ):
            return

        def _action(builder):
            builder.build("20100101", asset="future")
            builder._downloader("future").build_main_series()
        self._run_asset_task(
            "期货全量构建",
            _action,
            "_future_building",
        )

    def on_cb_update(self, event: wx.Event | None = None) -> None:
        """可转债 增量更新：日线 + 转股价历史；无历史时自动全量构建"""
        self._run_asset_task(
            "可转债数据增量更新",
            lambda b: b.update(asset="cb"),
            "_cb_building",
        )

    def on_cb_build(self, event: wx.Event | None = None) -> None:
        """可转债 全量构建：日线 + 转股价历史"""
        from alphalab.data.cb_downloader import CBDownloader

        cb_start = CBDownloader.DEFAULT_START  # 20200101
        if not self._confirm_build(
            "可转债全量构建",
            f"将从 {cb_start} 起构建可转债日线与转股价历史（含退市券），\n预计需要 12 分钟，期间请勿关闭应用。",
        ):
            return

        def _action(builder):
            builder.build(cb_start, asset="cb")
            builder._downloader("cb").download_share(cb_start)
        self._run_asset_task(
            "可转债全量构建",
            _action,
            "_cb_building",
        )

    def on_factor_precompute(self, event: wx.Event | None = None) -> None:
        """因子预计算：复用 scripts/compute_factors.py 的增量更新逻辑"""
        def _run() -> None:
            try:
                from alphalab.lab.factors.updater import FactorUpdater

                wx.CallAfter(self.log, "开始因子预计算（增量更新）...")
                updater = FactorUpdater()
                updater.update()
                wx.CallAfter(self.log, "因子预计算完成")
            except Exception as exc:  # noqa: BLE001
                wx.CallAfter(self.log, f"因子预计算失败: {exc}")
        threading.Thread(target=_run, daemon=True).start()

    def on_about(self, event: wx.Event | None = None) -> None:
        wx.MessageBox(
            "AGI智能投研平台\n由 AGI实验室 出品\n\n基于 wxPython + FastAPI WebView 构建",
            "关于",
            wx.OK | wx.ICON_INFORMATION,
        )

    def start_server(self, port: int | None = None) -> None:
        if port is None:
            # 从 url 解析端口，默认 8765
            from urllib.parse import urlparse
            parsed = urlparse(self.url)
            port = parsed.port or 8765

        def _run() -> None:
            import uvicorn
            from backend.server import app
            uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
        thread = threading.Thread(target=_run, daemon=True)
        thread.start()


def run_mainframe(url: str = "http://127.0.0.1:8765") -> None:
    app = wx.App(False)
    frame = MainFrame(url=url)
    frame.start_server()
    app.MainLoop()


if __name__ == "__main__":
    run_mainframe()

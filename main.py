"""AgiLab 入口

运行: .venv/Scripts/python.exe main.py
访问: http://localhost:8765

支持两种启动模式：
- 默认: 启动 wxPython 桌面主窗口，内嵌 WebView 加载 FastAPI 服务。
- --server: 仅启动 FastAPI Web 服务。
"""

from __future__ import annotations

import os
import sys

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def _run_server(port: int = 8765) -> None:
    import uvicorn
    from backend.server import app

    uvicorn.run(app, host="127.0.0.1", port=port)


def _run_gui(port: int = 8765) -> None:
    from gui.mainframe import run_mainframe

    run_mainframe(url=f"http://127.0.0.1:{port}")


def main() -> None:
    port = 8765
    if "--port" in sys.argv:
        idx = sys.argv.index("--port")
        port = int(sys.argv[idx + 1])
    if "--server" in sys.argv:
        _run_server(port=port)
    else:
        _run_gui(port=port)


if __name__ == "__main__":
    main()

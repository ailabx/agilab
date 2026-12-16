"""
增量更新入口

右键直接运行即可。
"""

import sys
from pathlib import Path

# 将项目根目录加入 Python 路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from alphalab.data.downloader import Downloader
from alphalab.data.pit_financials import build_pit_events


if __name__ == "__main__":
    # 1. 增量更新日线
    downloader = Downloader()
    downloader.update()

    # 2. 增量更新 PIT 财务指标
    print("更新 PIT 财务指标...")
    build_pit_events()

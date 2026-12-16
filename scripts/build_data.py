"""
历史数据构建入口

右键直接运行即可。
"""

import sys
from pathlib import Path

# 将项目根目录加入 Python 路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from alphalab.data.downloader import Downloader


if __name__ == "__main__":
    downloader = Downloader()
    downloader.build(start_date="20100101")

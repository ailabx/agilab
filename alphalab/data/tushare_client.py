"""
Tushare 客户端封装

统一读取 Tushare token，提供常用接口的封装。
"""

from time import sleep, time
from threading import Lock
from typing import Optional

import pandas as pd
import tushare as ts

from alphalab.config import config


class TushareClient:
    """Tushare 客户端"""

    # 全局最小请求间隔（秒），用于规避频率限制
    _MIN_INTERVAL = 0.15
    _last_request_time: Optional[float] = None
    _lock = Lock()

    def __init__(self, token: Optional[str] = None):
        """
        初始化 Tushare 客户端

        Args:
            token: Tushare token，默认从配置文件读取
        """
        self.token = token or config.TS_TOKEN
        if not self.token:
            raise ValueError("Tushare token 未配置，请先在 ~/.agilab/config.toml 中设置 TS_TOKEN")
        ts.set_token(self.token)
        self.pro = ts.pro_api()

    def __repr__(self):
        return f"<TushareClient token={'***' if self.token else '未设置'}>"

    def query(self, api_name: str, **kwargs) -> pd.DataFrame:
        """
        通用 Tushare 接口查询

        Args:
            api_name: Tushare API 名称
            **kwargs: 接口参数

        Returns:
            查询结果 DataFrame
        """
        # 统一限流
        with self._lock:
            if self._last_request_time is not None:
                elapsed = time() - self._last_request_time
                if elapsed < self._MIN_INTERVAL:
                    sleep(self._MIN_INTERVAL - elapsed)
            self._last_request_time = time()

        try:
            df = self.pro.query(api_name, **kwargs)
        except Exception as e:
            raise RuntimeError(f"Tushare 接口 {api_name} 调用失败: {e}")
        return df


if __name__ == "__main__":
    # 独立测试
    client = TushareClient()
    print(client)
    print("测试接口 trade_cal:")
    cal = client.query("trade_cal", start_date="20240101", end_date="20240110")
    print(cal.head())

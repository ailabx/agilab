"""
因子更新入口

支持全量重建、增量更新、指定年份更新。
"""

from datetime import datetime
from typing import List, Optional

from alphalab.lab.factors.storage import FactorStorage


class FactorUpdater:
    """因子更新器"""

    def __init__(self):
        self.factor_storage = FactorStorage()

    def _get_years(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> List[int]:
        """根据日期范围获取年份列表"""
        if start_date is None:
            # 简化处理：默认从 2010 开始
            start_date = "20100101"
        if end_date is None:
            end_date = datetime.now().strftime("%Y%m%d")

        start_year = int(start_date[:4])
        end_year = int(end_date[:4])
        return list(range(start_year, end_year + 1))

    def build(self, start_date: Optional[str] = None, end_date: Optional[str] = None):
        """
        全量构建因子

        从 start_date 到 end_date，对所有内置因子重新计算。
        """
        years = self._get_years(start_date, end_date)
        print(f"因子全量构建: {years[0]} ~ {years[-1]}")
        self.factor_storage.update_range(years[0], years[-1])

    def update(self, end_date: Optional[str] = None):
        """
        增量更新因子

        从已有因子的最新日期更新到 end_date。
        只更新有行情数据且因子未补齐的年份。
        """
        if end_date is None:
            end_date = datetime.now().strftime("%Y%m%d")
        years = self._get_years(end_date=end_date)
        print(f"因子增量更新到 {end_date}，范围 {years[0]}~{years[-1]}")
        for year in years:
            if self.factor_storage.has_latest(year):
                print(f"{year} 年因子已是最新，跳过")
                continue
            self.factor_storage.update_year(year)

    def update_year(self, year: int):
        """更新单一年份"""
        self.factor_storage.update_year(year)


if __name__ == "__main__":
    updater = FactorUpdater()
    updater.build()

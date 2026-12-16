"""
因子计算入口脚本

右键运行即可更新因子数据。
"""

import os
import sys
import argparse

# 把项目根目录加入路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alphalab.lab.factors.updater import FactorUpdater


def main():
    parser = argparse.ArgumentParser(description="AlphaLab 因子计算")
    parser.add_argument("--build", action="store_true", help="全量构建")
    parser.add_argument("--update", action="store_true", help="增量更新")
    parser.add_argument("--year", type=int, help="指定年份")
    parser.add_argument("--start", type=str, help="开始日期 20200101")
    parser.add_argument("--end", type=str, help="结束日期 20201231")
    args = parser.parse_args()

    updater = FactorUpdater()

    if args.year:
        print(f"更新 {args.year} 年因子")
        updater.update_year(args.year)
    elif args.build:
        print("开始全量构建因子")
        updater.build(args.start, args.end)
    elif args.update:
        print("开始增量更新因子")
        updater.update(args.end)
    else:
        # 默认增量更新
        print("开始增量更新因子")
        updater.update()

    print("因子计算完成")


if __name__ == "__main__":
    main()

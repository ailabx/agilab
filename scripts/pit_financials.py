"""
PIT 财务数据下载与构建入口

用法:
    python scripts/pit_financials.py              # 增量更新：补齐 2010 年至今缺失年份，然后 build
    python scripts/pit_financials.py --download --year 2023
    python scripts/pit_financials.py --build
"""

import sys
from datetime import datetime
from pathlib import Path

# 将项目根目录加入 sys.path，避免手动设置 PYTHONPATH
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from alphalab.data.pit_financials import PITDataDownloader, PITStore, build_pit_events


START_YEAR = 2010


def _existing_years() -> set[int]:
    """返回已下载 raw 数据的年份集合"""
    store = PITStore()
    return {int(p.stem) for p in store.raw_path(0).parent.glob("*.parquet")}


def _missing_years() -> list[int]:
    """返回 2010 年至今未下载的年份"""
    current = datetime.now().year
    existing = _existing_years()
    return [y for y in range(START_YEAR, current + 1) if y not in existing]


def main():
    import argparse

    parser = argparse.ArgumentParser(description="PIT 财务数据下载与构建")
    parser.add_argument("--download", action="store_true", help="下载指定年份 raw 数据")
    parser.add_argument("--build", action="store_true", help="构建 pit_events.parquet")
    parser.add_argument("--year", type=int, default=None, help="年份，默认今年")
    parser.add_argument("--force", action="store_true", help="强制重新下载已存在年份")
    args = parser.parse_args()

    # 明确指定 --download 时：下载单年；--year 默认今年
    if args.download:
        year = args.year if args.year is not None else datetime.now().year
        raw_path = PITStore().raw_path(year)
        if raw_path.exists() and not args.force:
            print(f"{year} 年 raw 数据已存在，跳过（加 --force 可覆盖）")
            return
        dl = PITDataDownloader()
        df = dl.download_year(year)
        if df.empty:
            print(f"{year} 年无数据")
            return
        PITStore().save_raw(year, df)
        print(f"已保存 {year} 年 raw 数据，共 {len(df)} 条")
        return

    # 明确指定 --build 时：仅 build
    if args.build:
        df = build_pit_events()
        print(f"pit_events 构建完成，共 {len(df)} 条")
        return

    # 无参数默认行为：增量补齐 + build
    missing = _missing_years()
    if missing:
        print(f"检测到缺失年份: {missing}")
        dl = PITDataDownloader()
        for year in missing:
            df = dl.download_year(year)
            if df.empty:
                print(f"{year} 年无数据")
                continue
            PITStore().save_raw(year, df)
            print(f"已保存 {year} 年 raw 数据，共 {len(df)} 条")
    else:
        print("所有年份 raw 数据已存在")

    df = build_pit_events()
    print(f"pit_events 构建完成，共 {len(df)} 条")


if __name__ == "__main__":
    main()

"""
指数成分权重数据下载入口

用法:
    python scripts/index_weight.py              # 增量更新：补齐默认指数 2010 年至今
    python scripts/index_weight.py --index 000300.SH --year 2023
    python scripts/index_weight.py --all
"""

import sys
from datetime import datetime
from pathlib import Path

# 将项目根目录加入 sys.path，避免手动设置 PYTHONPATH
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from alphalab.data.index_weight import DEFAULT_INDEX_CODES, IndexWeightStore


START_YEAR = 2010


def _existing_years(index_code: str) -> set[int]:
    """返回某指数已下载的年份集合"""
    store = IndexWeightStore()
    from alphalab.data.index_weight import _index_weight_path

    years = set()
    for year in range(START_YEAR, datetime.now().year + 1):
        if _index_weight_path(index_code, year).exists():
            years.add(year)
    return years


def _missing_years(index_code: str) -> list[int]:
    """返回某指数 2010 年至今未下载的年份"""
    existing = _existing_years(index_code)
    return [y for y in range(START_YEAR, datetime.now().year + 1) if y not in existing]


def main():
    import argparse

    parser = argparse.ArgumentParser(description="指数成分权重数据下载")
    parser.add_argument("--index", type=str, default=None, help="指数代码，如 000300.SH")
    parser.add_argument("--year", type=int, default=None, help="年份，默认今年")
    parser.add_argument("--all", action="store_true", help="下载全部默认指数")
    parser.add_argument("--force", action="store_true", help="强制重新下载已存在年份")
    args = parser.parse_args()

    store = IndexWeightStore()

    # 明确指定 --index 和 --year：下载单年
    if args.index and args.year:
        index_code = args.index
        year = args.year
        from alphalab.data.index_weight import _index_weight_path

        path = _index_weight_path(index_code, year)
        if path.exists() and not args.force:
            print(f"{index_code} {year} 年已存在，跳过（加 --force 可覆盖）")
            return
        print(f"下载 {index_code} {year} 年成分股数据...")
        df = store.download_year(index_code, year)
        if df.empty:
            print(f"{index_code} {year} 年无数据")
            return
        store.save(index_code, year, df)
        print(f"已保存 {index_code} {year} 年数据，共 {len(df)} 条")
        return

    # 明确指定 --index：补齐该指数 2010 年至今
    if args.index:
        index_code = args.index
        missing = _missing_years(index_code)
        if not missing:
            print(f"{index_code} 所有年份已存在")
            return
        print(f"{index_code} 缺失年份: {missing}")
        for year in missing:
            print(f"下载 {index_code} {year} 年...")
            df = store.download_year(index_code, year)
            if df.empty:
                print(f"{index_code} {year} 年无数据")
                continue
            store.save(index_code, year, df)
            print(f"已保存 {index_code} {year} 年数据，共 {len(df)} 条")
        return

    # 默认：下载全部默认指数 2010 年至今缺失年份
    index_codes = list(DEFAULT_INDEX_CODES.keys()) if args.all else list(DEFAULT_INDEX_CODES.keys())
    for index_code in index_codes:
        print(f"\n处理指数 {index_code} ({DEFAULT_INDEX_CODES.get(index_code, '')})")
        missing = _missing_years(index_code)
        if not missing:
            print(f"  {index_code} 所有年份已存在")
            continue
        print(f"  缺失年份: {missing}")
        for year in missing:
            print(f"  下载 {index_code} {year} 年...")
            df = store.download_year(index_code, year)
            if df.empty:
                print(f"  {index_code} {year} 年无数据")
                continue
            store.save(index_code, year, df)
            print(f"  已保存 {index_code} {year} 年数据，共 {len(df)} 条")


if __name__ == "__main__":
    main()

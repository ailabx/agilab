"""
清理本地数据

右键直接运行，删除 ~/.agilab/datalake 下的所有数据。
"""

import shutil
from pathlib import Path

DATALAKE_DIR = Path.home() / ".agilab" / "datalake"

if __name__ == "__main__":
    if not DATALAKE_DIR.exists():
        print("数据目录不存在，无需清理")
        exit(0)

    # 删除 SQLite
    sqlite_dir = DATALAKE_DIR / "sqlite"
    if sqlite_dir.exists():
        shutil.rmtree(sqlite_dir)
        print(f"已删除: {sqlite_dir}")

    # 删除 Parquet
    parquet_dir = DATALAKE_DIR / "parquet"
    if parquet_dir.exists():
        shutil.rmtree(parquet_dir)
        print(f"已删除: {parquet_dir}")

    # 删除 raw_cache
    raw_cache_dir = DATALAKE_DIR / "raw_cache"
    if raw_cache_dir.exists():
        shutil.rmtree(raw_cache_dir)
        print(f"已删除: {raw_cache_dir}")

    # 删除 cache
    cache_dir = DATALAKE_DIR / "cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
        print(f"已删除: {cache_dir}")

    print("数据清理完成")

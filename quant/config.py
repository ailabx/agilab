"""
AlphaLab 平台配置模块

读取 ~/.agilab/config.toml 中的 Tushare token 等配置，
并提供统一的数据目录路径。
"""

import sys
from pathlib import Path
from typing import Dict, Any

try:
    import tomllib
except ImportError:
    import toml

    tomllib = None

# 项目根目录
BASE_DIR = Path(__file__).parent.parent

# 数据统一存放目录
DATALAKE_DIR = Path.home() / ".agilab" / "datalake"
DATALAKE_DIR.mkdir(parents=True, exist_ok=True)

# 各子目录
SQLITE_DIR = DATALAKE_DIR / "sqlite"
PARQUET_DIR = DATALAKE_DIR / "parquet"
CACHE_DIR = DATALAKE_DIR / "cache"

for _p in (SQLITE_DIR, PARQUET_DIR, CACHE_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# 配置文件路径
CONFIG_FILE = Path.home() / ".agilab" / "config.toml"


class Config:
    """配置管理类"""

    _CONFIG_KEYS = ["TS_TOKEN", "MODEL", "BASE_URL", "KEY"]
    _DEFAULTS = {
        "TS_TOKEN": "",
        "MODEL": "glm-5.2",
        "BASE_URL": "",
        "KEY": "",
    }

    def __init__(self):
        for key in self._CONFIG_KEYS:
            setattr(self, key, self._DEFAULTS[key])
        self._load()

    def _load(self):
        """从配置文件加载，缺失字段使用默认值"""
        if not CONFIG_FILE.exists():
            self._save()
            return
        try:
            if tomllib is not None:
                with open(CONFIG_FILE, "rb") as f:
                    data = tomllib.load(f)
            else:
                data = toml.load(CONFIG_FILE)
        except Exception as e:
            print(f"加载配置文件失败: {e}")
            return
        for key in self._CONFIG_KEYS:
            setattr(self, key, data.get(key, self._DEFAULTS[key]))

    def _save(self):
        """保存默认配置到文件（无任何写库时退回手写 TOML）"""
        data = {key: getattr(self, key) for key in self._CONFIG_KEYS}
        try:
            CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
            if tomllib is not None:
                try:
                    import tomli_w
                except ImportError:
                    tomli_w = None
                if tomli_w is not None:
                    with open(CONFIG_FILE, "wb") as f:
                        tomli_w.dump(data, f)
                    return
                # 标准库只有读没有写，手写这 4 个字符串字段足够
                lines = [f'{k} = "{v}"' for k, v in data.items()]
                CONFIG_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
            else:
                with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                    toml.dump(data, f)
        except Exception as e:
            print(f"保存配置文件失败: {e}")

    def get_all(self) -> Dict[str, Any]:
        """获取所有配置"""
        return {key: getattr(self, key) for key in self._CONFIG_KEYS}


config = Config()


if __name__ == "__main__":
    print("数据目录:", DATALAKE_DIR)
    print("SQLite 目录:", SQLITE_DIR)
    print("Parquet 目录:", PARQUET_DIR)
    print("当前配置:")
    for k, v in config.get_all().items():
        shown = "***" if k.endswith(("TOKEN", "KEY")) and v else v
        print(f"  {k}: {shown}")

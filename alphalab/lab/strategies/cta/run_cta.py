"""CTA 策略命令行入口

用法（在 E:/agilab 项目根目录下）:
    python alphalab/lab/strategies/cta/run_cta.py
    python alphalab/lab/strategies/cta/run_cta.py alphalab/lab/strategies/cta/cta_donchian_v1.toml --output-dir reports/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alphalab.lab.strategies.cta.runner import run_from_toml  # noqa: E402


def main():
    cta_dir = Path(__file__).resolve().parent
    builtins = sorted(cta_dir.glob("*.toml"))

    parser = argparse.ArgumentParser(description="运行 TOML 定义的 CTA 期货策略回测")
    parser.add_argument("toml", nargs="?", default=None,
                        help=f"策略 TOML 路径（可选，内置: {[p.name for p in builtins]}）")
    parser.add_argument("--output-dir", default=None, help="报告输出目录（可选）")
    args = parser.parse_args()

    toml_path = Path(args.toml) if args.toml else (builtins[0] if builtins else None)
    if toml_path is None or not toml_path.exists():
        print(f"未找到策略 TOML: {toml_path}")
        sys.exit(1)

    run_from_toml(toml_path, args.output_dir)


if __name__ == "__main__":
    main()

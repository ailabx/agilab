import json
import subprocess
from pathlib import Path

ROOT = Path("E:/agilab/alphalab/auto")
STRATEGY = ROOT / "strategies" / "strategy.py"


def make_strategy(scorer_code, lookback=20, top_k=10):
    return f'''"""Auto-generated strategy."""


def fit(train):
    return {{"lookback": {lookback}, "top_k": {top_k}}}


def allocate(observations, state):
    def score(row):
        f = row["features"]
{scorer_code}

    ranked = sorted(observations, key=score, reverse=True)
    selected = ranked[:state.get("top_k", 10)]
    if not selected:
        return {{}}
    w = 1.0 / len(selected)
    return {{row["symbol"]: w for row in selected}}
'''


candidates = [
    ("mom_top10", '        return f.get("mom20", 0.0) or 0.0', 20, 10),
    ("rev_top10", '        return -(f.get("mom20", 0.0) or 0.0)', 20, 10),
    ("mom_lowvol", '        return (f.get("mom20", 0.0) or 0.0) - 0.5 * (f.get("vol20", 0.0) or 0.0)', 20, 10),
    ("mom_trend", '        return (f.get("mom20", 0.0) or 0.0) + (f.get("trend20", 0.0) or 0.0)', 20, 10),
    ("mom_pe", '        return (f.get("mom20", 0.0) or 0.0) - 0.01 * (f.get("pe_ttm", 0.0) or 0.0)', 20, 10),
    ("lowpe_top10", '        return -1 * (f.get("pe_ttm", 1e6) or 1e6)', 20, 10),
    ("mom_rank", '        return (f.get("mom20_rank", 0.0) or 0.0) - 0.5 * (f.get("vol20_rank", 0.0) or 0.0)', 20, 10),
    ("mom_top5", '        return (f.get("mom20", 0.0) or 0.0) - 0.5 * (f.get("vol20", 0.0) or 0.0)', 20, 5),
    ("mom_top20", '        return (f.get("mom20", 0.0) or 0.0) - 0.5 * (f.get("vol20", 0.0) or 0.0)', 20, 20),
]

results = []
for name, code, lookback, top_k in candidates:
    STRATEGY.write_text(make_strategy(code, lookback, top_k))
    proc = subprocess.run(
        ["C:/Users/weijiabin/.workbuddy/binaries/python/envs/default/Scripts/python.exe", "run.py", "--description", name],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    try:
        result = json.loads(proc.stdout)
    except Exception:
        result = {"error": proc.stdout or proc.stderr}
    results.append({"name": name, "result": result})
    print(f"{name}: reward={result.get('reward')}, sharpe={result.get('metrics', {}).get('sharpe')}, "
          f"dd={result.get('metrics', {}).get('max_drawdown')}, status={result.get('status')}")

# Restore a clean default
STRATEGY.write_text(make_strategy('        return (f.get("mom20", 0.0) or 0.0) - 0.5 * (f.get("vol20", 0.0) or 0.0) + (f.get("trend20", 0.0) or 0.0)', 20, 10))
print("\n--- Summary ---")
for r in results:
    print(r["name"], r["result"].get("reward"), r["result"].get("status"))

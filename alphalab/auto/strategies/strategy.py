"""Baseline cross-sectional strategy. Agent edits only this file."""


def fit(train):
    return {"lookback": 60, "top_k": 10}


def allocate(observations, state):
    def score(row):
        f = row["features"]
        return -(f.get("mom20", 0.0) or 0.0)

    ranked = sorted(observations, key=score, reverse=True)
    selected = ranked[:state.get("top_k", 10)]
    if not selected:
        return {}
    w = 1.0 / len(selected)
    return {row["symbol"]: w for row in selected}

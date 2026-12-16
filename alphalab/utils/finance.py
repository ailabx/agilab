"""
金融工具函数

提供复权计算等常用金融工具函数。
"""

import pandas as pd


def adjust_price(df: pd.DataFrame, price_col: str, method: str = "hfq") -> pd.Series:
    """
    根据复权因子计算复权价格

    Args:
        df: 包含 price_col 和 factor 列的 DataFrame
        price_col: 价格列名
        method: "hfq" 后复权 / "qfq" 前复权 / "raw" 不复权

    Returns:
        复权后价格序列
    """
    if method == "raw":
        return df[price_col]
    if method not in {"hfq", "qfq"}:
        raise ValueError(f"未知复权方式: {method}")

    # 后复权 = 原始价 * factor
    if method == "hfq":
        return df[price_col] * df["factor"]

    # 前复权 = 原始价 * factor / 最新 factor
    latest_factor = df["factor"].iloc[-1]
    if latest_factor == 0:
        raise ValueError("最新复权因子为 0，无法计算前复权")
    return df[price_col] * df["factor"] / latest_factor


if __name__ == "__main__":
    # 独立测试
    test_df = pd.DataFrame({
        "close": [10.0, 11.0, 12.0],
        "factor": [1.0, 1.1, 1.2],
    })
    print("后复权:", adjust_price(test_df, "close", "hfq").tolist())
    print("前复权:", adjust_price(test_df, "close", "qfq").tolist())
    print("原始价:", adjust_price(test_df, "close", "raw").tolist())

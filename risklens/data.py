"""Loading prices and turning them into model inputs.

Rule for the whole file: row t may only use information known at the close of
day t. The target of row t is the return of day t+1.
"""
import numpy as np
import pandas as pd

WINDOW = 40        # days of history the network sees
DECAY = 0.94       # classic RiskMetrics decay for the volatility estimate
WARMUP = 250       # days needed before the first usable row
FEATURES = 4


def load_market(name: str) -> pd.DataFrame:
    """Real daily prices, 1999-2018, bundled with the `arch` package."""
    import arch.data.nasdaq
    import arch.data.sp500

    source = {"sp500": arch.data.sp500, "nasdaq": arch.data.nasdaq}[name]
    return source.load()[["High", "Low", "Close"]].astype(float)


def ewma_vol(returns: np.ndarray) -> np.ndarray:
    """Volatility estimate at the close of each day, that day included."""
    var = np.empty(len(returns))
    level = np.mean(returns[:20] ** 2)
    for t, r in enumerate(returns):
        level = DECAY * level + (1 - DECAY) * r * r
        var[t] = level
    return np.sqrt(np.maximum(var, 1e-8))


def prepare(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily table with returns (in %), volatility, features and target."""
    close = prices["Close"]
    df = pd.DataFrame(index=prices.index)
    df["ret"] = 100 * np.log(close / close.shift(1))
    df["range"] = 100 * np.log(prices["High"] / prices["Low"])
    df = df.dropna()
    df["vol"] = ewma_vol(df["ret"].to_numpy())
    slow = df["ret"].rolling(WARMUP, min_periods=20).std()
    # Dividing by volatility makes calm and stormy years comparable.
    df["f0"] = df["ret"] / df["vol"]
    df["f1"] = df["range"] / df["vol"]
    df["f2"] = np.log(df["vol"] / slow)
    df["f3"] = df["ret"].rolling(5).sum() / (df["vol"] * np.sqrt(5))
    df["target"] = df["ret"].shift(-1)          # unknown for the last row
    return df


def windows(df: pd.DataFrame):
    """Return (X, row numbers); X[i] ends at row number rows[i]."""
    f = df[[f"f{i}" for i in range(FEATURES)]].to_numpy(np.float32)
    f = np.clip(np.nan_to_num(f), -8, 8)
    rows = np.arange(WARMUP, len(df))
    X = np.stack([f[t - WINDOW + 1 : t + 1] for t in rows])
    return X, rows

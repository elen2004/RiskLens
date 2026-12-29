"""Forecast for the next trading day, used by the app."""
import numpy as np
import pandas as pd

from .calibrate import self_correct
from .data import WARMUP, prepare, windows
from .model import LEVELS, predict

MIN_DAYS = WARMUP + 100


def read_prices(file) -> pd.DataFrame:
    """Read a CSV with Date, High, Low, Close columns; explain any problem."""
    df = pd.read_csv(file)
    df.columns = [str(c).strip().title() for c in df.columns]
    missing = {"Date", "High", "Low", "Close"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for c in ("High", "Low", "Close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Date", "High", "Low", "Close"]).drop_duplicates("Date")
    df = df.set_index("Date").sort_index()[["High", "Low", "Close"]]
    if (df <= 0).any().any() or (df["High"] < df["Low"]).any():
        raise ValueError("Prices must be positive, and High cannot be below Low.")
    if len(df) < MIN_DAYS:
        raise ValueError(f"At least {MIN_DAYS} days of prices are needed; this file has {len(df)}.")
    return df


def add_day(prices: pd.DataFrame, move_pct: float) -> pd.DataFrame:
    """Append an imaginary day that moves by move_pct percent."""
    last = prices["Close"].iloc[-1]
    close = last * (1 + move_pct / 100)
    row = {"High": max(last, close), "Low": min(last, close), "Close": close}
    day = prices.index[-1] + pd.offsets.BDay()
    return pd.concat([prices, pd.DataFrame(row, index=[day])])


def next_day(prices: pd.DataFrame, models) -> dict:
    """{0.01: r, 0.05: r}: returns in % that should only be undercut that often."""
    df = prepare(prices)
    X, rows = windows(df)
    vol, y = df["vol"].to_numpy()[rows], df["target"].to_numpy()[rows]
    q = predict(models, X) * vol[:, None]
    # The unknown target of the last row is NaN and is never used: the last
    # forecast is written before its own outcome is looked at.
    return {lv: float(self_correct(q[:, i], y, vol, lv)[-1]) for i, lv in enumerate(LEVELS)}


def money(amount, ret_pct):
    """Loss in money for a log return in percent."""
    return amount * (1 - np.exp(ret_pct / 100))

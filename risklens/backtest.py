"""Walk-forward test: every forecast uses only data from before that day.

For each year the models are refitted on all earlier data, then used for that
year. Run:  python -m risklens.backtest
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import baselines, metrics
from .calibrate import self_correct
from .data import load_market, prepare, windows
from .model import LEVELS, fit, predict, save

ROOT = Path(__file__).resolve().parent.parent
MARKETS = ("sp500", "nasdaq")
METHODS = ("historical", "garch", "garch_sc", "network", "network_sc")


def forecast(markets, years):
    parts = {m: [] for m in markets}
    tables = {m: prepare(load_market(m)) for m in markets}
    wins = {m: windows(tables[m]) for m in markets}
    for year in years:
        start = pd.Timestamp(year, 1, 1)
        X, y = [], []
        for m, df in tables.items():
            W, rows = wins[m]
            # A training target must itself be known before the year starts.
            target_day = df.index.to_series().shift(-1).to_numpy()[rows]
            ok = target_day < np.datetime64(start)
            X.append(W[ok])
            y.append((df["target"] / df["vol"]).to_numpy()[rows][ok])
        # Interleave markets by time so that "latest 15%" is latest for both.
        order = np.argsort(np.concatenate([np.arange(len(a)) / len(a) for a in X]), kind="stable")
        nets = fit(np.concatenate(X)[order], np.concatenate(y)[order])
        for m, df in tables.items():
            W, rows = wins[m]
            day = df.index.to_series().shift(-1).to_numpy()[rows]
            use = (day >= np.datetime64(start)) & (day < np.datetime64(pd.Timestamp(year + 1, 1, 1)))
            r, ret = rows[use], df["ret"].to_numpy()
            vol = df["vol"].to_numpy()[r]
            out = pd.DataFrame({"actual": df["target"].to_numpy()[r], "vol": vol}, index=pd.DatetimeIndex(day[use], name="date"))
            p = baselines.garch_params(ret[df.index < start])
            preds = {
                "historical": baselines.historical(ret, r, LEVELS),
                "garch": baselines.garch(ret, p, LEVELS)[r],
                "network": predict(nets, W[use]) * vol[:, None],
            }
            for name, q in preds.items():
                for i, lv in enumerate(LEVELS):
                    out[f"{name}_{lv}"] = q[:, i]
            parts[m].append(out)
        print(year, "done", flush=True)
    result = {}
    for m in markets:
        df = pd.concat(parts[m])
        for base in ("garch", "network"):
            for lv in LEVELS:
                df[f"{base}_sc_{lv}"] = self_correct(df[f"{base}_{lv}"].to_numpy(), df["actual"].to_numpy(), df["vol"].to_numpy(), lv)
        result[m] = df
    return result


def score(df, period=None):
    if period:
        df = df.loc[period[0] : period[1]]
    y, rows = df["actual"].to_numpy(), []
    for lv in LEVELS:
        ref = metrics.pinball(df[f"garch_{lv}"].to_numpy(), y, lv)
        for name in METHODS:
            q = df[f"{name}_{lv}"].to_numpy()
            miss, loss = y < q, metrics.pinball(q, y, lv)
            dm = metrics.diebold_mariano(loss, ref)[1] if name != "garch" else np.nan
            rows.append(dict(level=lv, method=name, days=len(y), surprises=int(miss.sum()), rate=miss.mean(),
                             kupiec_p=metrics.kupiec(miss, lv), cluster_p=metrics.christoffersen(miss),
                             loss=loss.mean(), vs_garch=loss.mean() / ref.mean() - 1, dm_p=dm))
    return pd.DataFrame(rows)


def train_final(markets=MARKETS):
    """Network for the app, trained on everything up to the end of the data."""
    X, y, pos = [], [], []
    for m in markets:
        df = prepare(load_market(m))
        W, rows = windows(df)
        t = (df["target"] / df["vol"]).to_numpy()[rows]
        ok = np.isfinite(t)
        X.append(W[ok]); y.append(t[ok]); pos.append(np.arange(ok.sum()) / ok.sum())
    order = np.argsort(np.concatenate(pos), kind="stable")
    return fit(np.concatenate(X)[order], np.concatenate(y)[order])


def main():
    result = forecast(MARKETS, range(2005, 2019))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    tables = []
    for m, df in result.items():
        df.round(5).to_csv(ROOT / "results" / f"forecasts_{m}.csv")
        tables.append(score(df).assign(market=m, period="2005-2018"))
        tables.append(score(df, ("2007-07-01", "2009-06-30")).assign(market=m, period="crisis 2007-09"))
    table = pd.concat(tables)
    table.to_csv(ROOT / "results" / "scores.csv", index=False, float_format="%.5f")
    save(train_final(), ROOT / "models" / "network.pt")
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.max_rows", 99)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

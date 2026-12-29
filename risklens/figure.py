"""Draws docs/crisis.png:  python -m risklens.figure"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .backtest import ROOT


def main():
    df = pd.read_csv(ROOT / "results" / "forecasts_sp500.csv", index_col=0, parse_dates=True).loc["2007-07":"2009-06"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, sharey=True, layout="constrained")
    for ax, m, title in zip(axes, ("historical", "network_sc"), ("Last 250 days (standard method)", "RiskLens")):
        limit = df[f"{m}_0.05"]
        bad = df["actual"] < limit
        ax.scatter(df.index[~bad], df["actual"][~bad], s=6, color="#9aa5b1", label="Daily return")
        ax.scatter(df.index[bad], df["actual"][bad], s=16, color="#d1495b", label="Worse than forecast")
        ax.plot(limit, color="#1f5f8b", lw=1.5, label="Forecast loss limit (promised: 5% of days)")
        ax.set_title(f"{title}: exceeded on {bad.mean():.1%} of days", loc="left")
        ax.set_ylabel("S&P 500 return (%)")
        ax.set_ylim(-11.5, 15)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, ncols=3, loc="upper left", fontsize=8)
    (ROOT / "docs").mkdir(exist_ok=True)
    fig.savefig(ROOT / "docs" / "crisis.png", dpi=130)


if __name__ == "__main__":
    main()

# RiskLens

**How much could an investment lose tomorrow?** RiskLens answers with a small
neural network that corrects itself after every mistake. It does not predict
whether prices go up or down. It predicts how bad a bad day can be.

![Forecasts during the 2008 crisis](docs/crisis.png)

## Results

Real daily prices of the S&P 500 and Nasdaq. The models were refitted every year
on past data only, then tested on 3,523 days per market (2005–2018).

A "1 day in 20" loss limit should be exceeded on 5% of days:

| Method | S&P 500 | Nasdaq | S&P 500, 2007–09 crisis |
|---|---|---|---|
| Last 250 days (standard) | 5.8% | 5.6% | 9.9% |
| GARCH(1,1), Student-t | 5.9% | 5.9% | 8.3% |
| GARCH + self-correction | 5.1% | 5.1% | 6.2% |
| Network alone | 5.0% | 5.2% | 7.3% |
| **RiskLens (network + self-correction)** | **5.0%** | **5.1%** | **5.6%** |

A "1 day in 100" limit should be exceeded on 1% of days:

| Method | S&P 500 | Nasdaq | S&P 500, 2007–09 crisis |
|---|---|---|---|
| Last 250 days (standard) | 1.8% | 1.8% | 4.0% |
| GARCH(1,1), Student-t | 1.7% | 2.0% | 2.6% |
| GARCH + self-correction | 1.2% | 1.3% | 2.0% |
| Network alone | 1.8% | 1.8% | 3.0% |
| **RiskLens (network + self-correction)** | **1.2%** | **1.3%** | **1.6%** |

What this shows, and what it does not:

* Forecast error (pinball loss) is 11–14% lower than the standard 250-day method
  at the 5% level and 20–23% lower at the 1% level.
* RiskLens passes the Kupiec test on both markets and both levels. GARCH and the
  network alone each fail at the 1% level.
* Most of the reliability comes from the self-correction, which helps GARCH too.
* Against GARCH, RiskLens's gain in forecast error is small (1–5%) and **not
  statistically significant**. GARCH is a hard baseline to beat.

All numbers are in [results/scores.csv](results/scores.csv).

## How it works

1. **Inputs.** The last 40 days: return, daily range, volatility level and 5-day
   trend, all divided by current volatility so calm and stormy years look alike.
2. **Network.** Three small GRUs, averaged. They are trained with the pinball loss,
   which makes them learn quantiles instead of averages. The two loss limits
   cannot cross, by construction.
3. **Self-correction.** After a day worse than forecast, the limit moves down;
   after other days, it relaxes slightly. The steps balance only when the promise is
   kept. Based on adaptive conformal inference (Gibbs & Candès, 2021).

## Run it

Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

streamlit run app.py             # the app
python -m pytest -v              # tests
python -m risklens.backtest      # repeat the whole experiment (a few minutes)
python -m risklens.figure        # redraw the chart
```

The app has three tabs: a forecast for the next day (with a "what if the market
drops 5% first?" slider and CSV upload), a replay of 2005–2018, and the scoreboard.

## Code

| File | Purpose |
|---|---|
| `risklens/data.py` | prices to features, with no look-ahead |
| `risklens/model.py` | the network and its training |
| `risklens/calibrate.py` | self-correction |
| `risklens/baselines.py` | 250-day method and GARCH |
| `risklens/metrics.py` | Kupiec, Christoffersen and Diebold–Mariano tests |
| `risklens/backtest.py` | the walk-forward experiment |
| `app.py` | Streamlit app |

## Limits

* The data ends in 2018, so the 2020 crash is not tested.
* Two US stock indices that move together; other assets are untested.
* One day ahead only. A research project, not investment advice.

## Credits

Elen Janoyan, developed with the help of an AI assistant (Claude). Price data: Yahoo Finance, through the
[`arch`](https://github.com/bashtage/arch) package.

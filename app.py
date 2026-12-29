"""RiskLens app. Run:  streamlit run app.py"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from risklens import live, model
from risklens.data import load_market

ROOT = Path(__file__).parent
MARKETS = {"S&P 500": "sp500", "Nasdaq": "nasdaq"}
METHODS = {"network_sc": "RiskLens (network + self-correction)", "network": "Network alone",
           "garch_sc": "GARCH + self-correction", "garch": "GARCH", "historical": "Last 250 days"}

st.set_page_config(page_title="RiskLens", layout="wide")


@st.cache_resource
def network():
    return model.load(ROOT / "models" / "network.pt")


@st.cache_data
def prices_of(name):
    return load_market(name)


@st.cache_data
def results(name):
    return pd.read_csv(ROOT / "results" / f"forecasts_{name}.csv", index_col=0, parse_dates=True)


@st.cache_data
def forecast(prices):
    return live.next_day(prices, network())


st.title("RiskLens")
st.write("How much could an investment lose on the next trading day?")
tab_next, tab_replay, tab_score = st.tabs(["Next day", "Replay history", "Scoreboard"])

with tab_next:
    left, right = st.columns([1, 2], gap="large")
    with left:
        source = st.selectbox("Prices", [*MARKETS, "My own CSV"])
        amount = st.number_input("Amount invested", 100, 10_000_000, 10_000, step=100)
        prices = None
        if source == "My own CSV":
            file = st.file_uploader("CSV with Date, High, Low, Close", type="csv")
            if file:
                try:
                    prices = live.read_prices(file)
                except ValueError as err:
                    st.error(str(err))
        else:
            prices = prices_of(MARKETS[source])
        move = st.slider("What if the market first moves by (%)", -10.0, 10.0, 0.0, 0.5)
    with right:
        if prices is None:
            st.info("Upload a price file to see a forecast.")
        else:
            base = forecast(prices)
            shown = forecast(live.add_day(prices, move)) if move else base
            st.subheader(f"Day after {prices.index[-1]:%d %B %Y}" + (f", if that day moves {move:+.1f}%" if move else ""))
            for col, lv, text in zip(st.columns(2), (0.05, 0.01), ("1 day in 20", "1 day in 100")):
                now, before = live.money(amount, shown[lv]), live.money(amount, base[lv])
                col.metric(f"Loss exceeded about {text}", f"{now:,.0f}",
                           f"{now - before:+,.0f} compared with no move" if move else None, delta_color="inverse")
            st.caption("The included market data ends in December 2018. Upload a recent file for a current forecast. "
                       "This shows risk, not whether prices will rise or fall, and it is not investment advice.")

with tab_replay:
    c1, c2, c3 = st.columns(3)
    market = c1.selectbox("Market", list(MARKETS), key="replay_market")
    method = c2.selectbox("Method", list(METHODS), format_func=METHODS.get)
    level = c3.selectbox("Loss level", [0.05, 0.01], format_func=lambda v: f"1 day in {round(1 / v)}")
    df = results(MARKETS[market])
    first, last = st.slider("Period", 2005, 2018, (2007, 2009))
    part = df.loc[str(first) : str(last)]
    view = pd.DataFrame({"date": part.index, "actual": part["actual"].to_numpy(), "limit": part[f"{method}_{level}"].to_numpy()})
    view["surprise"] = (view["actual"] < view["limit"]).map({True: "yes", False: "no"})
    surprises = (view["surprise"] == "yes").mean()
    a, b = st.columns(2)
    a.metric("Days worse than forecast", f"{surprises:.1%}")
    b.metric("Promised", f"{level:.0%}")
    x = alt.X("date:T", title=None)
    tip = ["date:T", alt.Tooltip("actual:Q", format=".2f"), alt.Tooltip("limit:Q", format=".2f")]
    dots = alt.Chart(view).mark_circle(size=18).encode(
        x=x, y=alt.Y("actual:Q", title="Daily return (%)"), tooltip=tip,
        color=alt.Color("surprise:N", title="Worse than forecast", scale=alt.Scale(domain=["no", "yes"], range=["#9aa5b1", "#d1495b"])))
    line = alt.Chart(view).mark_line(color="#1f5f8b", strokeWidth=1.5).encode(x=x, y="limit:Q")
    st.altair_chart((dots + line).properties(height=420), width="stretch")

with tab_score:
    s = pd.read_csv(ROOT / "results" / "scores.csv")
    c1, c2, c3 = st.columns(3)
    name = c1.selectbox("Market", list(MARKETS), key="score_market")
    period = c2.selectbox("Period", s["period"].unique())
    lv = c3.selectbox("Loss level", [0.05, 0.01], format_func=lambda v: f"1 day in {round(1 / v)}", key="score_level")
    t = s[(s.market == MARKETS[name]) & (s.period == period) & (s.level == lv)].set_index("method").loc[list(METHODS)]
    st.dataframe(pd.DataFrame({
        "Method": [METHODS[m] for m in t.index],
        "Days worse than forecast": [f"{v:.2%}" for v in t["rate"]],
        "Promise kept (Kupiec test)": ["yes" if p > 0.05 else "no" for p in t["kupiec_p"]],
        "Forecast error (lower is better)": [f"{v:.4f}" for v in t["loss"]],
    }), hide_index=True, width="stretch")
    st.caption("Every forecast was made using only data from before that day.")

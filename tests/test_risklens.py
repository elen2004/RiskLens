import io

import numpy as np
import pandas as pd
import pytest
import torch

from risklens import baselines, live, metrics
from risklens.backtest import METHODS, ROOT
from risklens.calibrate import self_correct
from risklens.data import WINDOW, load_market, prepare, windows
from risklens.model import LEVELS, TailGRU, load, pinball


@pytest.fixture(scope="module")
def prices():
    return load_market("sp500").iloc[:900]


@pytest.fixture(scope="module")
def nets():
    return load(ROOT / "models" / "network.pt")


def test_features_never_see_the_future(prices):
    """Changing later prices must not change earlier inputs."""
    changed = prices.copy()
    changed.iloc[601:] *= 3
    a, b = prepare(prices).iloc[:600], prepare(changed).iloc[:600]
    pd.testing.assert_frame_equal(a.drop(columns="target"), b.drop(columns="target"))


def test_target_is_the_next_day(prices):
    df = prepare(prices)
    assert df["target"].iloc[10] == df["ret"].iloc[11]
    assert np.isnan(df["target"].iloc[-1])


def test_window_ends_today(prices):
    df = prepare(prices)
    X, rows = windows(df)
    assert X.shape[1] == WINDOW
    assert X[5][-1][0] == pytest.approx(df["f0"].iloc[rows[5]], rel=1e-5)


def test_quantiles_never_cross():
    q = TailGRU().eval()(torch.randn(500, WINDOW, 4) * 5)
    assert (q[:, 0] < q[:, 1]).all() and (q < 0).all()


def test_pinball_is_minimised_at_the_true_quantile():
    y = torch.randn(200_000)
    grid = torch.linspace(-3, 0, 61)
    loss = torch.stack([pinball(g.expand(len(y), 1), y, torch.tensor([0.05])).mean() for g in grid])
    assert grid[loss.argmin()].item() == pytest.approx(-1.645, abs=0.06)


@pytest.mark.parametrize("level", LEVELS)
def test_self_correction_repairs_a_bad_forecast(level):
    """A forecast that is far too optimistic ends up keeping its promise."""
    y = np.random.default_rng(0).standard_t(4, 20_000)
    bad = np.full(len(y), -0.5)
    fixed = self_correct(bad, y, np.ones(len(y)), level)
    assert np.mean(y < bad) > 0.25
    assert np.mean(y < fixed) == pytest.approx(level, abs=0.004)


def test_self_correction_uses_only_the_past():
    y = np.random.default_rng(1).normal(size=300)
    other = y.copy()
    other[200:] = -50
    p, v = np.full(300, -1.6), np.ones(300)
    np.testing.assert_array_equal(self_correct(p, y, v, 0.05)[:201], self_correct(p, other, v, 0.05)[:201])


def test_garch_uses_only_the_past(prices):
    r = prepare(prices)["ret"].to_numpy()
    p = baselines.garch_params(r[:500])
    other = r.copy()
    other[600:] = 9
    np.testing.assert_allclose(baselines.garch(r, p, LEVELS)[:600], baselines.garch(other, p, LEVELS)[:600])


def test_kupiec():
    ok, bad = np.zeros(1000, bool), np.zeros(1000, bool)
    ok[:50], bad[:100] = True, True
    assert metrics.kupiec(ok, 0.05) == pytest.approx(1)
    assert metrics.kupiec(bad, 0.05) < 1e-6
    assert metrics.kupiec(np.zeros(1000, bool), 0.05) < 1e-6


def test_christoffersen_finds_clusters():
    clustered = np.zeros(1000, bool)
    clustered[400:450] = True
    spread = np.random.default_rng(2).random(1000) < 0.05
    assert metrics.christoffersen(clustered) < 1e-6 < metrics.christoffersen(spread)


def test_published_scores_match_the_forecasts():
    """The table in results/ can be recomputed from the saved forecasts."""
    s = pd.read_csv(ROOT / "results" / "scores.csv")
    s = s[s.period == "2005-2018"]
    for market in ("sp500", "nasdaq"):
        df = pd.read_csv(ROOT / "results" / f"forecasts_{market}.csv", index_col=0, parse_dates=True)
        assert df.index.is_unique and df.notna().all().all()
        for m in METHODS:
            for lv in LEVELS:
                row = s[(s.market == market) & (s.method == m) & (s.level == lv)].iloc[0]
                assert (df["actual"] < df[f"{m}_{lv}"]).mean() == pytest.approx(row["rate"], abs=1e-3)


def test_next_day_forecast_and_shock(prices, nets):
    calm = live.next_day(prices, nets)
    shock = live.next_day(live.add_day(prices, -8), nets)
    assert calm[0.01] < calm[0.05] < 0
    assert shock[0.05] < calm[0.05]          # a crash today means more risk tomorrow


def test_bad_files_are_explained():
    with pytest.raises(ValueError, match="Missing columns"):
        live.read_prices(io.StringIO("Date,Close\n2020-01-01,5\n"))
    with pytest.raises(ValueError, match="At least"):
        live.read_prices(io.StringIO("Date,High,Low,Close\n2020-01-01,6,4,5\n"))


def test_app_runs():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not app.exception and len(app.metric) == 4
    app.slider[0].set_value(-8.0).run()
    assert not app.exception

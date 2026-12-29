"""Two standard methods the network has to beat."""
import numpy as np
from arch import arch_model
from scipy.stats import t as student


def historical(ret, rows, levels, window=250):
    """Quantile of the last 250 days: simple and still widely used."""
    return np.array([np.quantile(ret[t - window + 1 : t + 1], levels) for t in rows])


def garch_params(train_ret):
    """GARCH(1,1) with fat-tailed (Student-t) shocks."""
    res = arch_model(train_ret, vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    return res.params.to_dict()


def garch(ret, p, levels):
    """Next-day quantiles for every row, given parameters from the past."""
    eps = ret - p["mu"]
    var = np.empty(len(ret))
    v = eps.var() if len(ret) < 250 else eps[:250].var()
    for t in range(len(ret)):
        v = p["omega"] + p["alpha[1]"] * eps[t] ** 2 + p["beta[1]"] * v
        var[t] = v                       # variance of day t+1, known at t
    nu = p["nu"]
    z = student.ppf(levels, nu) * np.sqrt((nu - 2) / nu)
    return p["mu"] + np.sqrt(var)[:, None] * z[None, :]

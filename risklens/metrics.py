"""Statistical tests used to judge risk forecasts."""
import numpy as np
from scipy.stats import chi2, norm


def pinball(pred, y, level):
    err = y - pred
    return np.maximum(level * err, (level - 1) * err)


def _ll(k, n, p):
    """Log-likelihood of k events in n trials, safe when k is 0 or n."""
    out = 0.0
    if k:
        out += k * np.log(p)
    if n - k:
        out += (n - k) * np.log(1 - p)
    return out


def kupiec(miss, level):
    """p-value: is the number of bad surprises what was promised?"""
    n, k = len(miss), int(miss.sum())
    return float(chi2.sf(2 * (_ll(k, n, k / n) - _ll(k, n, level)), 1))


def christoffersen(miss):
    """p-value: are surprises spread out (good) or do they cluster (bad)?"""
    a, b = miss[:-1].astype(int), miss[1:].astype(int)
    n0, n1 = (a == 0).sum(), (a == 1).sum()
    k0, k1 = b[a == 0].sum(), b[a == 1].sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    pooled = (k0 + k1) / (n0 + n1)
    lr = _ll(k0, n0, k0 / n0) + _ll(k1, n1, k1 / n1) - _ll(k0 + k1, n0 + n1, pooled)
    return float(chi2.sf(max(2 * lr, 0), 1))


def diebold_mariano(loss_a, loss_b, lags=5):
    """Compare two methods. Negative statistic means A is better."""
    d = loss_a - loss_b
    n, c = len(d), d - d.mean()
    var = c @ c / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (c[k:] @ c[:-k]) / n
    stat = d.mean() / np.sqrt(var / n)
    return float(stat), float(2 * norm.sf(abs(stat)))

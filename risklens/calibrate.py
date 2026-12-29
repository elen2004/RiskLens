"""Online self-correction, based on adaptive conformal inference.

Idea: Gibbs & Candes (2021), "Adaptive Conformal Inference Under Distribution
Shift". After a day that was worse than the forecast, become more careful;
after a quiet day, relax a little. The step sizes are chosen so that the two
balance only when the share of bad surprises equals the promised level.
"""
import numpy as np

STEP = 0.05


def self_correct(pred, y, vol, level, step=STEP):
    """Correct quantile forecasts one day at a time, using past errors only.

    pred, y and vol are aligned: pred[t] is made before y[t] is known.
    """
    out = np.empty(len(pred))
    shift = 0.0
    for t in range(len(pred)):
        out[t] = pred[t] - shift * vol[t]
        miss = float(y[t] < out[t])
        shift += step * (miss - level)
    return out

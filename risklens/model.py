"""A small recurrent network that predicts the bad tail of tomorrow's return."""
import numpy as np
import torch
from torch import nn

from .data import FEATURES

LEVELS = (0.01, 0.05)     # 1-in-100 and 1-in-20 bad days


class TailGRU(nn.Module):
    """Reads recent days and outputs loss quantiles in units of volatility.

    The 1% loss is built as the 5% loss plus a positive amount, so the two
    lines can never cross.
    """

    def __init__(self, hidden: int = 16):
        super().__init__()
        self.gru = nn.GRU(FEATURES, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden, 2))
        nn.init.zeros_(self.head[1].weight)
        # Start near the values of a normal distribution (1.65 and 2.33).
        self.head[1].bias.data = torch.tensor([1.44, 0.0])

    def forward(self, x):
        _, h = self.gru(x)
        raw = nn.functional.softplus(self.head(h[-1]))
        q05 = -raw[:, 0]
        q01 = q05 - raw[:, 1]
        return torch.stack([q01, q05], dim=1)


def pinball(pred, y, levels):
    """Quantile loss: minimised exactly when pred is the true quantile."""
    err = y[:, None] - pred
    return torch.maximum(levels * err, (levels - 1) * err)


def fit(X, y, seeds=(0, 1, 2), epochs=60, patience=8):
    """Train an ensemble. The latest 15% of the data decides when to stop."""
    torch.set_num_threads(2)
    levels = torch.tensor(LEVELS)
    X, y = torch.as_tensor(X), torch.as_tensor(y, dtype=torch.float32)
    cut = int(0.85 * len(X))
    models = []
    for seed in seeds:
        torch.manual_seed(seed)
        net = TailGRU()
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
        best, best_state, bad = np.inf, None, 0
        for _ in range(epochs):
            net.train()
            for idx in torch.randperm(cut).split(128):
                opt.zero_grad()
                pinball(net(X[idx]), y[idx], levels).mean().backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                score = pinball(net(X[cut:]), y[cut:], levels).mean().item()
            if score < best - 1e-5:
                best, bad = score, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        net.load_state_dict(best_state)
        models.append(net.eval())
    return models


@torch.no_grad()
def predict(models, X) -> np.ndarray:
    X = torch.as_tensor(X)
    return torch.stack([m(X) for m in models]).mean(0).numpy()


def save(models, path):
    torch.save([m.state_dict() for m in models], path)


def load(path):
    models = []
    for state in torch.load(path, weights_only=True):
        net = TailGRU()
        net.load_state_dict(state)
        models.append(net.eval())
    return models

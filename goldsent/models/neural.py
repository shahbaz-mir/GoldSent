"""LSTM benchmarks and the GoldSent attention-fusion model (PyTorch)."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from goldsent.models.base import FoldData, Model

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - optional dependency
    torch = None
    nn = None


def _require_torch():
    if torch is None:
        raise ImportError("Deep models need PyTorch: pip install 'goldsent[deep]'")


if torch is not None:

    class TemporalAttention(nn.Module):
        """Additive attention over the time steps of one sequence encoder."""

        def __init__(self, hidden: int):
            super().__init__()
            self.proj = nn.Linear(hidden, hidden)
            self.score = nn.Linear(hidden, 1, bias=False)

        def forward(self, h):                      # h: (B, T, H)
            w = torch.softmax(self.score(torch.tanh(self.proj(h))).squeeze(-1), dim=1)
            return (w.unsqueeze(-1) * h).sum(1), w  # (B, H), (B, T)

    class LSTMNet(nn.Module):
        """All inputs concatenated into one LSTM; last hidden state -> logit."""

        def __init__(self, n_features: int, hidden: int, dropout: float):
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1]).squeeze(-1), None

    class LSTMAttentionNet(nn.Module):
        """Single LSTM with temporal attention (used for the single-market benchmark)."""

        def __init__(self, n_features: int, hidden: int, dropout: float):
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
            self.attn = TemporalAttention(hidden)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

        def forward(self, x):
            out, _ = self.lstm(x)
            ctx, _ = self.attn(out)
            return self.head(out[:, -1] + ctx).squeeze(-1), None

    class GoldSentNet(nn.Module):
        """GoldSent: one LSTM encoder per feature group, fused by attention across groups.

        Each group (prices, macro, COT, news, ...) is projected to ``group_dim``
        and encoded by its own LSTM with temporal attention. A second attention
        layer scores the group summaries and gates each one by its weight before
        the output head, so the weight each source receives can differ from day
        to day and can be read back as an explanation of the forecast.
        """

        def __init__(self, group_sizes: list[int], group_dim: int, hidden: int, dropout: float):
            super().__init__()
            self.proj = nn.ModuleList([nn.Linear(k, group_dim) for k in group_sizes])
            self.enc = nn.ModuleList([nn.LSTM(group_dim, hidden, batch_first=True) for _ in group_sizes])
            self.tattn = nn.ModuleList([TemporalAttention(hidden) for _ in group_sizes])
            self.group_embed = nn.Parameter(torch.zeros(len(group_sizes), hidden))
            self.fuse_proj = nn.Linear(hidden, hidden)
            self.fuse_score = nn.Linear(hidden, 1, bias=False)
            self.n_groups = len(group_sizes)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * len(group_sizes), hidden),
                                      nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
            self.slices: list[torch.Tensor] = []

        def set_slices(self, slices: list[np.ndarray]):
            self.slices = [torch.as_tensor(s, dtype=torch.long) for s in slices]

        def forward(self, x):                      # x: (B, T, F)
            summaries = []
            for g, idx in enumerate(self.slices):
                z = self.proj[g](x[:, :, idx])
                out, _ = self.enc[g](z)
                ctx, _ = self.tattn[g](out)
                summaries.append(out[:, -1] + ctx)  # latest state plus attended history
            s = torch.stack(summaries, 1) + self.group_embed       # (B, G, H)
            alpha = torch.softmax(self.fuse_score(torch.tanh(self.fuse_proj(s))).squeeze(-1), dim=1)
            # Attention gates each group's summary; scaling by G keeps the gated inputs
            # at unit scale when the weights are uniform, so no source is diluted at the start.
            gated = alpha.unsqueeze(-1) * s * self.n_groups
            return self.head(gated.flatten(1)).squeeze(-1), alpha


class NeuralModel(Model):
    """Trains one of the networks above with early stopping on the validation block."""

    def __init__(self, arch: str, hidden_size: int = 32, group_dim: int = 16, dropout: float = 0.2,
                 lr: float = 1e-3, weight_decay: float = 1e-4, batch_size: int = 64,
                 max_epochs: int = 60, patience: int = 8, min_epochs: int = 10, seed: int = 7, device: str | None = None, **_):
        _require_torch()
        self.arch = arch
        self.name = arch
        self.hp = dict(hidden=hidden_size, group_dim=group_dim, dropout=dropout)
        self.lr, self.wd, self.bs = lr, weight_decay, batch_size
        self.max_epochs, self.patience, self.seed = max_epochs, patience, seed
        self.min_epochs = min(min_epochs, max_epochs)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _build(self, d: FoldData):
        n = d.X.shape[1]
        if self.arch == "lstm":
            return LSTMNet(n, self.hp["hidden"], self.hp["dropout"])
        if self.arch == "lstm_attention":
            return LSTMAttentionNet(n, self.hp["hidden"], self.hp["dropout"])
        if self.arch == "goldsent":
            net = GoldSentNet([len(s) for _, s in d.group_slices], self.hp["group_dim"],
                              self.hp["hidden"], self.hp["dropout"])
            net.set_slices([s for _, s in d.group_slices])
            return net
        raise ValueError(f"Unknown architecture {self.arch}")

    def _tensor(self, a):
        return torch.as_tensor(a, dtype=torch.float32, device=self.device)

    def fit(self, d: FoldData) -> "NeuralModel":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.net = self._build(d).to(self.device)
        if isinstance(self.net, GoldSentNet):
            self.net.slices = [s.to(self.device) for s in self.net.slices]
        ytr = d.y[d.train]
        pos = max(ytr.mean(), 1e-3)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, device=self.device))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        Xva, yva = self._tensor(d.sequences(d.val)), self._tensor(d.y[d.val])

        best_state, best_loss, bad = None, np.inf, 0
        for epoch in range(self.max_epochs):
            self.net.train()
            order = rng.permutation(d.train)
            for i in range(0, len(order), self.bs):
                rows = order[i:i + self.bs]
                xb, yb = self._tensor(d.sequences(rows)), self._tensor(d.y[rows])
                opt.zero_grad()
                logit, _ = self.net(xb)
                loss = loss_fn(logit, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            # Skip early stopping during warm-up: a near-constant model often has the
            # lowest validation loss in the first epochs.
            if len(d.val) == 0 or epoch + 1 < self.min_epochs:
                continue
            self.net.eval()
            with torch.no_grad():
                vl = loss_fn(self.net(Xva)[0], yva).item()
            if vl < best_loss - 1e-4:
                best_loss, best_state, bad = vl, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def _forward(self, d: FoldData, rows: np.ndarray):
        self.net.eval()
        probs, extras = [], []
        with torch.no_grad():
            for i in range(0, len(rows), 1024):
                logit, extra = self.net(self._tensor(d.sequences(rows[i:i + 1024])))
                probs.append(torch.sigmoid(logit).cpu().numpy())
                if extra is not None:
                    extras.append(extra.cpu().numpy())
        return np.concatenate(probs), (np.concatenate(extras) if extras else None)

    def predict_proba(self, d: FoldData, rows: np.ndarray) -> np.ndarray:
        return self._forward(d, rows)[0]

    def explain(self, d: FoldData, rows: np.ndarray) -> pd.DataFrame | None:
        """Per-day attention weight given to each feature group (GoldSent only)."""
        _, alpha = self._forward(d, rows)
        if alpha is None:
            return None
        return pd.DataFrame(alpha, columns=[g for g, _ in d.group_slices])

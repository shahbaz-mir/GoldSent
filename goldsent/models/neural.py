"""LSTM benchmarks and the GoldSent attention-fusion model (PyTorch)."""
from __future__ import annotations

import copy
import math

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

        ``group_dropout`` hides whole groups at random during training (their
        attention weight is set to zero), so the model cannot lean on a single
        source and noisy groups are easier to ignore.

        The fused representation is the attention-weighted *sum* of the group
        summaries, read by one shared head. (An earlier version concatenated
        the gated summaries; the head could then re-weight groups on its own,
        so the attention weights got almost no gradient and stayed near
        uniform.) A learnable temperature lets the weights sharpen, and
        ``entropy_weight`` adds a small penalty on attention entropy during
        training to favour a few sources per day.
        """

        def __init__(self, group_sizes: list[int], group_dim: int, hidden: int, dropout: float,
                     group_dropout: float = 0.0, entropy_weight: float = 0.0):
            super().__init__()
            self.group_dropout = group_dropout
            self.entropy_weight = entropy_weight
            self.log_temp = nn.Parameter(torch.zeros(()))
            self.last_entropy = None
            self.proj = nn.ModuleList([nn.Linear(k, group_dim) for k in group_sizes])
            self.enc = nn.ModuleList([nn.LSTM(group_dim, hidden, batch_first=True) for _ in group_sizes])
            self.tattn = nn.ModuleList([TemporalAttention(hidden) for _ in group_sizes])
            self.group_embed = nn.Parameter(torch.zeros(len(group_sizes), hidden))
            self.fuse_proj = nn.Linear(hidden, hidden)
            self.fuse_score = nn.Linear(hidden, 1, bias=False)
            self.n_groups = len(group_sizes)
            self.norm = nn.LayerNorm(hidden)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, hidden),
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
            s = self.norm(torch.stack(summaries, 1)) + self.group_embed   # (B, G, H), groups on one scale
            scores = self.fuse_score(torch.tanh(self.fuse_proj(s))).squeeze(-1) / self.log_temp.exp()
            if self.training and self.group_dropout > 0 and self.n_groups > 1:
                keep = torch.rand_like(scores) >= self.group_dropout
                keep[keep.sum(1) == 0, 0] = True                     # always keep at least one group
                scores = scores.masked_fill(~keep, float("-inf"))
            alpha = torch.softmax(scores, dim=1)
            ent = -(alpha * torch.log(alpha.clamp_min(1e-9))).sum(1).mean()
            self.last_entropy = ent / math.log(max(self.n_groups, 2))   # 1 = uniform, 0 = one group
            fused = (alpha.unsqueeze(-1) * s).sum(1)
            return self.head(fused).squeeze(-1), alpha


class NeuralModel(Model):
    """Trains one of the networks above with early stopping on the validation block.

    Financial direction data is mostly noise, so three things guard against
    overfitting: (1) optional selection among a few candidate settings
    (``search``) by validation Brier score, (2) averaging ``n_seeds`` networks
    trained from different seeds, and (3) early stopping on validation loss.
    Nothing is ever fitted on the test block.
    """

    def __init__(self, arch: str, hidden_size: int = 16, group_dim: int = 8, dropout: float = 0.3,
                 group_dropout: float = 0.15, entropy_weight: float = 0.01, lr: float = 1e-3, weight_decay: float = 1e-3,
                 batch_size: int = 64, max_epochs: int = 60, patience: int = 6, min_epochs: int = 3,
                 n_seeds: int = 3, search: list[dict] | None = None, seed: int = 7,
                 device: str | None = None, **_):
        _require_torch()
        self.arch = arch
        self.name = arch
        self.base = dict(hidden_size=hidden_size, group_dim=group_dim, dropout=dropout,
                         group_dropout=group_dropout, entropy_weight=entropy_weight, lr=lr,
                         weight_decay=weight_decay)
        self.bs, self.max_epochs, self.patience, self.seed = batch_size, max_epochs, patience, seed
        self.min_epochs = min(min_epochs, max_epochs)
        self.n_seeds = max(1, n_seeds)
        self.search = search or []
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ---- building and training one network
    def _build(self, d: FoldData, hp: dict):
        n = d.X.shape[1]
        if self.arch == "lstm":
            return LSTMNet(n, hp["hidden_size"], hp["dropout"])
        if self.arch == "lstm_attention":
            return LSTMAttentionNet(n, hp["hidden_size"], hp["dropout"])
        if self.arch == "goldsent":
            net = GoldSentNet([len(s) for _, s in d.group_slices], hp["group_dim"], hp["hidden_size"],
                              hp["dropout"], hp["group_dropout"], hp.get("entropy_weight", 0.0))
            net.set_slices([s for _, s in d.group_slices])
            return net
        raise ValueError(f"Unknown architecture {self.arch}")

    def _tensor(self, a):
        return torch.as_tensor(a, dtype=torch.float32, device=self.device)

    def _train_one(self, d: FoldData, hp: dict, seed: int):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = self._build(d, hp).to(self.device)
        if isinstance(net, GoldSentNet):
            net.slices = [s.to(self.device) for s in net.slices]
        ytr = d.y[d.train]
        pos = float(np.clip(ytr.mean(), 1e-3, 1 - 1e-3))
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, device=self.device))
        opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        Xva, yva = self._tensor(d.sequences(d.val)), self._tensor(d.y[d.val])

        best_state, best_loss, bad = None, np.inf, 0
        for epoch in range(self.max_epochs):
            net.train()
            order = rng.permutation(d.train)
            for i in range(0, len(order), self.bs):
                rows = order[i:i + self.bs]
                opt.zero_grad()
                logit, _ = net(self._tensor(d.sequences(rows)))
                loss = loss_fn(logit, self._tensor(d.y[rows]))
                if getattr(net, "entropy_weight", 0) and net.last_entropy is not None:
                    loss = loss + net.entropy_weight * net.last_entropy
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            if len(d.val) == 0 or epoch + 1 < self.min_epochs:
                continue
            net.eval()
            with torch.no_grad():
                vl = loss_fn(net(Xva)[0], yva).item()
            if vl < best_loss - 1e-4:
                best_loss, best_state, bad = vl, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        return net

    def _run(self, net, d: FoldData, rows: np.ndarray):
        probs, extras = [], []
        with torch.no_grad():
            for i in range(0, len(rows), 1024):
                logit, extra = net(self._tensor(d.sequences(rows[i:i + 1024])))
                probs.append(torch.sigmoid(logit).cpu().numpy())
                if extra is not None:
                    extras.append(extra.cpu().numpy())
        return np.concatenate(probs), (np.concatenate(extras) if extras else None)

    # ---- public API
    def fit(self, d: FoldData) -> "NeuralModel":
        candidates = [{**self.base, **c} for c in self.search] or [self.base]
        self.chosen = candidates[0]
        if len(candidates) > 1 and len(d.val):
            scores = []
            for hp in candidates:
                p, _ = self._run(self._train_one(d, hp, self.seed), d, d.val)
                scores.append(float(np.mean((p - d.y[d.val]) ** 2)))
            self.chosen = candidates[int(np.argmin(scores))]
            self.search_scores = scores
        self.nets = [self._train_one(d, self.chosen, self.seed + k) for k in range(self.n_seeds)]
        return self

    def _forward(self, d: FoldData, rows: np.ndarray):
        outs = [self._run(net, d, rows) for net in self.nets]
        prob = np.mean([o[0] for o in outs], axis=0)
        extra = np.mean([o[1] for o in outs], axis=0) if outs[0][1] is not None else None
        return prob, extra

    def predict_proba(self, d: FoldData, rows: np.ndarray) -> np.ndarray:
        return self._forward(d, rows)[0]

    # ---- freezing for the forward test
    def __getstate__(self):
        """Pickle the trained weights, not the network objects (their classes are defined inside an if)."""
        state = self.__dict__.copy()
        if "nets" in state:
            state["nets"] = [{k: v.detach().cpu() for k, v in n.state_dict().items()} for n in self.nets]
            state["_frozen"] = True
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def restore(self, d: FoldData) -> "NeuralModel":
        """Rebuild the networks from pickled weights; ``d`` must have the training columns."""
        if getattr(self, "_frozen", False):
            _require_torch()
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            nets = []
            for sd in self.nets:
                net = self._build(d, self.chosen)
                net.load_state_dict(sd)
                net.to(self.device).eval()
                if isinstance(net, GoldSentNet):
                    net.slices = [s.to(self.device) for s in net.slices]
                nets.append(net)
            self.nets, self._frozen = nets, False
        return self

    def explain(self, d: FoldData, rows: np.ndarray) -> pd.DataFrame | None:
        """Per-day attention weight given to each feature group (GoldSent only), averaged over seeds."""
        _, alpha = self._forward(d, rows)
        if alpha is None:
            return None
        return pd.DataFrame(alpha, columns=[g for g, _ in d.group_slices])

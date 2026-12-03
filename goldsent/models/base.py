"""Shared data preparation for one walk-forward fold."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class FoldData:
    X: np.ndarray                 # (rows, features), scaled with statistics from the training rows only
    y: np.ndarray                 # (rows,), nan where the label is unknown
    train: np.ndarray             # row positions with a label and a full look-back window
    val: np.ndarray
    test: np.ndarray
    columns: list[str]
    group_slices: list[tuple[str, np.ndarray]]  # feature group -> column positions in X
    seq_len: int
    past_return: np.ndarray       # unscaled past h-day return of the target market (for the naive model)
    scaler: StandardScaler | None = None  # fitted on the training rows; reused by the forward test

    def sequences(self, rows: np.ndarray) -> np.ndarray:
        """(len(rows), seq_len, features) windows ending at each row."""
        offsets = np.arange(-self.seq_len + 1, 1)
        return self.X[rows[:, None] + offsets[None, :]]


def prepare_fold(X: pd.DataFrame, y: pd.Series, groups: dict[str, list[str]], selected_groups: list[str],
                 train: np.ndarray, val: np.ndarray, test: np.ndarray, seq_len: int,
                 past_return: pd.Series, scaler: StandardScaler | None = None) -> FoldData:
    """Scale with ``scaler`` if given (a frozen model), else fit one on the training rows."""
    cols = [c for g in selected_groups for c in groups[g]]
    raw = X[cols].to_numpy(dtype=float)
    scaler = scaler if scaler is not None else StandardScaler().fit(raw[train])
    scaled = np.clip(scaler.transform(raw), -10, 10)
    scaled = np.nan_to_num(scaled)
    yv = y.to_numpy(dtype=float)

    def valid(ix):
        ix = ix[ix >= seq_len - 1]
        return ix[~np.isnan(yv[ix])]

    slices, start = [], 0
    for g in selected_groups:
        k = len(groups[g])
        slices.append((g, np.arange(start, start + k)))
        start += k
    return FoldData(X=scaled, y=yv, train=valid(train), val=valid(val), test=valid(test),
                    columns=cols, group_slices=slices, seq_len=seq_len,
                    past_return=past_return.to_numpy(dtype=float), scaler=scaler)


class Model:
    """Interface for all benchmark models."""
    name = "model"

    def fit(self, d: FoldData) -> "Model":
        raise NotImplementedError

    def predict_proba(self, d: FoldData, rows: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def explain(self, d: FoldData, rows: np.ndarray) -> pd.DataFrame | None:
        return None

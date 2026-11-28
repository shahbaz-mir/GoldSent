"""Expanding-window walk-forward splits (Section V-B).

Each fold trains on everything up to a cut-off date, tunes on the following
``val_months`` and tests on the ``test_months`` after that; the cut-off then
moves forward by ``step_months``. ``h`` rows are purged at the end of the
training and validation blocks so that overlapping h-day labels cannot leak
into the next block.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Fold:
    k: int
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    cutoff: pd.Timestamp

    def describe(self, dates: pd.DatetimeIndex) -> str:
        def span(ix):
            return f"{dates[ix[0]].date()}..{dates[ix[-1]].date()} ({len(ix)})"
        return f"fold {self.k}: train {span(self.train)} | val {span(self.val)} | test {span(self.test)}"


def walk_forward_splits(dates: pd.DatetimeIndex, horizon: int, initial_train_years: float = 4,
                        val_months: int = 6, test_months: int = 3, step_months: int = 3,
                        min_rows: int = 20) -> list[Fold]:
    dates = pd.DatetimeIndex(dates)
    pos = np.arange(len(dates))
    cutoff = dates[0] + pd.DateOffset(months=int(round(initial_train_years * 12)))
    folds = []
    while True:
        val_end = cutoff + pd.DateOffset(months=val_months)
        test_end = val_end + pd.DateOffset(months=test_months)
        train = pos[dates <= cutoff]
        val = pos[(dates > cutoff) & (dates <= val_end)]
        test = pos[(dates > val_end) & (dates <= test_end)]
        # Purge: drop the last h rows of train and val, whose labels overlap the next block.
        train = train[:-horizon] if horizon else train
        val = val[:-horizon] if horizon else val
        if len(test) < min_rows or len(val) < min_rows:
            break
        folds.append(Fold(len(folds), train, val, test, cutoff))
        cutoff = cutoff + pd.DateOffset(months=step_months)
        if test_end >= dates[-1]:
            break
    if not folds:
        raise ValueError("Not enough data for a single walk-forward fold; reduce initial_train_years")
    return folds

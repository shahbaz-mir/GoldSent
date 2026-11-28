"""Naive and gradient-boosting benchmarks."""
from __future__ import annotations

import itertools

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score

from goldsent.models.base import FoldData, Model


class NaivePrevious(Model):
    """Predict that the next h-day move has the same sign as the last h-day move."""
    name = "naive_prev"

    def fit(self, d: FoldData) -> "NaivePrevious":
        return self

    def predict_proba(self, d: FoldData, rows: np.ndarray) -> np.ndarray:
        return (np.nan_to_num(d.past_return[rows]) > 0).astype(float)


class NaiveMajority(Model):
    """Predict the training-period share of up moves for every day."""
    name = "naive_majority"

    def fit(self, d: FoldData) -> "NaiveMajority":
        self.p = float(np.mean(d.y[d.train]))
        return self

    def predict_proba(self, d: FoldData, rows: np.ndarray) -> np.ndarray:
        return np.full(len(rows), self.p)


class TreeModel(Model):
    """Gradient boosting on the latest feature vector, tuned on the validation block."""
    name = "tree"

    def __init__(self, max_iter: int = 300, learning_rates=(0.03, 0.1), max_depths=(2, 3, 4), seed: int = 7):
        self.max_iter = max_iter
        self.grid = list(itertools.product(learning_rates, max_depths))
        self.seed = seed

    def _make(self, lr, depth):
        return HistGradientBoostingClassifier(
            max_iter=self.max_iter, learning_rate=lr, max_depth=depth, l2_regularization=1.0,
            class_weight="balanced", random_state=self.seed)

    def fit(self, d: FoldData) -> "TreeModel":
        Xtr, ytr = d.X[d.train], d.y[d.train].astype(int)
        best, best_score = None, -np.inf
        for lr, depth in self.grid:
            m = self._make(lr, depth).fit(Xtr, ytr)
            if len(d.val) and len(set(d.y[d.val])) > 1:
                score = balanced_accuracy_score(d.y[d.val].astype(int), m.predict(d.X[d.val]))
            else:
                score = 0.0
            if score > best_score:
                best, best_score = m, score
        self.model = best
        return self

    def predict_proba(self, d: FoldData, rows: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(d.X[rows])[:, 1]

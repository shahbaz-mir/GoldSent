"""Naive and gradient-boosting benchmarks."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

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
    """Gradient boosting on the latest feature vector.

    Depth and the number of boosting rounds are chosen on the validation block
    by Brier score (rounds via staged predictions), with large leaves and L2
    regularisation, because the signal is weak and unregularised trees overfit.
    """
    name = "tree"

    def __init__(self, max_iter: int = 300, learning_rate: float = 0.03, max_depths=(2, 3),
                 min_samples_leaf: int = 50, seed: int = 7):
        self.max_iter, self.lr, self.depths = max_iter, learning_rate, max_depths
        self.min_leaf, self.seed = min_samples_leaf, seed

    def _make(self, depth, n_iter):
        return HistGradientBoostingClassifier(
            max_iter=n_iter, learning_rate=self.lr, max_depth=depth, min_samples_leaf=self.min_leaf,
            l2_regularization=1.0, class_weight="balanced", early_stopping=False, random_state=self.seed)

    def fit(self, d: FoldData) -> "TreeModel":
        Xtr, ytr = d.X[d.train], d.y[d.train].astype(int)
        best = (np.inf, self.depths[0], self.max_iter)
        if len(d.val):
            yv = d.y[d.val]
            for depth in self.depths:
                m = self._make(depth, self.max_iter).fit(Xtr, ytr)
                for k, p in enumerate(m.staged_predict_proba(d.X[d.val]), start=1):
                    score = float(np.mean((p[:, 1] - yv) ** 2))
                    if score < best[0]:
                        best = (score, depth, k)
        self.depth, self.n_iter = best[1], best[2]
        self.model = self._make(self.depth, self.n_iter).fit(Xtr, ytr)
        return self

    def predict_proba(self, d: FoldData, rows: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(d.X[rows])[:, 1]

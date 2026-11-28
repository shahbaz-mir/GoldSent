"""Classification metrics and forecast-comparison tests (Section V-C)."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef


def classification_metrics(y: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict:
    y = np.asarray(y, dtype=int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    if len(y) == 0:
        return {"n": 0}
    out = {
        "n": int(len(y)),
        "up_share": float(y.mean()),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if len(set(y)) > 1 else float("nan"),
        "mcc": float(matthews_corrcoef(y, pred)) if len(set(y)) > 1 else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(np.mean((prob - y) ** 2)),
    }
    pt = pesaran_timmermann(y, pred)
    out["pt_stat"], out["pt_pvalue"] = pt
    return out


def pesaran_timmermann(y: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    """Pesaran-Timmermann (1992) test of directional accuracy.

    H0: predictions and outcomes are independent. Returns (statistic, one-sided p-value).
    Undefined (nan) when the predictions or outcomes are constant.
    """
    y = np.asarray(y, dtype=float)
    z = np.asarray(pred, dtype=float)
    n = len(y)
    if n < 2:
        return float("nan"), float("nan")
    p_hat = np.mean(y == z)
    py, pz = y.mean(), z.mean()
    p_star = py * pz + (1 - py) * (1 - pz)
    var_p = p_star * (1 - p_star) / n
    var_pstar = ((2 * py - 1) ** 2 * pz * (1 - pz) / n
                 + (2 * pz - 1) ** 2 * py * (1 - py) / n
                 + 4 * py * pz * (1 - py) * (1 - pz) / n ** 2)
    denom = var_p - var_pstar
    if denom <= 0:
        return float("nan"), float("nan")
    s = (p_hat - p_star) / math.sqrt(denom)
    return float(s), float(1 - stats.norm.cdf(s))


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, horizon: int = 1) -> tuple[float, float]:
    """Diebold-Mariano (1995) test with the Harvey-Leybourne-Newbold small-sample correction.

    ``d = loss_a - loss_b``; a negative statistic means model A has lower loss.
    The long-run variance uses autocovariances up to lag h-1. Returns
    (statistic, two-sided p-value from a t distribution with n-1 df).
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 10:
        return float("nan"), float("nan")
    d_bar = d.mean()
    dc = d - d_bar
    lrv = np.dot(dc, dc) / n
    for k in range(1, horizon):
        lrv += 2 * np.dot(dc[k:], dc[:-k]) / n
    if lrv <= 0:
        return float("nan"), float("nan")
    dm = d_bar / math.sqrt(lrv / n)
    hln = math.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    stat = dm * hln
    p = 2 * (1 - stats.t.cdf(abs(stat), df=n - 1))
    return float(stat), float(p)

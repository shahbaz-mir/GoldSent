"""Classification metrics and forecast-comparison tests (Section V-C)."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef


def classification_metrics(y: np.ndarray, prob: np.ndarray, threshold: float = 0.5, horizon: int = 1) -> dict:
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
    out["pt_hac_stat"], out["pt_hac_pvalue"] = directional_test_hac(y, pred, horizon)
    return out


def directional_test_hac(y: np.ndarray, pred: np.ndarray, horizon: int = 1) -> tuple[float, float]:
    """Directional accuracy test that stays valid when h-day labels overlap.

    Regresses the realised up indicator on the predicted up indicator and tests
    the slope with a Newey-West (Bartlett) standard error using ``horizon - 1``
    lags (heteroskedasticity-robust only for h = 1). Under independence the slope
    is zero; it is the regression form of the Pesaran-Timmermann test, whose
    plain version treats overlapping 3- and 7-day labels as independent and so
    overstates significance. Returns (t statistic, one-sided p-value).
    """
    y = np.asarray(y, dtype=float)
    z = np.asarray(pred, dtype=float)
    n = len(y)
    if n < 10 or z.std() == 0 or y.std() == 0:
        return float("nan"), float("nan")
    zc = z - z.mean()
    beta = np.dot(zc, y - y.mean()) / np.dot(zc, zc)
    u = (y - y.mean()) - beta * zc
    g = zc * u
    s = np.dot(g, g)
    for k in range(1, max(int(horizon), 1)):
        s += 2 * (1 - k / horizon) * np.dot(g[k:], g[:-k])
    if s <= 0:
        return float("nan"), float("nan")
    se = math.sqrt(s) / np.dot(zc, zc)
    t = beta / se
    return float(t), float(1 - stats.norm.cdf(t))


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (nan entries are ignored and stay nan)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.where(~np.isnan(p))[0]
    if len(ok) == 0:
        return out
    order = ok[np.argsort(p[ok])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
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

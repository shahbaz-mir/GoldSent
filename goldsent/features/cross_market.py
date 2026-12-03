"""Cross-market features linking MCX (INR per 10 g) and XAUUSD (USD per troy ounce)."""
from __future__ import annotations

import numpy as np
import pandas as pd

GRAMS_PER_TROY_OUNCE = 31.1035


def mcx_in_usd_per_oz(mcx_inr_per_10g: pd.Series, usdinr: pd.Series) -> pd.Series:
    return mcx_inr_per_10g / 10.0 * GRAMS_PER_TROY_OUNCE / usdinr


def implied_premium(mcx_inr_per_10g: pd.Series, usdinr: pd.Series, xauusd: pd.Series) -> pd.Series:
    """Eq. 1: MCX price converted to USD/oz, divided by XAUUSD, minus one.

    The level mostly reflects import duty and local costs; its daily change is
    the signal of interest.
    """
    return mcx_in_usd_per_oz(mcx_inr_per_10g, usdinr) / xauusd - 1.0


def log_return(s: pd.Series, periods: int = 1) -> pd.Series:
    return np.log(s).diff(periods)


def import_parity_gap(premium: pd.Series, duty_rate_pct: pd.Series) -> pd.Series:
    """MCX price relative to the landed cost of imported gold (world price x FX x (1 + duty)).

    ``premium`` is :func:`implied_premium`. Dividing out the duty removes the step
    changes when the duty is revised, so what is left is the local premium or
    discount: positive when Indian buyers pay above import parity (strong local
    demand), negative when dealers have to offer discounts (weak demand).
    """
    return (1.0 + premium) / (1.0 + duty_rate_pct / 100.0) - 1.0

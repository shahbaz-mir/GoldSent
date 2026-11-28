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

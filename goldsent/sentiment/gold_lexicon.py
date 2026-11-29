"""Gold-specific reading of headlines.

FinBERT scores the tone of a whole headline, which is not the same as what it
says about gold: "Gold slips as stocks rally" reads as positive to a general
finance model but is bearish for gold. Two simple, transparent signals help:

* **relevance**: 1.0 if a gold term appears in the first few words (the story
  is about gold), 0.5 if it appears later, 0 if not at all;
* **direction**: +1 / -1 when a gold term is followed within a few words by an
  up or down verb ("gold rises", "bullion slumps"), else 0.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

GOLD = re.compile(r"\b(?:gold|bullion|xau(?:usd)?|yellow metal|precious metals?)\b")
UP = {"rise", "rises", "rising", "rose", "gain", "gains", "gained", "rally", "rallies", "rallied", "jump",
      "jumps", "jumped", "surge", "surges", "surged", "climb", "climbs", "climbed", "soar", "soars", "soared",
      "up", "higher", "record", "high", "highs", "advance", "advances", "advanced", "rebound", "rebounds",
      "rebounded", "firm", "firms", "firmer", "spike", "spikes", "spiked", "shine", "shines", "glitters",
      "extends", "hits", "tops", "strengthens", "boost", "boosted"}
DOWN = {"fall", "falls", "fell", "falling", "drop", "drops", "dropped", "slip", "slips", "slipped", "decline",
        "declines", "declined", "slump", "slumps", "slumped", "plunge", "plunges", "plunged", "tumble",
        "tumbles", "tumbled", "lower", "low", "lows", "down", "ease", "eases", "eased", "retreat",
        "retreats", "retreated", "sink", "sinks", "sank", "slide", "slides", "slid", "crash", "crashes",
        "weak", "weaker", "weakens", "dip", "dips", "dipped", "lose", "loses", "lost", "loss", "losses",
        "dull", "dulls", "pressure", "slides", "falters", "sheds"}
WINDOW = 6       # words after the gold term searched for a direction verb
LEAD = 4         # gold term within the first LEAD words -> story is about gold

_WORD = re.compile(r"[a-z]+")


def relevance_and_direction(text: str) -> tuple[float, int]:
    t = str(text).lower()
    m = GOLD.search(t)
    if not m:
        return 0.0, 0
    before = len(_WORD.findall(t[:m.start()]))
    relevance = 1.0 if before < LEAD else 0.5
    for w in _WORD.findall(t[m.end():])[:WINDOW]:
        if w in UP:
            return relevance, 1
        if w in DOWN:
            return relevance, -1
    return relevance, 0


def add_gold_columns(df: pd.DataFrame) -> pd.DataFrame:
    rd = [relevance_and_direction(t) for t in df["text"]]
    out = df.copy()
    out["relevance"] = np.array([r for r, _ in rd], dtype=float)
    out["direction"] = np.array([d for _, d in rd], dtype=float)
    return out

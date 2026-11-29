"""Transformer sentiment scoring and daily aggregation before the MCX close.

News is scored with FinBERT (ProsusAI/finbert) and Reddit with a social-media
RoBERTa (cardiffnlp/twitter-roberta-base-sentiment-latest). Each text gets
``score = P(positive) - P(negative)`` in [-1, 1].
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

Scorer = Callable[[list[str]], np.ndarray]


class TransformerScorer:
    def __init__(self, model_name: str, batch_size: int = 32, device: str | None = None, max_length: int = 256):
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("Sentiment scoring needs: pip install 'goldsent[nlp]'") from e
        self.torch = torch
        if device is None:
            mps = getattr(torch.backends, "mps", None)
            device = "cuda" if torch.cuda.is_available() else "mps" if mps and mps.is_available() else "cpu"
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        labels = {i: l.lower() for i, l in self.model.config.id2label.items()}
        self.pos = next(i for i, l in labels.items() if l.startswith("pos"))
        self.neg = next(i for i, l in labels.items() if l.startswith("neg"))
        self.batch_size, self.max_length = batch_size, max_length

    def __call__(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tok(texts[i:i + self.batch_size], padding=True, truncation=True,
                           max_length=self.max_length, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                p = self.torch.softmax(self.model(**enc).logits, dim=-1).cpu().numpy()
            out.append(p[:, self.pos] - p[:, self.neg])
        return np.concatenate(out) if out else np.array([])


def _load_cache(cache_path: Path | None) -> dict:
    if cache_path is None:
        return {}
    frames = []
    if cache_path.exists():
        frames.append(pd.read_parquet(cache_path))
    parts = cache_path.with_name(cache_path.stem + "_parts")
    if parts.is_dir():
        frames += [pd.read_parquet(f) for f in sorted(parts.glob("*.parquet"))]
    if not frames:
        return {}
    cache = pd.concat(frames, ignore_index=True)
    return dict(zip(cache["id"], cache["score"]))


def score_texts(df: pd.DataFrame, scorer: Scorer, cache_path: str | Path | None = None,
                chunk_size: int = 2000) -> pd.DataFrame:
    """Add a ``score`` column, caching scores by text id.

    Scores are saved every ``chunk_size`` texts, so an interrupted run resumes
    where it stopped instead of starting again. When scoring finishes, the
    chunk files are merged into ``cache_path``.
    """
    cache_path = Path(cache_path) if cache_path else None
    known = _load_cache(cache_path)
    todo = df[~df["id"].isin(known)].drop_duplicates("id")
    if len(todo):
        log.info("Scoring %d new texts (%d already cached)", len(todo), len(df) - len(todo))
        parts = cache_path.with_name(cache_path.stem + "_parts") if cache_path else None
        if parts:
            parts.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(todo), chunk_size):
            chunk = todo.iloc[i:i + chunk_size]
            new = scorer(chunk["text"].tolist())
            known.update(zip(chunk["id"], new))
            if parts:
                pd.DataFrame({"id": chunk["id"].to_numpy(), "score": new}).to_parquet(
                    parts / f"part-{pd.Timestamp.now():%Y%m%d%H%M%S%f}.parquet")
            log.info("Scored %d / %d", min(i + chunk_size, len(todo)), len(todo))
        if cache_path:
            pd.DataFrame({"id": list(known), "score": list(known.values())}).to_parquet(cache_path)
            for f in parts.glob("*.parquet"):
                f.unlink()
            parts.rmdir()
    out = df.copy()
    out["score"] = out["id"].map(known).astype(float)
    return out


def assign_trading_day(timestamps: pd.Series, trading_index: pd.DatetimeIndex,
                       tz: str = "Asia/Kolkata", close_time: str = "23:30") -> pd.Series:
    """Map each timestamp to the first trading day whose MCX close comes after it.

    A text published before the close on day t counts for t; anything later (or
    on a holiday) counts for the next trading day. Texts after the last trading
    day in the index map to NaT.
    """
    local = pd.to_datetime(timestamps, utc=True).dt.tz_convert(tz)
    hh, mm = (int(x) for x in close_time.split(":"))
    minutes = local.dt.hour * 60 + local.dt.minute
    day = local.dt.tz_localize(None).dt.normalize()
    day = day.where(minutes < hh * 60 + mm, day + pd.Timedelta(days=1))
    pos = trading_index.searchsorted(day.to_numpy(), side="left")
    valid = pos < len(trading_index)
    result = pd.Series(pd.NaT, index=timestamps.index, dtype="datetime64[ns]")
    result[valid] = trading_index[pos[valid]]
    return result


def daily_sentiment(scored: pd.DataFrame, trading_index: pd.DatetimeIndex,
                    tz: str = "Asia/Kolkata", close_time: str = "23:30") -> pd.DataFrame:
    """Daily sentiment per trading day.

    Columns: ``score`` (mean model score, NaN on days without texts), ``count``,
    ``score_std`` (disagreement between texts), ``gold_score`` (model score
    weighted by gold relevance), ``gold_dir`` (mean gold direction from the
    headline wording, see :mod:`goldsent.sentiment.gold_lexicon`) and
    ``gold_count`` (texts whose lead is about gold).
    """
    from goldsent.sentiment.gold_lexicon import add_gold_columns

    day = assign_trading_day(scored["timestamp"], trading_index, tz, close_time)
    d = add_gold_columns(scored.assign(day=day).dropna(subset=["day", "score"]))
    d["w_score"] = d["score"] * d["relevance"]
    g = d.groupby("day")
    rel = g["relevance"].sum()
    out = pd.DataFrame({
        "score": g["score"].mean(),
        "count": g.size().astype(float),
        "score_std": g["score"].std(),
        "gold_score": (g["w_score"].sum() / rel).where(rel > 0),
        "gold_dir": g["direction"].mean(),
        "gold_count": g["relevance"].apply(lambda r: float((r >= 1).sum())),
    }).reindex(trading_index)
    out[["count", "gold_count"]] = out[["count", "gold_count"]].fillna(0.0)
    out.index.name = "date"
    return out

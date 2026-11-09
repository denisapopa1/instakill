"""Pure deterministic feed ranking; no I/O and no clock access."""
from __future__ import annotations
import heapq
import math
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

DEFAULT_WEIGHTS = {"freshness": 0.35, "affinity": 0.45, "popularity": 0.20}

def _as_utc(value: datetime | str) -> datetime:
    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)

def rank_feed(candidates: Iterable[Mapping[str, Any]], signals: Mapping[str, Any],
              now: datetime, weights: Mapping[str, float], limit: int) -> list[dict[str, Any]]:
    """Score candidates with freshness, author affinity and popularity; return heap top-k.

    Inputs are read-only. Freshness has a 7-day half-life. Affinity is based on
    the requesting user's historical likes grouped by author. Popularity is
    normalized by the most-liked candidate-independent post in the data.
    """
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 50:
        raise ValueError("limit must be between 1 and 50")
    required = {"freshness", "affinity", "popularity"}
    if set(weights) != required or any(not math.isfinite(float(v)) or float(v) < 0 for v in weights.values()):
        raise ValueError("weights must contain three non-negative finite signal weights")
    if not any(float(v) > 0 for v in weights.values()):
        raise ValueError("at least one weight must be greater than zero")
    current = _as_utc(now)
    author_counts = signals.get("author_like_counts", {})
    max_author = max(author_counts.values(), default=0)
    post_counts = signals.get("post_like_counts", {})
    max_post = max(post_counts.values(), default=0)
    def scored_candidates():
        for candidate in candidates:
            created = _as_utc(candidate["created_at"])
            age_days = max(0.0, (current - created).total_seconds() / 86400.0)
            fresh = 0.5 ** (age_days / 7.0)
            author_id, post_id = int(candidate["user_id"]), int(candidate["post_id"])
            affinity = float(author_counts.get(author_id, 0)) / max_author if max_author else 0.0
            popularity = float(post_counts.get(post_id, 0)) / max_post if max_post else 0.0
            score = (float(weights["freshness"]) * fresh + float(weights["affinity"]) * affinity
                     + float(weights["popularity"]) * popularity)
            result = {"post_id": post_id, "user_id": author_id, "content": str(candidate["content"]),
                      "created_at": candidate["created_at"], "score": float(score)}
            yield (score, post_id, result)
    best = heapq.nsmallest(limit, scored_candidates(), key=lambda row: (-row[0], row[1]))
    return [row[2] for row in best]

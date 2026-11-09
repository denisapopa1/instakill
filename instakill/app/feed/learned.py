"""NumPy inference and Week 5 feature construction for the learned feed.

The MovieLens notebook uses movie genres for affinity. InstaKill posts do not
have genre metadata, so this app estimates broad topics from post text and
uses the same normalized overlap formula. This is an explicit serving-time
adaptation, not an exact reproduction of the MovieLens feature source.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[2] / "like_model.npz"

# Lightweight, deterministic topic tagging for the text-only InstaKill posts.
# A post may match more than one topic. Unknown text gets an all-zero vector.
TOPIC_KEYWORDS = {
    "technology": {"python", "programming", "code", "coding", "software", "computer",
                   "developer", "development", "algorithm", "ai", "artificial", "intelligence",
                   "machine", "learning", "data", "technology", "tech", "app", "debug", "bug"},
    "education": {"learn", "learning", "study", "studying", "university", "course",
                  "lecture", "class", "student", "exam", "research", "knowledge", "tutorial"},
    "travel": {"travel", "trip", "journey", "vacation", "holiday", "airport", "city",
               "country", "hotel", "beach", "flight", "explore"},
    "nature": {"nature", "mountain", "mountains", "forest", "hiking", "hike", "walk",
               "river", "lake", "outdoors", "sunset", "fresh", "air"},
    "photography": {"photo", "photos", "photography", "camera", "portrait", "picture",
                    "pictures", "shoot", "editing", "lens"},
    "music": {"music", "song", "songs", "concert", "festival", "band", "album", "singer"},
    "food": {"food", "coffee", "restaurant", "cafe", "café", "cooking", "recipe",
             "lunch", "dinner", "pizza", "tea"},
    "sports": {"sport", "sports", "football", "soccer", "basketball", "tennis", "gym",
               "running", "run", "workout", "training", "fitness"},
    "arts": {"art", "design", "drawing", "painting", "fashion", "style", "creative",
             "creativity", "makeup", "beauty"},
    "work": {"work", "project", "team", "meeting", "office", "career", "job",
             "business", "deadline", "startup"},
    "entertainment": {"movie", "movies", "film", "films", "series", "show", "shows",
                      "book", "books", "game", "games", "gaming"},
    "social": {"friend", "friends", "family", "people", "community", "event", "party",
               "weekend", "together", "celebrate"},
}
TOPICS = tuple(TOPIC_KEYWORDS)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def topic_vector(text: str) -> np.ndarray:
    """Return a multi-hot topic vector inferred from a post's words."""
    words = _tokens(text)
    return np.asarray([float(bool(words & TOPIC_KEYWORDS[name])) for name in TOPICS], dtype=np.float64)


def _utc(value: datetime | str) -> datetime:
    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def build_features(
    candidates: Sequence[Mapping[str, Any]],
    liked_contents: Sequence[str],
    post_stats: Mapping[int, Mapping[str, int]],
    user_like_count: int,
    now: datetime,
    *,
    half_life_days: float = 1095.0,
    popularity_days: int = 365,
    activity_cap: int = 500,
    age_cap_days: float = 9125.0,
) -> np.ndarray:
    """Build raw Week 5 signals in the saved model's exact six-column order."""
    if not candidates:
        return np.empty((0, 6), dtype=np.float64)

    history_topics = [topic_vector(content) for content in liked_contents]
    topic_counts = np.sum(history_topics, axis=0) if history_topics else np.zeros(len(TOPICS))
    total_topic_counts = float(topic_counts.sum())

    all_recent = [int(values.get("recent", 0)) for values in post_stats.values()]
    all_lifetime = [int(values.get("lifetime", 0)) for values in post_stats.values()]
    max_recent = max(all_recent, default=0)
    max_lifetime = max(all_lifetime, default=0)

    current = _utc(now)
    rows = []
    for post in candidates:
        created = _utc(post["created_at"])
        age_days = max(0.0, (current - created).total_seconds() / 86400.0)
        freshness = 0.5 ** (age_days / half_life_days)

        candidate_topics = topic_vector(str(post["content"]))
        n_topics = max(float(candidate_topics.sum()), 1.0)
        affinity = (float(candidate_topics @ topic_counts) /
                    (total_topic_counts * n_topics)) if total_topic_counts else 0.0

        stats = post_stats.get(int(post["post_id"]), {})
        recent = int(stats.get("recent", 0))
        lifetime_count = int(stats.get("lifetime", 0))
        popularity = recent / max(max_recent, 1)
        activity = min(1.0, np.log1p(user_like_count) / np.log1p(activity_cap))
        lifetime = np.log1p(lifetime_count) / np.log1p(max(max_lifetime, 1))
        age = min(1.0, age_days / age_cap_days)
        rows.append((freshness, affinity, popularity, activity, lifetime, age))

    return np.asarray(rows, dtype=np.float64)


def load_model(path: str | Path = MODEL_PATH) -> dict[str, np.ndarray]:
    """Load the exported notebook model without pickle or ML frameworks."""
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Learned feed model not found: {model_path}")
    with np.load(model_path, allow_pickle=False) as archive:
        model = {name: archive[name].copy() for name in archive.files}
    required = {"W1", "b1", "W2", "b2", "mu", "sd", "features",
                "half_life_days", "popularity_days", "activity_cap", "age_cap_days"}
    missing = required - model.keys()
    if missing:
        raise ValueError(f"Invalid learned model; missing arrays: {sorted(missing)}")
    expected = ["freshness", "affinity", "popularity", "activity", "lifetime", "age"]
    if model["features"].tolist() != expected:
        raise ValueError("Learned model feature order does not match InstaKill")
    if model["W1"].shape[0] != 6 or model["W2"].shape != (model["W1"].shape[1], 1):
        raise ValueError("Learned model has incompatible weight shapes")
    return model


def predict(model: Mapping[str, np.ndarray], raw_features: np.ndarray) -> np.ndarray:
    """Pure vectorised NumPy inference: raw six signals -> P(like)."""
    features = np.asarray(raw_features, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != 6:
        raise ValueError("features must have shape (n, 6)")
    if len(features) == 0:
        return np.empty(0, dtype=np.float64)
    x = (features - model["mu"]) / model["sd"]
    hidden = np.tanh(x @ model["W1"] + model["b1"])
    logits = (hidden @ model["W2"] + model["b2"])[:, 0]
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -60, 60)))


def rank_learned(
    candidates: Sequence[Mapping[str, Any]],
    features: np.ndarray,
    model: Mapping[str, np.ndarray],
    limit: int,
) -> list[dict[str, Any]]:
    """Return deterministic top-k posts scored by the trained network."""
    if not 1 <= limit <= 50:
        raise ValueError("limit must be between 1 and 50")
    scores = predict(model, features)
    ranked = []
    for post, score in zip(candidates, scores):
        ranked.append({
            "post_id": int(post["post_id"]),
            "user_id": int(post["user_id"]),
            "content": str(post["content"]),
            "created_at": post["created_at"],
            "score": float(score),
        })
    ranked.sort(key=lambda item: (-item["score"], item["post_id"]))
    return ranked[:limit]

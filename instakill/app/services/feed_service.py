'''Application orchestration for personalized, chronological and learned feeds.'''
from datetime import datetime, timezone

from app.feed.learned import build_features, load_model, rank_learned
from app.feed.ranking import DEFAULT_WEIGHTS, rank_feed
from app.repositories.feed_repository import FeedRepository


class FeedService:
    def __init__(self, repository: FeedRepository) -> None:
        self.repository = repository
        self._learned_model = None

    def get_feed(self, user_id: int, limit: int = 20, strategy: str = "for_you", *, now: datetime | None = None) -> list[dict]:
        if strategy not in {"for_you", "chronological", "learned"}:
            raise ValueError("strategy must be 'for_you', 'chronological' or 'learned'")
        if not self.repository.user_exists(user_id):
            raise LookupError(f"user {user_id} does not exist")

        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        if strategy == "learned":
            if self._learned_model is None:
                self._learned_model = load_model()
            model = self._learned_model
            candidates, liked_contents, post_stats, user_like_count = (
                self.repository.get_learned_feed_data(
                    user_id, popularity_days=int(model["popularity_days"]), now=now
                )
            )
            candidates = [p for p in candidates if _timestamp(p["created_at"]) <= now.timestamp()]
            if not candidates:
                return []
            features = build_features(
                candidates,
                liked_contents,
                post_stats,
                user_like_count,
                now,
                half_life_days=float(model["half_life_days"]),
                popularity_days=int(model["popularity_days"]),
                activity_cap=int(model["activity_cap"]),
                age_cap_days=float(model["age_cap_days"]),
            )
            return rank_learned(candidates, features, model, limit)

        candidates, signals = self.repository.get_feed_data(user_id)
        candidates = [p for p in candidates if _timestamp(p["created_at"]) <= now.timestamp()]
        if strategy == "chronological":
            ordered = sorted(candidates, key=lambda p: (-_timestamp(p["created_at"]), int(p["post_id"])))
            return [_public_post(p) for p in ordered[:limit]]
        return rank_feed(candidates, signals, now, DEFAULT_WEIGHTS, limit)


def _timestamp(value: str) -> float:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _public_post(post: dict) -> dict:
    return {"post_id": int(post["post_id"]), "user_id": int(post["user_id"]),
            "content": str(post["content"]), "created_at": post["created_at"]}

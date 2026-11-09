from copy import deepcopy
from datetime import datetime, timezone
import pytest
from app.feed.ranking import rank_feed

NOW = datetime(2026, 11, 2, 12, 0, tzinfo=timezone.utc)
WEIGHTS = {"freshness": 0.35, "affinity": 0.45, "popularity": 0.20}
CANDIDATES = [
    {"post_id": 9, "user_id": 2, "content": "older", "created_at": "2026-11-01 12:00:00"},
    {"post_id": 2, "user_id": 3, "content": "newer", "created_at": "2026-11-02 11:00:00"},
    {"post_id": 5, "user_id": 2, "content": "tie candidate", "created_at": "2026-11-02 11:00:00"},
]
SIGNALS = {"author_like_counts": {2: 2, 3: 1}, "post_like_counts": {9: 1, 2: 3, 5: 3}}

def test_rank_feed_returns_limit_in_descending_score_order():
    result = rank_feed(CANDIDATES, SIGNALS, NOW, WEIGHTS, 2)
    assert len(result) == 2
    assert result[0]["score"] >= result[1]["score"]

def test_rank_feed_ties_break_by_ascending_post_id():
    candidates = [dict(CANDIDATES[1]), dict(CANDIDATES[2])]
    signals = {"author_like_counts": {}, "post_like_counts": {}}
    result = rank_feed(candidates, signals, NOW, {"freshness": 1, "affinity": 0, "popularity": 0}, 2)
    assert [p["post_id"] for p in result] == [2, 5]

def test_rank_feed_is_deterministic():
    first = rank_feed(CANDIDATES, SIGNALS, NOW, WEIGHTS, 3)
    second = rank_feed(CANDIDATES, SIGNALS, NOW, WEIGHTS, 3)
    assert first == second

def test_rank_feed_does_not_mutate_inputs():
    candidates, signals, weights = deepcopy(CANDIDATES), deepcopy(SIGNALS), deepcopy(WEIGHTS)
    before = deepcopy((candidates, signals, weights))
    rank_feed(candidates, signals, NOW, weights, 2)
    assert (candidates, signals, weights) == before

@pytest.mark.parametrize("limit", [0, 51, -1])
def test_rank_feed_rejects_invalid_limit(limit):
    with pytest.raises(ValueError, match="limit must be between"):
        rank_feed(CANDIDATES, SIGNALS, NOW, WEIGHTS, limit)

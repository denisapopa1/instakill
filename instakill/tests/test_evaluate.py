from __future__ import annotations

import sqlite3

import pytest

from app.db import database
from app.services.feed_service import FeedService
from scripts.evaluate import (
    activity_group,
    bootstrap_mean_ci,
    ndcg_at_k,
    run_evaluation,
    _snapshot_database,
)
from scripts.seed_eval_db import seed_eval_database


def test_ndcg_edge_cases_and_perfect_ranking():
    assert ndcg_at_k([], {1, 2}) == 0.0
    assert ndcg_at_k([3, 4], set()) == 0.0
    assert ndcg_at_k([1, 2, 3], {1, 2}) == pytest.approx(1.0)
    assert ndcg_at_k([2, 3, 1], {1, 2}) < 1.0
    with pytest.raises(ValueError):
        ndcg_at_k([1], {1}, k=0)


def test_activity_group_boundaries():
    assert activity_group(0) == "new"
    assert activity_group(9) == "new"
    assert activity_group(10) == "casual"
    assert activity_group(49) == "casual"
    assert activity_group(50) == "regular"
    assert activity_group(199) == "regular"
    assert activity_group(200) == "power"


def test_bootstrap_is_deterministic():
    first = bootstrap_mean_ci([0.1, 0.2, 0.3, 0.4], seed=123, n_bootstrap=500)
    second = bootstrap_mean_ci([0.1, 0.2, 0.3, 0.4], seed=123, n_bootstrap=500)
    assert first == second
    assert first[0] == pytest.approx(0.25)


def test_snapshot_removes_all_future_events(tmp_path):
    source = tmp_path / "source.db"
    snapshot = tmp_path / "snapshot.db"
    old = "2025-01-01 00:00:00"
    future = "2025-02-01 00:00:00"
    conn = sqlite3.connect(source)
    conn.executescript('''
        CREATE TABLE user(id INTEGER PRIMARY KEY, username TEXT, created_at TEXT);
        CREATE TABLE post(id INTEGER PRIMARY KEY, user_id INTEGER, content TEXT, created_at TEXT);
        CREATE TABLE follow(id INTEGER PRIMARY KEY, follower_id INTEGER, followed_id INTEGER, created_at TEXT);
        CREATE TABLE "like"(id INTEGER PRIMARY KEY, user_id INTEGER, post_id INTEGER, created_at TEXT);
    ''')
    conn.executemany("INSERT INTO user VALUES (?, ?, ?)", [(1, "a", old), (2, "b", old)])
    conn.executemany("INSERT INTO post VALUES (?, ?, ?, ?)", [(1, 2, "old", old), (2, 2, "future", future)])
    conn.executemany("INSERT INTO follow VALUES (?, ?, ?, ?)", [(1, 1, 2, old), (2, 1, 2, future)])
    conn.executemany('INSERT INTO "like" VALUES (?, ?, ?, ?)', [(1, 1, 1, old), (2, 1, 1, future), (3, 1, 2, old)])
    conn.commit()
    conn.close()

    counts = _snapshot_database(source, snapshot, __import__("datetime").datetime.fromisoformat(future).replace(tzinfo=__import__("datetime").timezone.utc))
    conn = sqlite3.connect(snapshot)
    try:
        assert conn.execute("SELECT COUNT(*) FROM post").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM follow").fetchone()[0] == 1
        assert conn.execute('SELECT COUNT(*) FROM "like"').fetchone()[0] == 1
    finally:
        conn.close()
    assert counts["post_snapshot"] == 1


def test_evaluation_calls_the_same_feed_service_and_is_reproducible(tmp_path, monkeypatch):
    db_path = tmp_path / "eval.db"
    seed_eval_database(db_path)
    calls = []
    original = FeedService.get_feed

    def tracked(self, user_id, limit=20, strategy="for_you", *, now=None):
        calls.append((user_id, limit, strategy, now))
        return original(self, user_id, limit, strategy, now=now)

    monkeypatch.setattr(FeedService, "get_feed", tracked)
    first = run_evaluation(db_path, tmp_path / "reports-a")
    first_calls = list(calls)
    calls.clear()
    second = run_evaluation(db_path, tmp_path / "reports-b")

    assert first["fingerprint"] == second["fingerprint"]
    assert first["eligible_users"] == second["eligible_users"]
    assert {call[2] for call in first_calls} == {"chronological", "for_you", "learned"}
    assert all(call[1] == 10 and call[3] is not None for call in first_calls)
    assert len(first_calls) == len(first["eligible_users"]) * 3
    assert {"new", "casual", "regular", "power"} <= set(first["slice_summary"])
    assert (tmp_path / "reports-a" / "eval_results.csv").is_file()
    assert (tmp_path / "reports-a" / "baseline_table.md").is_file()
    assert (tmp_path / "reports-a" / "dashboard.html").is_file()

from fastapi.testclient import TestClient
from app.db import database
from app.main import app


def setup_database(path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", path)
    database.init_db()
    with database.get_connection() as conn:
        conn.executemany("INSERT INTO user (id,username) VALUES (?,?)", [(1,"alice"),(2,"bob"),(3,"carol")])
        conn.executemany("INSERT INTO post (id,user_id,content,created_at) VALUES (?,?,?,?)", [
            (1,2,"Bob older","2026-11-01 10:00:00"),
            (2,2,"Bob newer","2026-11-02 10:00:00"),
            (3,3,"Carol post","2026-11-02 11:00:00"),
            (4,1,"Alice own post","2026-11-02 12:00:00"),
        ])
        conn.execute("INSERT INTO follow (follower_id,followed_id) VALUES (1,2)")
        conn.execute('INSERT INTO "like" (user_id,post_id) VALUES (1,1)')
        conn.commit()


def test_feed_api_returns_ranked_followed_posts_and_excludes_liked_and_own(tmp_path, monkeypatch):
    setup_database(tmp_path / "test.db", monkeypatch)
    with TestClient(app) as client:
        response = client.get("/feed", params={"user_id": 1, "limit": 10})
    assert response.status_code == 200
    body = response.json()
    assert body["user_id"] == 1 and body["strategy"] == "for_you"
    assert [p["post_id"] for p in body["posts"]] == [2]
    assert set(body["posts"][0]) == {"post_id", "user_id", "content", "created_at", "score"}
    assert isinstance(body["posts"][0]["score"], float)


def test_feed_chronological_and_validation(tmp_path, monkeypatch):
    setup_database(tmp_path / "test.db", monkeypatch)
    with TestClient(app) as client:
        chronological = client.get("/feed", params={"user_id": 1, "strategy": "chronological"})
        missing = client.get("/feed")
        unknown = client.get("/feed", params={"user_id": 999})
        bad_limit = client.get("/feed", params={"user_id": 1, "limit": 0})
        bad_strategy = client.get("/feed", params={"user_id": 1, "strategy": "popular"})
    assert chronological.status_code == 200
    assert [p["post_id"] for p in chronological.json()["posts"]] == [2]
    assert "score" not in chronological.json()["posts"][0]
    assert missing.status_code == 422
    assert unknown.status_code == 404
    assert bad_limit.status_code == 422
    assert bad_strategy.status_code == 422


def test_cold_start_user_without_follows_sees_other_authors(tmp_path, monkeypatch):
    setup_database(tmp_path / "cold-start.db", monkeypatch)
    with TestClient(app) as client:
        response = client.get("/feed", params={"user_id": 3, "limit": 10})
    assert response.status_code == 200
    posts = response.json()["posts"]
    assert posts
    assert all(post["user_id"] != 3 for post in posts)


def test_feed_learned_strategy_uses_exported_model(tmp_path, monkeypatch):
    setup_database(tmp_path / "learned.db", monkeypatch)
    with TestClient(app) as client:
        response = client.get("/feed", params={"user_id": 1, "limit": 10, "strategy": "learned"})
    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "learned"
    assert body["posts"]
    assert all(set(post) == {"post_id", "user_id", "content", "created_at", "score"} for post in body["posts"])
    assert all(0.0 <= post["score"] <= 1.0 for post in body["posts"])

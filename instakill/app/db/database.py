"""SQLite bootstrap for InstaKill."""
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent.parent / "instakill.db"
SCHEMA = '''
CREATE TABLE IF NOT EXISTS user (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 username TEXT NOT NULL UNIQUE,
 created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS post (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 user_id INTEGER NOT NULL REFERENCES user(id),
 content TEXT NOT NULL,
 created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS follow (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 follower_id INTEGER NOT NULL REFERENCES user(id),
 followed_id INTEGER NOT NULL REFERENCES user(id),
 created_at TEXT NOT NULL DEFAULT (datetime('now')),
 UNIQUE(follower_id, followed_id), CHECK(follower_id != followed_id)
);
CREATE TABLE IF NOT EXISTS "like" (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 user_id INTEGER NOT NULL REFERENCES user(id),
 post_id INTEGER NOT NULL REFERENCES post(id),
 created_at TEXT NOT NULL DEFAULT (datetime('now')),
 UNIQUE(user_id, post_id)
);
CREATE INDEX IF NOT EXISTS idx_post_user ON post(user_id);
CREATE INDEX IF NOT EXISTS idx_follow_follower ON follow(follower_id);
CREATE INDEX IF NOT EXISTS idx_like_user ON "like"(user_id);
CREATE INDEX IF NOT EXISTS idx_like_post ON "like"(post_id);
'''

def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn

def init_db() -> None:
    with get_connection() as conn:
        conn.executescript(SCHEMA)

if __name__ == "__main__":
    init_db()
    print(f"Initialized database at {DB_PATH}")

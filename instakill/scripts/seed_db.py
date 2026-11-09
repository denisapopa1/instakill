"""Repeatable sample data for Week 4: users, posts, follows and likes."""
from datetime import datetime, timedelta, timezone
from app.db.database import get_connection, init_db

USERS = ["alice", "bob", "carol", "dave", "erin"]
POSTS = [
 (1, 1, "hello world, this is my first post", 10),
 (2, 1, "does anyone else think the feed is chronological only? boring", 8),
 (3, 2, "just shipped a cosine similarity search, feels great", 7),
 (4, 3, "spam spam spam buy now click here", 6),
 (5, 4, "benchmarking my ranker against popularity baseline today", 5),
 (6, 5, "red-team week is going to be brutal, good luck everyone", 4),
 (7, 2, "A small walk outside helped me solve a difficult bug today.", 3),
 (8, 2, "Sharing a Python tip: keep pure functions easy to test.", 2),
 (9, 3, "I found a lovely new coffee place near the university.", 1),
 (10, 3, "Working on my next project and learning something new every day.", 12),
 (11, 4, "Our team finally finished the first version of the project.", 20),
 (12, 5, "Weekend plans: mountains, fresh air and taking photographs.", 24),
]
FOLLOWS = [(1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 4), (4, 2), (4, 5), (5, 1), (5, 2)]
LIKES = [(1, 3), (1, 4), (2, 1), (2, 7), (3, 5), (3, 8), (4, 6), (4, 9), (5, 1), (5, 7), (2, 9), (3, 7)]

def seed() -> None:
    init_db()
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    with get_connection() as conn:
        for username in USERS:
            conn.execute("INSERT OR IGNORE INTO user (username) VALUES (?)", (username,))
        for post_id, user_id, content, age_hours in POSTS:
            created = (now - timedelta(hours=age_hours)).strftime("%Y-%m-%d %H:%M:%S")
            conn.execute("INSERT OR IGNORE INTO post (id,user_id,content,created_at) VALUES (?,?,?,?)",
                         (post_id, user_id, content, created))
        for follower_id, followed_id in FOLLOWS:
            conn.execute("INSERT OR IGNORE INTO follow (follower_id,followed_id) VALUES (?,?)",
                         (follower_id, followed_id))
        for user_id, post_id in LIKES:
            conn.execute('INSERT OR IGNORE INTO "like" (user_id,post_id) VALUES (?,?)', (user_id, post_id))
        conn.commit()
    print(f"Seeded {len(USERS)} users, {len(POSTS)} posts, {len(FOLLOWS)} follows and {len(LIKES)} likes (idempotent).")

if __name__ == "__main__":
    seed()

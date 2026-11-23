"""Create a deterministic, evaluation-only InstaKill dataset.

This does not modify the ordinary Week 1-5 seed data. Run with:
    python -m scripts.seed_eval_db
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

from app.db import database

SEED = 20261116
BASE = datetime(2025, 1, 1, 9, 0, 0)
DB_PATH = Path(__file__).resolve().parents[1] / "data" / "instakill_eval.db"
ACTIVITY_LEVELS = (8, 24, 70, 280)  # new, casual, regular, power (approximately)
TOPICS = (
    "Python programming and machine learning are changing software development.",
    "A quiet walk through the mountains brought fresh air and beautiful nature.",
    "I took photographs at the music festival and loved the creative atmosphere.",
    "Trying a new coffee place and sharing a delicious recipe with friends.",
    "Travel plans, city streets and a sunny weekend near the beach.",
    "Working on a design project, learning new skills and meeting the team.",
    "A new book, an interesting film and a relaxing evening at home.",
    "Training at the gym and playing football with the local community.",
)


def seed_eval_database(path: str | Path = DB_PATH) -> dict[str, int]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    original_path = database.DB_PATH
    database.DB_PATH = path
    rng = random.Random(SEED)
    try:
        database.init_db()
        with database.get_connection() as conn:
            user_rows = [(i, f"eval_user_{i:02d}", (BASE - timedelta(days=30)).strftime("%Y-%m-%d %H:%M:%S"))
                         for i in range(1, 49)]
            conn.executemany("INSERT INTO user (id, username, created_at) VALUES (?, ?, ?)", user_rows)

            posts = []
            post_id = 1
            core_posts_by_author: dict[int, list[int]] = {}
            for author_id in range(1, 49):
                core_posts_by_author[author_id] = []
                for j in range(12):
                    day = rng.randint(0, 55)
                    created = BASE + timedelta(days=day, minutes=author_id * 7 + j)
                    content = f"{TOPICS[(author_id + j) % len(TOPICS)]} Post {j + 1} by creator {author_id}."
                    posts.append((post_id, author_id, content, created.strftime("%Y-%m-%d %H:%M:%S")))
                    core_posts_by_author[author_id].append(post_id)
                    post_id += 1
                # Four deliberately post-cutoff posts exercise snapshot removal.
                for j in range(4):
                    created = BASE + timedelta(days=82 + j * 2, minutes=author_id * 3)
                    content = f"Future-only update {j + 1} from creator {author_id}."
                    posts.append((post_id, author_id, content, created.strftime("%Y-%m-%d %H:%M:%S")))
                    post_id += 1
            conn.executemany("INSERT INTO post (id, user_id, content, created_at) VALUES (?, ?, ?, ?)", posts)

            follows = []
            followed_by_user: dict[int, list[int]] = {}
            for user_id in range(1, 49):
                followed = [((user_id - 1 + offset) % 48) + 1 for offset in range(1, 25)]
                followed_by_user[user_id] = followed
                for author_id in followed:
                    follows.append((user_id, author_id, (BASE - timedelta(days=20)).strftime("%Y-%m-%d %H:%M:%S")))
            conn.executemany("INSERT INTO follow (follower_id, followed_id, created_at) VALUES (?, ?, ?)", follows)

            likes = []
            like_id = 1
            for user_id in range(1, 49):
                tier = (user_id - 1) // 12
                count = ACTIVITY_LEVELS[tier]
                candidate_ids = [pid for author in followed_by_user[user_id]
                                 for pid in core_posts_by_author[author]]
                chosen_posts = rng.sample(candidate_ids, count)
                for index, liked_post_id in enumerate(chosen_posts):
                    # Spread every user's history across the same 90-day period.
                    day = 1 + (88 * index / max(count - 1, 1))
                    timestamp = BASE + timedelta(days=day, seconds=user_id * 13 + index)
                    likes.append((like_id, user_id, liked_post_id, timestamp.strftime("%Y-%m-%d %H:%M:%S")))
                    like_id += 1
            likes.sort(key=lambda row: row[3])
            conn.executemany('INSERT INTO "like" (id, user_id, post_id, created_at) VALUES (?, ?, ?, ?)', likes)
            conn.commit()
        return {"users": len(user_rows), "posts": len(posts), "follows": len(follows), "likes": len(likes)}
    finally:
        database.DB_PATH = original_path


if __name__ == "__main__":
    counts = seed_eval_database()
    print(f"Created {DB_PATH}: " + ", ".join(f"{key}={value}" for key, value in counts.items()))

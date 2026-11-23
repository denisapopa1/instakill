'''SQLite reads required by the feed, isolated from ranking logic.'''
from datetime import datetime, timedelta, timezone

from app.db.database import get_connection


class FeedRepository:
    def user_exists(self, user_id: int) -> bool:
        with get_connection() as conn:
            row = conn.execute("SELECT 1 FROM user WHERE id = ?", (user_id,)).fetchone()
        return row is not None

    def _candidate_query(self, conn, user_id: int):
        followed = [int(r[0]) for r in conn.execute(
            "SELECT followed_id FROM follow WHERE follower_id = ? ORDER BY followed_id", (user_id,)
        ).fetchall()]
        if followed:
            marks = ",".join("?" for _ in followed)
            sql = f'''SELECT p.id AS post_id, p.user_id, p.content, p.created_at
                      FROM post p WHERE p.user_id IN ({marks}) AND p.user_id != ?
                      AND NOT EXISTS (SELECT 1 FROM "like" mine
                                      WHERE mine.user_id = ? AND mine.post_id = p.id)
                      ORDER BY p.id'''
            params = (*followed, user_id, user_id)
        else:
            sql = '''SELECT p.id AS post_id, p.user_id, p.content, p.created_at
                     FROM post p WHERE p.user_id != ?
                     AND NOT EXISTS (SELECT 1 FROM "like" mine
                                     WHERE mine.user_id = ? AND mine.post_id = p.id)
                     ORDER BY p.id'''
            params = (user_id, user_id)
        return [dict(row) for row in conn.execute(sql, params).fetchall()]

    def get_feed_data(self, user_id: int) -> tuple[list[dict], dict]:
        '''Week 4 data: followed authors, user affinity counts and global post likes.'''
        with get_connection() as conn:
            candidates = self._candidate_query(conn, user_id)
            liked_author_rows = conn.execute(
                '''SELECT p.user_id, COUNT(*) AS total FROM "like" l
                   JOIN post p ON p.id = l.post_id WHERE l.user_id = ? GROUP BY p.user_id''', (user_id,)
            ).fetchall()
            all_like_rows = conn.execute(
                'SELECT post_id, COUNT(*) AS total FROM "like" GROUP BY post_id'
            ).fetchall()
        signals = {
            "author_like_counts": {int(r["user_id"]): int(r["total"]) for r in liked_author_rows},
            "post_like_counts": {int(r["post_id"]): int(r["total"]) for r in all_like_rows},
        }
        return candidates, signals

    def get_learned_feed_data(self, user_id: int, popularity_days: int = 365, now: datetime | None = None) -> tuple[list[dict], list[str], dict[int, dict[str, int]], int]:
        '''Return candidates, liked-post text, per-post like counts and user activity.'''
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        cutoff = (current - timedelta(days=popularity_days)).replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")
        with get_connection() as conn:
            candidates = self._candidate_query(conn, user_id)
            liked_contents = [str(row["content"]) for row in conn.execute(
                '''SELECT p.content FROM "like" l JOIN post p ON p.id = l.post_id
                   WHERE l.user_id = ? ORDER BY l.created_at, p.id''', (user_id,)
            ).fetchall()]
            user_like_count = int(conn.execute(
                'SELECT COUNT(*) FROM "like" WHERE user_id = ?', (user_id,)
            ).fetchone()[0])
            stats_rows = conn.execute(
                '''SELECT p.id AS post_id, COUNT(l.id) AS lifetime,
                          SUM(CASE WHEN l.created_at >= ? THEN 1 ELSE 0 END) AS recent
                   FROM post p LEFT JOIN "like" l ON l.post_id = p.id
                   GROUP BY p.id''', (cutoff,)
            ).fetchall()
        post_stats = {
            int(row["post_id"]): {
                "lifetime": int(row["lifetime"] or 0),
                "recent": int(row["recent"] or 0),
            }
            for row in stats_rows
        }
        return candidates, liked_contents, post_stats, user_like_count

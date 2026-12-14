"""SQLite persistence for posts, isolated behind a repository boundary."""
from __future__ import annotations

from app.db.database import get_connection
from app.domain.models import Post


class PostRepository:
    def list_posts(self) -> list[Post]:
        """Return all posts ordered by ID."""
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT id, user_id, content, spam_status, created_at FROM post ORDER BY id ASC"
            ).fetchall()
        return [_to_post(row) for row in rows]

    def create_post(self, user_id: int, content: str, spam_status: str) -> Post:
        with get_connection() as conn:
            cursor = conn.execute(
                "INSERT INTO post (user_id, content, spam_status) VALUES (?, ?, ?)",
                (user_id, content, spam_status),
            )
            row = conn.execute(
                "SELECT id, user_id, content, spam_status, created_at FROM post WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
        return _to_post(row)

    def get_post(self, post_id: int) -> Post | None:
        with get_connection() as conn:
            row = conn.execute(
                "SELECT id, user_id, content, spam_status, created_at FROM post WHERE id = ?",
                (post_id,),
            ).fetchone()
        return None if row is None else _to_post(row)

    def update_post(self, post_id: int, content: str, spam_status: str) -> Post | None:
        with get_connection() as conn:
            cursor = conn.execute(
                "UPDATE post SET content = ?, spam_status = ? WHERE id = ?",
                (content, spam_status, post_id),
            )
            if cursor.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT id, user_id, content, spam_status, created_at FROM post WHERE id = ?",
                (post_id,),
            ).fetchone()
        return _to_post(row)


def _to_post(row) -> Post:
    return Post(
        id=int(row["id"]),
        user_id=int(row["user_id"]),
        content=str(row["content"]),
        spam_status=str(row["spam_status"]),
        created_at=row["created_at"],
    )

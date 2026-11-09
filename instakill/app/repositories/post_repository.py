"""SQLite reads for posts, isolated behind a repository boundary."""
from __future__ import annotations

from app.db.database import get_connection
from app.domain.models import Post


class PostRepository:
    def list_posts(self) -> list[Post]:
        """Return all seeded posts ordered by ID."""
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT id, user_id, content, created_at FROM post ORDER BY id ASC"
            ).fetchall()
        return [
            Post(
                id=int(row["id"]),
                user_id=int(row["user_id"]),
                content=str(row["content"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

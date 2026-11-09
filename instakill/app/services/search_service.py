"""Application service coordinating repository, encoder, and pure retrieval."""
from __future__ import annotations

from threading import Lock

from app.domain.models import Post
from app.repositories.post_repository import PostRepository
from app.search.encoder import SentenceEncoder
from app.search.retrieval import retrieve_top_results


class SearchService:
    """Build a small in-memory post index lazily and search it by meaning."""

    def __init__(self, repository: PostRepository, encoder: SentenceEncoder) -> None:
        self._repository = repository
        self._encoder = encoder
        self._posts: list[Post] = []
        self._post_dicts: list[dict] = []
        self._embeddings = None
        self._lock = Lock()

    def refresh_index(self) -> None:
        """Reload posts from the repository and regenerate their embeddings."""
        with self._lock:
            posts = self._repository.list_posts()
            post_dicts = [
                {"post_id": post.id, "user_id": post.user_id, "content": post.content}
                for post in posts
                if post.id is not None
            ]
            embeddings = self._encoder.encode([post["content"] for post in post_dicts])
            self._posts = posts
            self._post_dicts = post_dicts
            self._embeddings = embeddings

    def search(self, query: str, limit: int = 5) -> list[dict]:
        """Return the highest-scoring posts for a query."""
        if not query or not query.strip():
            raise ValueError("q must not be empty")
        if not 1 <= limit <= 20:
            raise ValueError("limit must be between 1 and 20")

        if self._embeddings is None:
            self.refresh_index()

        query_embedding = self._encoder.encode([query.strip()])[0]
        embeddings = self._embeddings
        if embeddings is None or len(self._post_dicts) == 0:
            return []
        return retrieve_top_results(query_embedding, self._post_dicts, embeddings, limit)

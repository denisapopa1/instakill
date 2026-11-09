"""Pure NumPy retrieval functions; no I/O or model-loading side effects."""
from __future__ import annotations

import numpy as np


def cosine_similarity(query_vector: np.ndarray, corpus_vectors: np.ndarray) -> np.ndarray:
    """Return cosine similarity between one query vector and each corpus row.

    Zero vectors receive a score of 0.0, avoiding NaN and infinity.
    """
    query = np.asarray(query_vector, dtype=np.float64).reshape(-1)
    corpus = np.asarray(corpus_vectors, dtype=np.float64)

    if corpus.ndim != 2:
        raise ValueError("corpus_vectors must be a 2D matrix")
    if corpus.shape[1] != query.shape[0]:
        raise ValueError("query and corpus embedding dimensions must match")

    query_norm = np.linalg.norm(query)
    corpus_norms = np.linalg.norm(corpus, axis=1)
    denominator = corpus_norms * query_norm
    scores = np.zeros(corpus.shape[0], dtype=np.float64)
    valid = denominator > 0
    if np.any(valid):
        scores[valid] = (corpus[valid] @ query) / denominator[valid]
    return np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)


def stable_top_k(scores: np.ndarray, post_ids: np.ndarray, k: int) -> np.ndarray:
    """Return row indices by score descending, then post_id ascending."""
    score_array = np.asarray(scores, dtype=np.float64).reshape(-1)
    id_array = np.asarray(post_ids).reshape(-1)
    if score_array.shape[0] != id_array.shape[0]:
        raise ValueError("scores and post_ids must have the same length")
    if k < 0:
        raise ValueError("k must be non-negative")
    safe_scores = np.nan_to_num(score_array, nan=-np.inf, posinf=np.inf, neginf=-np.inf)
    return np.lexsort((id_array, -safe_scores))[:k]


def retrieve_top_results(
    query_embedding: np.ndarray,
    posts: list[dict],
    corpus_embeddings: np.ndarray,
    limit: int = 5,
) -> list[dict]:
    """Pure retrieval: score supplied vectors and return deterministic top results."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if len(posts) != len(corpus_embeddings):
        raise ValueError("posts and corpus_embeddings must have the same number of rows")
    if not posts:
        return []

    scores = cosine_similarity(query_embedding, corpus_embeddings)
    post_ids = np.asarray([int(post["post_id"]) for post in posts])
    indices = stable_top_k(scores, post_ids, min(limit, len(posts)))
    results = []
    for index in indices:
        post = posts[int(index)]
        results.append({
            "post_id": int(post["post_id"]),
            "user_id": int(post["user_id"]),
            "content": str(post["content"]),
            "score": float(scores[int(index)]),
        })
    return results

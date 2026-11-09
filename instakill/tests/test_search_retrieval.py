import numpy as np
import pytest

from app.search.retrieval import cosine_similarity, retrieve_top_results, stable_top_k


def test_cosine_similarity_handles_zero_vectors():
    scores = cosine_similarity(
        np.array([1.0, 0.0]),
        np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]),
    )
    assert np.allclose(scores, [1.0, 0.0, 0.0])
    assert np.isfinite(scores).all()


def test_stable_top_k_uses_post_id_for_ties():
    indices = stable_top_k(np.array([0.7, 0.9, 0.9]), np.array([7, 5, 2]), k=2)
    assert indices.tolist() == [2, 1]


def test_retrieval_returns_expected_fields_and_order():
    posts = [
        {"post_id": 9, "user_id": 1, "content": "second"},
        {"post_id": 2, "user_id": 4, "content": "first"},
    ]
    vectors = np.array([[1.0, 0.0], [1.0, 0.0]])
    results = retrieve_top_results(np.array([1.0, 0.0]), posts, vectors, limit=2)
    assert [result["post_id"] for result in results] == [2, 9]
    assert set(results[0]) == {"post_id", "user_id", "content", "score"}
    assert results[0]["score"] == pytest.approx(1.0)


def test_retrieval_rejects_mismatched_row_counts():
    with pytest.raises(ValueError, match="same number of rows"):
        retrieve_top_results(np.array([1.0, 0.0]), [{"post_id": 1, "user_id": 1, "content": "x"}], np.empty((0, 2)))

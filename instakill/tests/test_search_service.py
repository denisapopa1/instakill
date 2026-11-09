import numpy as np
import pytest

from app.domain.models import Post
from app.services.search_service import SearchService


class FakeRepository:
    def __init__(self):
        self.posts = [
            Post(id=2, user_id=1, content="river running route"),
            Post(id=1, user_id=2, content="python dictionary keys"),
        ]

    def list_posts(self):
        return self.posts


class FakeEncoder:
    def encode(self, texts):
        vectors = {
            "river running route": [1.0, 0.0],
            "python dictionary keys": [0.0, 1.0],
            "running beside the river": [1.0, 0.0],
        }
        return np.asarray([vectors[text] for text in texts], dtype=np.float32)


def test_search_service_builds_index_and_returns_ranked_results():
    service = SearchService(FakeRepository(), FakeEncoder())
    results = service.search("running beside the river", limit=2)
    assert [item["post_id"] for item in results] == [2, 1]
    assert results[0]["score"] == pytest.approx(1.0)


@pytest.mark.parametrize("query", ["", "  ", "\t"])
def test_search_service_rejects_empty_query(query):
    service = SearchService(FakeRepository(), FakeEncoder())
    with pytest.raises(ValueError, match="q must not be empty"):
        service.search(query)


@pytest.mark.parametrize("limit", [0, 21])
def test_search_service_rejects_invalid_limit(limit):
    service = SearchService(FakeRepository(), FakeEncoder())
    with pytest.raises(ValueError, match="limit must be between 1 and 20"):
        service.search("running", limit)

import numpy as np

from app.feed.learned import build_features, load_model, predict, rank_learned


def test_exported_week5_model_reproduces_notebook_golden_prediction():
    model = load_model()
    golden = np.array([[0.020159, 0.15, 0.0, 0.222999, 0.518748, 0.675891]])
    assert predict(model, golden)[0] == pytest.approx(0.142957, abs=2e-6)


def test_build_features_returns_six_signals_in_notebook_order():
    from datetime import datetime, timezone

    now = datetime(2026, 11, 9, tzinfo=timezone.utc)
    candidates = [{
        "post_id": 10, "user_id": 2, "content": "Python programming and machine learning",
        "created_at": "2026-11-08 00:00:00",
    }]
    features = build_features(
        candidates,
        ["Python programming is useful", "Machine learning is interesting"],
        {10: {"recent": 2, "lifetime": 3}, 11: {"recent": 4, "lifetime": 8}},
        4,
        now,
    )
    assert features.shape == (1, 6)
    assert np.isfinite(features).all()
    assert 0 <= features.min() <= features.max() <= 1
    assert features[0, 1] > 0
    assert features[0, 2] == 0.5


def test_rank_learned_orders_by_probability_then_post_id():
    model = load_model()
    candidates = [
        {"post_id": 9, "user_id": 2, "content": "older", "created_at": "2026-11-01 00:00:00"},
        {"post_id": 2, "user_id": 3, "content": "newer", "created_at": "2026-11-02 00:00:00"},
    ]
    features = np.array([
        [0.1, 0.0, 0.0, 0.2, 0.0, 0.2],
        [0.9, 0.8, 1.0, 0.8, 0.8, 0.0],
    ])
    ranked = rank_learned(candidates, features, model, limit=2)
    assert [item["post_id"] for item in ranked] == [2, 9]
    assert all(isinstance(item["score"], float) for item in ranked)


import pytest

# API Contract

## Semantic search — `GET /search` (Week 3)

`GET /search?q=<non-empty query>&limit=<1..20>`

- `q` is required and must not be blank.
- `limit` defaults to `5`; valid range is `1..20`.
- Success returns `query` and `results`; each result has `post_id`, `user_id`, `content`, and numeric `score`.
- Results are ordered by descending similarity score, then ascending `post_id`.
- Invalid or missing parameters return `422`.

## Feed — `GET /feed` (Week 4)

`GET /feed?user_id=<int>&limit=<1..50>&strategy=for_you|chronological|learned`

### Parameters

- `user_id` (required integer): user requesting the feed.
- `limit` (optional integer): defaults to `20`; valid range is `1..50`.
- `strategy` (optional): defaults to `for_you`; accepted values are `for_you`, `chronological` and `learned`.

### Successful response — `200 OK`

```json
{
  "user_id": 1,
  "strategy": "for_you",
  "posts": [
    {
      "post_id": 7,
      "user_id": 2,
      "content": "A small walk outside helped me solve a difficult bug today.",
      "created_at": "2026-11-02 09:00:00",
      "score": 0.82
    }
  ]
}
```

The example is illustrative. `for_you` posts include a numeric score and are sorted by descending score, then ascending `post_id`. `chronological` posts omit `score` and are sorted newest first, then ascending `post_id` for equal timestamps. Both strategies return no more than `limit` posts.

### Eligibility and cold start

- A user's own posts are never shown.
- Posts the user has already liked are never shown.
- If the user follows at least one account, only posts by followed accounts are candidates.
- If the user follows nobody, the cold-start fallback is posts by every other account; freshness and popularity can still order them even though affinity is zero.
- The feed does not include posts from future timestamps.

## Learned ranking — Week 5

`GET /feed?user_id=<int>&limit=<1..50>&strategy=learned`

- Loads the exported `like_model.npz` model and runs vectorised NumPy inference.
- Returns the same post fields as `for_you`, including a numeric `score` equal to the model's predicted like probability.
- Uses the six notebook signals in this order: `freshness`, `affinity`, `popularity`, `activity`, `lifetime`, `age`.
- Uses the model's saved `mu`, `sd`, network weights and signal constants; do not change their order or standardisation.
- The model was trained on MovieLens movie genres. InstaKill posts currently have text but no genre metadata, so `affinity` is adapted using deterministic keyword-based topic tags inferred from post text. It uses the notebook's normalized topic-overlap formula, but this is a serving-time approximation and introduces train/serve skew.
- Freshness uses the saved half-life (1,095 days); popularity counts likes from the last saved window (365 days); activity is capped at 500 likes; item age is capped at 9,125 days.
- Ties are resolved by ascending `post_id`. Own posts and already-liked posts remain excluded; followed-account and cold-start eligibility is unchanged.


### Ranking

The pure function `rank_feed(candidates, signals, now, weights, limit)` is in `app/feed/ranking.py`. It has no database access, does not read the system clock, and does not mutate its inputs. It combines three normalized signals:

`score = 0.35 * freshness + 0.45 * affinity + 0.20 * popularity`

- freshness: `0.5 ** (age_in_days / 7)` (seven-day half-life);
- affinity: the candidate author's count among the requesting user's historical likes, divided by the maximum author count;
- popularity: global likes for the post, divided by the maximum post-like count.

`heapq.nsmallest` selects the best `k` using `(-score, post_id)`, so ranking costs `O(C log k)` for `C` candidates and requested limit `k`.

### Client errors

- `404 Not Found`: the supplied user ID does not exist.
- `422 Unprocessable Entity`: missing/non-integer `user_id`, invalid `limit`, or unknown `strategy`.

## Implementation boundaries

The API parses and formats requests in `app/main.py`; `FeedService` orchestrates the use case and supplies `now`; `FeedRepository` performs SQLite reads; and `rank_feed` is the pure ranking function. The Week 3 `/search` endpoint and its lazy sentence-encoder behavior remain unchanged.

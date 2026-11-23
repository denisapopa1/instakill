# InstaKill Week 7 — Offline evaluation protocol

## Purpose and scope

This report evaluates the existing `chronological`, `for_you`, and `learned` feed strategies against an evaluation-only `popularity` baseline. `popularity` is deliberately not exposed by `GET /feed` and is implemented only in `scripts/evaluate.py`.

The repository's original Week 1–5 sample database is intentionally left unchanged. Its small number of users and likes is insufficient for a temporal holdout with activity slices. `scripts/seed_eval_db.py` therefore creates a separate deterministic synthetic dataset at `data/instakill_eval.db`. This is test data for the assignment, not real user behavior; conclusions must be interpreted accordingly.

## Reproduction

```bash
pip install -e ".[dev,evaluation]"
python -m scripts.seed_eval_db
python -m scripts.evaluate
pytest
```

The generator uses a fixed random seed and overwrites only the evaluation database. The regular `python -m scripts.seed_db` command and `instakill.db` remain unchanged.

## Temporal split and leakage prevention

1. Sort all recorded like timestamps and select the timestamp at the 80th percentile as cutoff `T`.
2. Create a physical SQLite snapshot using SQLite's online backup API.
3. In the snapshot, remove likes with `created_at >= T`, follows with `created_at >= T`, and posts with `created_at >= T`. Likes attached to posts removed from the snapshot are also removed.
4. The application repository is pointed at this snapshot for the duration of evaluation. The live/source database is not modified.
5. A user is eligible when they have at least three likes strictly before `T` and at least one like at or after `T` on a post that exists in the snapshot.
6. Relevance for that user is the set of such post IDs liked at or after `T`.
7. All strategies receive the same `now=T` and request top 10. `chronological`, `for_you`, and `learned` call `FeedService.get_feed`, the same service method used by the `GET /feed` endpoint. The evaluation-only popularity scorer uses the repository's candidate eligibility and snapshot popularity counts.

Follow relationships in the generated dataset are independent records, not derived from likes. They are timestamped before `T`; therefore no follow re-derivation is needed. In a real dataset where follows are inferred from likes, the follow graph must be reconstructed using only pre-`T` events.

## Metric and uncertainty

Binary relevance is used. For a ranked list, `DCG@10 = sum(rel_i / log2(i + 2))`; `NDCG@10` divides by the ideal DCG for the user's relevant set, capped at 10. Users with no relevant items are excluded by the eligibility rule.

95% percentile bootstrap intervals are computed by resampling users with replacement (4,000 replicates, fixed seed). The `learned - best baseline` interval is paired: the per-user learned score is subtracted from that same user's score for the strongest baseline before bootstrapping.

## Activity slices

Groups use each user's number of likes strictly before `T`:

- `new`: fewer than 10
- `casual`: 10–49
- `regular`: 50–199
- `power`: 200 or more

## Limitations

- The evaluation dataset is synthetic and deliberately constructed to exercise all activity slices; its metrics are not a claim about a real social network.
- The learned model was trained on MovieLens data. InstaKill adapts the affinity signal by inferring broad topics from post text because posts do not contain movie genres. This domain mismatch can materially affect learned-feed quality.
- The evaluation measures likes as relevance and does not model impressions, dwell time, skips, or negative feedback.
- Synthetic users follow a relatively dense graph, so results may differ from a sparse or highly clustered real network.
- The model is not retrained on InstaKill events during this evaluation. This avoids training on the holdout labels, but it also means the learned strategy may not be calibrated to the synthetic social-feed domain.

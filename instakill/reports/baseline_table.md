# InstaKill Week 7 — Baseline table

- Cutoff T: `2025-03-14 00:52:37 UTC` (80th-percentile like timestamp)
- Eligible users: **48**
- Metric: NDCG@10; 95% percentile bootstrap CI over users.

| Strategy | Mean NDCG@10 | 95% CI |
|---|---:|---:|
| chronological | 0.238 | [0.139, 0.349] |
| popularity | 0.254 | [0.154, 0.362] |
| for_you | 0.255 | [0.154, 0.367] |
| learned | 0.259 | [0.160, 0.368] |

Best baseline: **for_you**.
Learned − best baseline: **0.003** [-0.032, 0.038].

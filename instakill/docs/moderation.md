# Moderation (Week 9)

## Default filter and evaluation

The default is `SPAM_FILTER=classifier`, using the CPU specialist model
`mshenoda/roberta-spam`. It was selected over the local Gemma LLM because the Week 9
notebook evaluation reported better quality and much lower latency:

| Metric | Specialist | LLM |
|---|---:|---:|
| Precision | 1.00 | 0.88 |
| Recall | 0.89 | 0.78 |
| F1-score | 0.94 | 0.82 |
| Unknown | 0 | 0 |
| Median latency/post | 137 ms | 12,118 ms |
| Model size reported | 125 M parameters | `gemma4:e2b-it-qat` |

The specialist is about 88 times faster by median latency and achieved the highest F1.
The notebook did not provide a numeric memory measurement for the LLM, so none is
claimed here. The LLM remains available for comparison with `SPAM_FILTER=llm`.

## Configuration and failure behavior

Set `SPAM_FILTER` to `classifier`, `llm`, or `off`. The LLM uses the local,
OpenAI-compatible chat-completions endpoint configured by `LLM_URL`, `LLM_MODEL`,
and optional `LLM_TIMEOUT_SECONDS` (default 30). No hosted API is called.

Posts are never rejected or deleted by moderation. A successful filter produces
`spam_status=spam` or `spam_status=ok`; a disabled or failing filter produces
`spam_status=unchecked`. Seeded posts are `unchecked` and seeding never loads a model.
`GET /feed` and `GET /search` retain their existing behavior.

## Known limitations

The evaluation showed a soft-promotional post missed by both models. The LLM also
missed a scam example and incorrectly flagged a legitimate chess-tournament post
offering free pizza. Moderation is therefore a review signal, not a perfect decision.

## Prompt-injection boundary

Prompt text cannot grant extra capabilities because the rewrite model receives only the
fixed `propose_rewrite` tool, while the supplied post is explicitly treated as untrusted
content; no tool can read other users' data or persist changes.

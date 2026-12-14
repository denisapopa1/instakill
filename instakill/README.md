# InstaKill — Programming for AI

FastAPI + SQLite mini social-media backend. This repository contains the Week 3 semantic search, Week 4 feed and Week 5 learned feed implementation.

## Setup

Python 3.11 or newer is required.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,moderation]"
python -m scripts.seed_db
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API documentation.

## Week 4 feed examples

```text
GET http://127.0.0.1:8000/feed?user_id=1
GET http://127.0.0.1:8000/feed?user_id=1&limit=10&strategy=chronological
```

`for_you` is the default and includes a numeric score. `chronological` returns newest eligible posts first and omits the score. The seed script is safe to run repeatedly (`INSERT OR IGNORE`) and creates sample users, posts, follow relationships and likes.

### Feed eligibility and cold start

Users see posts from followed accounts. A user who follows nobody receives posts from all other accounts as a cold-start fallback. Own posts and posts already liked by the user are excluded for both strategies.

### Ranking formula

```text
score = 0.35 * freshness + 0.45 * affinity + 0.20 * popularity
```

- Freshness uses a seven-day half-life: `0.5 ** (age_days / 7)`.
- Affinity is based on how often the user has liked posts from that author, normalized by the most-liked author in their history.
- Popularity is the post's global like count normalized by the most-liked post.
- All three signals are in `[0, 1]`. Ties are resolved by ascending `post_id`.

### Complexity and first optimisation

For `C` eligible candidates and a requested feed size `k`, scoring visits each candidate once and heap selection costs `O(C log k)`. The ranking function therefore avoids sorting the entire candidate set (`O(C log C)`). The first optimisation I would try is to precompute/cache global post popularity counts and author affinity aggregates, updating them when a like is added. This reduces repeated database aggregation work on every feed request; candidate scoring and top-k selection still remain proportional to the candidate count.

## Week 3 — Semantic search

The `GET /search?q=<text>&limit=5` endpoint uses `sentence-transformers/all-MiniLM-L6-v2` on CPU. The model is loaded lazily on the first search request and may need an internet connection the first time. Feed ranking does not use embeddings or a machine-learning model.

## Tests

```bash
pytest
```

The tests cover the pure Week 3 retrieval functions, the Week 4 pure ranking function (ordering, tie-break, determinism, and input immutability), and the `/feed` API with an isolated temporary SQLite database.




## Week 9 — moderation and funnyfy

Install the optional CPU model dependencies with `pip install -e ".[moderation]"`.
The specialist classifier is loaded lazily on the first moderated post. Its model
cache is managed by Hugging Face and model files are not stored in this repository.

The default spam filter is `classifier`. Configure `SPAM_FILTER=llm` to use the local
LLM for post moderation, or `SPAM_FILTER=off` to leave posts `unchecked`. For the
local LLM, set `LLM_URL`, `LLM_MODEL`, and optionally `LLM_TIMEOUT_SECONDS` (default
30). The endpoint must be an OpenAI-compatible local chat-completions server.

Week 9 endpoints:
- `POST /posts` creates a post and returns its `spam_status`.
- `PATCH /posts/{id}` updates content and re-runs moderation.
- `POST /funnyfy` returns a tool-validated rewrite suggestion without saving it.
- `POST /moderation/check` runs both spam filters without saving anything.

Moderation never blocks or deletes a post. See `docs/moderation.md` and
`docs/api-contract.md` for behavior and response contracts.

For a local Ollama-compatible server in Windows PowerShell, set the values for the
server and model you have installed before starting Uvicorn:

```powershell
$env:SPAM_FILTER = "classifier"
$env:LLM_URL = "http://localhost:11434/v1/chat/completions"
$env:LLM_MODEL = "your-local-model-name"
$env:LLM_TIMEOUT_SECONDS = "30"
uvicorn app.main:app --reload
```

The LLM URL is restricted to loopback hosts (`localhost`, `127.0.0.1`, or `::1`) so
the application does not send prompts to a hosted API.

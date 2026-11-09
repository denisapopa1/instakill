from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI, HTTPException, Query
from app.db.database import init_db
from app.repositories.feed_repository import FeedRepository
from app.repositories.post_repository import PostRepository
from app.search.encoder import SentenceEncoder
from app.services.feed_service import FeedService
from app.services.search_service import SearchService

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(title="InstaKill", lifespan=lifespan)
# Week 3 search remains lazy: the sentence-transformer loads on first search only.
search_service = SearchService(repository=PostRepository(), encoder=SentenceEncoder())
feed_service = FeedService(repository=FeedRepository())

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}

@app.get("/search")
def search_posts(q: str = Query(..., description="Text to search for by meaning"),
                 limit: int = Query(default=5, ge=1, le=20, description="Maximum number of results")) -> dict:
    if not q.strip():
        raise HTTPException(status_code=422, detail="Query parameter 'q' must not be empty")
    try:
        results = search_service.search(query=q, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"query": q, "results": results}

@app.get("/feed")
def get_feed(user_id: int = Query(..., description="ID of the user requesting the feed"),
             limit: int = Query(default=20, ge=1, le=50),
             strategy: Literal["for_you", "chronological", "learned"] = Query(default="for_you")) -> dict:
    try:
        posts = feed_service.get_feed(user_id, limit, strategy)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"user_id": user_id, "strategy": strategy, "posts": posts}

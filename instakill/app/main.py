from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, status

from app.db.database import init_db
from app.domain.models import CreatePostRequest, Post, UpdatePostRequest
from app.moderation.funnyfy import FunnyfyService
from app.moderation.llm_client import LLMResponseError, LLMUnavailableError
from app.moderation.schemas import FunnyfyRequest, FunnyfyResponse
from app.repositories.feed_repository import FeedRepository
from app.repositories.post_repository import PostRepository
from app.search.encoder import SentenceEncoder
from app.services.feed_service import FeedService
from app.services.moderation_service import ModerationService
from app.services.search_service import SearchService


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="InstaKill", lifespan=lifespan)
# Week 3 search remains lazy: the sentence-transformer loads on first search only.
search_service = SearchService(repository=PostRepository(), encoder=SentenceEncoder())
feed_service = FeedService(repository=FeedRepository())
post_repository = PostRepository()
moderation_service = ModerationService()
funnyfy_service = FunnyfyService()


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


@app.post("/posts", response_model=Post, status_code=status.HTTP_201_CREATED)
def create_post(payload: CreatePostRequest) -> Post:
    if not FeedRepository().user_exists(payload.user_id):
        raise HTTPException(status_code=404, detail=f"user {payload.user_id} does not exist")
    spam_status = moderation_service.moderate_post(payload.content)
    return post_repository.create_post(payload.user_id, payload.content, spam_status)


@app.patch("/posts/{post_id}", response_model=Post)
def update_post(post_id: int, payload: UpdatePostRequest) -> Post:
    existing = post_repository.get_post(post_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"post {post_id} does not exist")
    # An unchanged PATCH is a no-op and does not spend time on model inference.
    if payload.content == existing.content:
        return existing
    spam_status = moderation_service.moderate_post(payload.content)
    updated = post_repository.update_post(post_id, payload.content, spam_status)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"post {post_id} does not exist")
    return updated


@app.post("/funnyfy", response_model=FunnyfyResponse)
def funnyfy(payload: FunnyfyRequest) -> FunnyfyResponse:
    try:
        return funnyfy_service.rewrite(payload.text)
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail="Local LLM is unavailable or timed out") from exc
    except LLMResponseError as exc:
        raise HTTPException(status_code=502, detail="Local LLM did not return a valid tool call") from exc


@app.post("/moderation/check")
def check_moderation(payload: FunnyfyRequest) -> dict:
    # Diagnostic endpoint: runs both implementations and deliberately saves nothing.
    return {"text": payload.text, "results": moderation_service.check_both(payload.text)}

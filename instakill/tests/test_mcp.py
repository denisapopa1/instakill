"""Offline, in-memory tests for the Week 10 MCP tools."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from mcp import Client

from app.mcp_server import create_mcp_server
from app.moderation.llm_client import LLMUnavailableError
from app.domain.models import Post


class FakeSearch:
    def __init__(self):
        self.calls = []

    def search(self, query, limit=5):
        self.calls.append((query, limit))
        return [{"post_id": 7, "content": "A test post"}]


class FakeFeed:
    def __init__(self):
        self.calls = []

    def get_feed(self, user_id, limit=20, strategy="for_you"):
        self.calls.append((user_id, limit, strategy))
        return [{"post_id": 8, "content": "Feed item"}]


class FakeFeedRepository:
    def __init__(self, exists=True):
        self.exists = exists
        self.checked = []

    def user_exists(self, user_id):
        self.checked.append(user_id)
        return self.exists


class FakePostRepository:
    def __init__(self):
        self.saved = []

    def create_post(self, user_id, content, spam_status):
        post = Post(
            id=101,
            user_id=user_id,
            content=content,
            spam_status=spam_status,
        )
        self.saved.append(post)
        return post


class FakeModeration:
    def __init__(self, spam_status="ok", results=None, error=None):
        self.spam_status = spam_status
        self.results = results or {"classifier": {"verdict": False}, "llm": {"verdict": False}}
        self.error = error
        self.moderate_calls = []
        self.check_calls = []

    def moderate_post(self, text):
        self.moderate_calls.append(text)
        return self.spam_status

    def check_both(self, text):
        self.check_calls.append(text)
        if self.error:
            raise self.error
        return self.results


class FakeFunnyfy:
    def __init__(self, result=None, error=None):
        self.result = result or SimpleNamespace(
            original="hello",
            rewritten="A funnier hello",
            style="pun",
            model="fake-model",
            model_dump=lambda mode="json": {
                "original": "hello",
                "rewritten": "A funnier hello",
                "style": "pun",
                "model": "fake-model",
            },
        )
        self.error = error

    def rewrite(self, text):
        if self.error:
            raise self.error
        return self.result


def run(coro):
    return asyncio.run(coro)


def make_server(**overrides):
    defaults = {
        "user_id": 42,
        "search_service": FakeSearch(),
        "feed_service": FakeFeed(),
        "feed_repository": FakeFeedRepository(),
        "post_repository": FakePostRepository(),
        "moderation_service": FakeModeration(),
        "funnyfy_service": FakeFunnyfy(),
    }
    defaults.update(overrides)
    return create_mcp_server(**defaults), defaults


def test_exactly_five_tools_and_read_only_annotations():
    server, _ = make_server()

    async def scenario():
        async with Client(server) as client:
            tools = (await client.list_tools()).tools
            assert {tool.name for tool in tools} == {
                "search_posts", "get_feed", "funnyfy", "check_spam", "create_post"
            }
            assert len(tools) == 5
            by_name = {tool.name: tool for tool in tools}
            for name in ("search_posts", "get_feed", "funnyfy", "check_spam"):
                assert by_name[name].annotations.read_only_hint is True
            assert by_name["create_post"].annotations.read_only_hint is False

    run(scenario())


def test_no_tool_exposes_user_id_argument():
    server, _ = make_server()

    async def scenario():
        async with Client(server) as client:
            tools = (await client.list_tools()).tools
            for tool in tools:
                schema = tool.model_dump(by_alias=True)
                properties = schema["inputSchema"].get("properties", {})
                assert "user_id" not in properties

    run(scenario())


def test_create_post_saves_for_fixed_demo_user():
    feed_repo = FakeFeedRepository(exists=True)
    post_repo = FakePostRepository()
    moderation = FakeModeration(spam_status="spam")
    server, _ = make_server(
        feed_repository=feed_repo,
        post_repository=post_repo,
        moderation_service=moderation,
    )

    async def scenario():
        async with Client(server) as client:
            result = await client.call_tool("create_post", {"content": "A demo post"})
            assert not result.is_error
            assert len(post_repo.saved) == 1
            assert post_repo.saved[0].user_id == 42
            assert post_repo.saved[0].content == "A demo post"
            assert post_repo.saved[0].spam_status == "spam"
            assert feed_repo.checked == [42]

    run(scenario())


def test_funnyfy_unavailable_returns_clean_tool_error():
    server, _ = make_server(
        funnyfy_service=FakeFunnyfy(error=LLMUnavailableError("private endpoint details"))
    )

    async def scenario():
        async with Client(server) as client:
            result = await client.call_tool("funnyfy", {"text": "Make this funny"})
            assert result.is_error is True
            message = " ".join(
                item.text for item in result.content if getattr(item, "text", None)
            )
            assert "local language model is unavailable" in message.lower()
            assert "private endpoint details" not in message

    run(scenario())


def test_read_only_tools_delegate_to_existing_services():
    search = FakeSearch()
    feed = FakeFeed()
    moderation = FakeModeration()
    server, _ = make_server(
        search_service=search,
        feed_service=feed,
        moderation_service=moderation,
    )

    async def scenario():
        async with Client(server) as client:
            await client.call_tool("search_posts", {"query": "meaning", "limit": 3})
            await client.call_tool("get_feed", {"strategy": "chronological", "limit": 4})
            await client.call_tool("check_spam", {"text": "ordinary text"})
        assert search.calls == [("meaning", 3)]
        assert feed.calls == [(42, 4, "chronological")]
        assert moderation.check_calls == ["ordinary text"]

    run(scenario())


def test_invalid_arguments_are_rejected():
    server, _ = make_server()

    async def scenario():
        async with Client(server) as client:
            blank_query = await client.call_tool(
                "search_posts", {"query": "   ", "limit": 3}
            )
            invalid_strategy = await client.call_tool(
                "get_feed", {"strategy": "popularity", "limit": 3}
            )

            assert blank_query.is_error is True
            assert invalid_strategy.is_error is True

    run(scenario())


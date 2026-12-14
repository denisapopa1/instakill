"""Small OpenAI-compatible local chat-completions client (no hosted API dependency)."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from typing import Any


class LLMUnavailableError(RuntimeError):
    """The local LLM endpoint could not be reached in time."""


class LLMResponseError(RuntimeError):
    """The endpoint returned an unusable or invalid response."""


class LocalLLMClient:
    def __init__(self, url: str | None = None, model: str | None = None,
                 timeout: float | None = None) -> None:
        self.url = url if url is not None else os.getenv("LLM_URL", "")
        self.model = model if model is not None else os.getenv("LLM_MODEL", "")
        if timeout is not None:
            self.timeout = timeout
        else:
            try:
                self.timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
            except ValueError:
                self.timeout = 30.0
        if self.timeout <= 0:
            self.timeout = 30.0

    def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.url or not self.model:
            raise LLMUnavailableError("Local LLM is not configured")
        try:
            parsed_url = urlsplit(self.url)
            local_hosts = {"localhost", "127.0.0.1", "::1"}
            if parsed_url.scheme not in {"http", "https"} or parsed_url.hostname not in local_hosts:
                raise LLMUnavailableError("LLM_URL must point to a local loopback server")
        except ValueError as exc:
            raise LLMUnavailableError("LLM_URL is invalid") from exc
        request_payload = {"model": self.model, **payload}
        request = urllib.request.Request(
            self.url,
            data=json.dumps(request_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            if exc.code == 429 or exc.code >= 500:
                raise LLMUnavailableError("Local LLM endpoint is temporarily unavailable") from exc
            raise LLMResponseError(f"Local LLM returned HTTP {exc.code}") from exc
        except (TimeoutError, OSError, urllib.error.URLError) as exc:
            raise LLMUnavailableError("Local LLM endpoint is unavailable or timed out") from exc
        try:
            result = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise LLMResponseError("Local LLM returned invalid JSON") from exc
        if not isinstance(result, dict):
            raise LLMResponseError("Local LLM response must be a JSON object")
        return result

    @property
    def model_name(self) -> str:
        return self.model or "unconfigured-local-model"

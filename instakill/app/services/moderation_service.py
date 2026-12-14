"""Orchestrates active spam moderation and side-by-side filter checks."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

from app.moderation.filters import LLMSpamFilter, SpecialistSpamFilter
from app.moderation.schemas import SpamVerdict


@dataclass
class FilterRun:
    verdict: SpamVerdict | None
    latency_ms: float
    error: str | None = None


class ModerationService:
    def __init__(self, classifier: Any | None = None, llm: Any | None = None,
                 active_filter: str | None = None) -> None:
        self.classifier = classifier or SpecialistSpamFilter()
        self.llm = llm or LLMSpamFilter()
        self.active_filter = (active_filter or os.getenv("SPAM_FILTER", "classifier")).lower()
        if self.active_filter not in {"classifier", "llm", "off"}:
            raise ValueError("SPAM_FILTER must be classifier, llm, or off")

    def _run(self, spam_filter: Any, text: str) -> FilterRun:
        started = time.perf_counter()
        try:
            verdict = spam_filter.check(text)
            return FilterRun(SpamVerdict.model_validate(verdict),
                             round((time.perf_counter() - started) * 1000, 2))
        except Exception as exc:
            return FilterRun(None, round((time.perf_counter() - started) * 1000, 2),
                             str(exc)[:300])

    def moderate_post(self, text: str) -> str:
        if self.active_filter == "off":
            return "unchecked"
        selected = self.classifier if self.active_filter == "classifier" else self.llm
        result = self._run(selected, text)
        if result.verdict is None:
            return "unchecked"
        return "spam" if result.verdict.is_spam else "ok"

    def check_both(self, text: str) -> dict[str, dict[str, Any]]:
        results = {}
        for name, spam_filter in (("classifier", self.classifier), ("llm", self.llm)):
            run = self._run(spam_filter, text)
            results[name] = {
                "verdict": None if run.verdict is None else run.verdict.is_spam,
                "category": None if run.verdict is None else run.verdict.category,
                "reason": None if run.verdict is None else run.verdict.reason,
                "latency_ms": run.latency_ms,
            }
        return results

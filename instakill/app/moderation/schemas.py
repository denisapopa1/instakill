"""Validated structured outputs shared by the moderation features."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


SpamCategory = Literal["none", "scam", "promotion", "engagement_bait"]


class SpamVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_spam: bool
    category: SpamCategory
    reason: str = Field(min_length=1, max_length=300)


class RewriteProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rewritten_text: str = Field(min_length=1, max_length=500)
    style: Literal["pun", "sarcasm", "absurd"]

    @field_validator("rewritten_text")
    @classmethod
    def non_blank_rewrite(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("rewritten_text must not be blank")
        return value


class FunnyfyRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)

    @field_validator("text")
    @classmethod
    def non_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        return value


class FunnyfyResponse(BaseModel):
    original: str
    rewritten: str
    style: Literal["pun", "sarcasm", "absurd"]
    model: str

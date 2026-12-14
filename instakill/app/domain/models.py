"""Domain schema: User and Post. Pydantic models mirroring the SQL schema."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class User(BaseModel):
    id: int | None = None
    username: str
    created_at: datetime | None = None


class Post(BaseModel):
    id: int | None = None
    user_id: int
    content: str
    spam_status: Literal["ok", "spam", "unchecked"] = "unchecked"
    created_at: datetime | None = None


class CreatePostRequest(BaseModel):
    user_id: int = Field(gt=0)
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def content_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must not be blank")
        return value


class UpdatePostRequest(BaseModel):
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def content_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must not be blank")
        return value

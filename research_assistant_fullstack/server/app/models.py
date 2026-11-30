from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class InputModel(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


class DocumentInput(InputModel):
    source: str = Field(min_length=1, max_length=160)
    text: str = Field(min_length=1, max_length=250_000)


class Question(InputModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: UUID
    advanced: bool = False


class ResearchResponse(BaseModel):
    answer: str
    confidence: Literal["high", "medium", "low"]
    sources: list[str]
    key_quotes: list[str]
    follow_up_questions: list[str]

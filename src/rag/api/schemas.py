"""Request bodies of the API."""

from typing import Literal

from pydantic import BaseModel, field_validator

from rag.config import MODES, STRATEGIES


class AskRequest(BaseModel):
    question: str
    mode: Literal[*MODES] | None = None  # type: ignore[valid-type]
    strategy: Literal[*STRATEGIES] | None = None  # type: ignore[valid-type]
    verify: bool = False

    @field_validator("question")
    @classmethod
    def not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("the question is empty")
        return value

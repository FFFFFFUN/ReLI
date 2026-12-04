"""Portable records shared by dataset adapters and embedding extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _nonempty_identifier(value: str, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    normalized = value
    if not normalized:
        raise ValueError(f"{field} must not be empty")
    return normalized


@dataclass(frozen=True, slots=True)
class PageRecord:
    """One document page before backbone encoding."""

    page_id: str
    image: Any

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "page_id",
            _nonempty_identifier(self.page_id, "page_id"),
        )


@dataclass(frozen=True, slots=True)
class QueryRecord:
    """One retrieval query before backbone encoding."""

    query_id: str
    text: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "query_id",
            _nonempty_identifier(self.query_id, "query_id"),
        )
        if not isinstance(self.text, str):
            raise TypeError("text must be a string")
        if not self.text.strip():
            raise ValueError("text must not be empty")


@dataclass(frozen=True, slots=True)
class RelevanceJudgment:
    """A graded query--page relevance judgment."""

    query_id: str
    page_id: str
    relevance: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "query_id",
            _nonempty_identifier(self.query_id, "query_id"),
        )
        object.__setattr__(
            self,
            "page_id",
            _nonempty_identifier(self.page_id, "page_id"),
        )
        if not isinstance(self.relevance, int) or isinstance(self.relevance, bool):
            raise TypeError("relevance must be an integer")

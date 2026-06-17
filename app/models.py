# -*- coding: utf-8 -*-

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Chunk:
    file_name: str
    page: int | None
    text: str

    @property
    def search_text(self) -> str:
        return f"{self.file_name} {self.text}"


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


@dataclass
class QAAnswer:
    text: str
    score: float
    source: SearchResult

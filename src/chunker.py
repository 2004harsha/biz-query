"""Sentence-aware chunking sized in model tokens, so no text is silently truncated."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from .document_processor import Block

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


@dataclass
class Chunk:
    doc_id: str
    title: str
    text: str
    page: int | None
    section: str

    @property
    def indexed_text(self) -> str:
        """Chunk text with its document and section, so a passage knows where it came from."""
        return f"{self.title} - {self.section}\n{self.text}" if self.section else f"{self.title}\n{self.text}"


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text) if s.strip()]


def _fit(sentence: str, limit: int, count: Callable[[str], int]) -> list[str]:
    """Break a single oversized sentence (tables, lists) into pieces that fit."""
    if count(sentence) <= limit:
        return [sentence]
    words = sentence.split()
    if len(words) < 2:
        half = len(sentence) // 2
        if half == 0:
            return [sentence]
        parts = sentence[:half], sentence[half:]
    else:
        half = len(words) // 2
        parts = " ".join(words[:half]), " ".join(words[half:])
    return [piece for part in parts for piece in _fit(part, limit, count)]


def chunk_blocks(doc_id: str, title: str, blocks: list[Block], count: Callable[[str], int],
                 max_tokens: int = 160, overlap: int = 1) -> list[Chunk]:
    """Group sentences up to max_tokens; never cross a section or page boundary."""
    chunks: list[Chunk] = []
    groups: list[tuple[tuple, list[str]]] = []
    for block in blocks:
        key = (block.page, block.section)
        if not groups or groups[-1][0] != key:
            groups.append((key, []))
        groups[-1][1].extend(split_sentences(block.text))

    for (page, section), sentences in groups:
        pieces = [(p, count(p)) for s in sentences for p in _fit(s, max_tokens, count)]
        current: list[tuple[str, int]] = []
        fresh = 0  # sentences not yet emitted, so overlap alone never forms a chunk
        for piece in pieces:
            if fresh and sum(n for _, n in current) + piece[1] > max_tokens:
                chunks.append(Chunk(doc_id, title, " ".join(t for t, _ in current), page, section))
                current = current[-overlap:] if overlap else []
                fresh = 0
                if sum(n for _, n in current) + piece[1] > max_tokens:
                    current = []
            current.append(piece)
            fresh += 1
        if fresh:
            chunks.append(Chunk(doc_id, title, " ".join(t for t, _ in current), page, section))
    return chunks

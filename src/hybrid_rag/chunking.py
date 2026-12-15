"""Page-bounded chunking. A chunk never crosses a page, so every citation has one page number.
Tables stay whole (or are split by rows, repeating the header); prose is windowed with overlap."""

from collections.abc import Callable, Iterator
from functools import lru_cache
from itertools import groupby

from pydantic import BaseModel

from hybrid_rag.download import Document
from hybrid_rag.parse import Block

CountTokens = Callable[[str], int]


class Chunk(BaseModel):
    doc_name: str
    page: int
    kind: str  # "text" or "table"
    header: str
    text: str


def header_for(doc: Document, section: str | None) -> str:
    parts = [doc.company, doc.doc_type, f"FY{doc.doc_period}"]
    if section:
        parts.append(section)
    return " | ".join(parts)


def _windows(words: list[str], sizes: list[int], target: int, overlap: int) -> Iterator[list[str]]:
    start = 0
    while start < len(words):
        end, total = start, 0
        while end < len(words) and (end == start or total + sizes[end] <= target):
            total += sizes[end]
            end += 1
        yield words[start:end]
        if end >= len(words):
            return
        back, kept = end, 0
        while back > start + 1 and kept + sizes[back - 1] <= overlap:
            kept += sizes[back - 1]
            back -= 1
        start = back


def _split_table(text: str, count: CountTokens, max_tokens: int) -> list[str]:
    if count(text) <= max_tokens:
        return [text]
    lines = text.splitlines()
    head, rows = "\n".join(lines[:2]), lines[2:]
    parts: list[str] = []
    current: list[str] = []
    for row in rows:
        if current and count("\n".join([head, *current, row])) > max_tokens:
            parts.append("\n".join([head, *current]))
            current = []
        current.append(row)
    if current:
        parts.append("\n".join([head, *current]))
    return parts


def chunk_document(
    doc: Document,
    blocks: list[Block],
    count_tokens: CountTokens,
    target_tokens: int = 400,
    overlap_tokens: int = 50,
    max_table_tokens: int = 1500,
) -> list[Chunk]:
    word_tokens = lru_cache(maxsize=None)(count_tokens)
    chunks: list[Chunk] = []

    def flush(page: int, prose: list[Block]) -> None:
        if not prose:
            return
        section = next((b.section for b in prose if b.section), None)
        words = " ".join(b.text for b in prose).split()
        sizes = [word_tokens(w) for w in words]
        for window in _windows(words, sizes, target_tokens, overlap_tokens):
            chunks.append(
                Chunk(
                    doc_name=doc.doc_name,
                    page=page,
                    kind="text",
                    header=header_for(doc, section),
                    text=" ".join(window),
                )
            )

    for page, page_blocks in groupby(blocks, key=lambda b: b.page):
        prose: list[Block] = []
        for block in page_blocks:
            if block.kind == "table":
                flush(page, prose)
                prose = []
                for part in _split_table(block.text, count_tokens, max_table_tokens):
                    chunks.append(
                        Chunk(
                            doc_name=doc.doc_name,
                            page=page,
                            kind="table",
                            header=header_for(doc, block.section),
                            text=part,
                        )
                    )
            else:
                prose.append(block)
        flush(page, prose)
    return chunks

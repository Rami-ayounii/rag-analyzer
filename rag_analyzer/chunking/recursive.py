"""Recursive chunking: split on the biggest natural boundary that works.

Try to cut on section breaks first; if a piece is still too big, cut it on
paragraphs, then lines, then sentences, then words. Then greedily merge
neighbouring small pieces back up to the size limit. Result: chunks of roughly
the same size as fixed chunking, but whose edges fall on natural boundaries.

This is what LangChain's RecursiveCharacterTextSplitter does; here it works on
char spans so every chunk keeps its position (and page) in the document.
"""

import re

from ..schema import Chunk, Document
from ..text import count_tokens
from .base import make_chunk

# Ordered from strongest to weakest boundary.
SEPARATORS = [r"\n(?=#{1,6} )", r"\n\n+", r"\n", r"(?<=[.!?;])\s+", r"\s+"]


def _split(text: str, start: int, end: int, size: int, seps: list[str]) -> list[tuple[int, int]]:
    """Return spans of text[start:end], each <= size tokens (except unsplittable words)."""
    if count_tokens(text[start:end]) <= size or not seps:
        return [(start, end)]
    pattern, rest = seps[0], seps[1:]
    cuts = [m.end() for m in re.compile(pattern).finditer(text, start, end)]
    if not cuts:
        return _split(text, start, end, size, rest)
    pieces, prev = [], start
    for c in cuts + [end]:
        if c > prev:
            pieces.append((prev, c))
        prev = c
    out = []
    for s, e in pieces:
        out.extend(_split(text, s, e, size, rest))
    return out


def _merge(text: str, spans: list[tuple[int, int]], size: int, overlap: int) -> list[tuple[int, int]]:
    """Greedily join adjacent spans while the result stays <= size tokens.

    Overlap: the next chunk starts with the last few spans of the previous one
    (up to `overlap` tokens), so boundaries are softened like in fixed chunking.
    """
    merged, cur = [], []
    for span in spans:
        if cur and count_tokens(text[cur[0][0]:span[1]]) > size:
            merged.append((cur[0][0], cur[-1][1]))
            keep = []
            for s in reversed(cur):  # carry trailing spans as overlap
                if count_tokens(text[s[0]:cur[-1][1]]) > overlap:
                    break
                keep.insert(0, s)
            cur = keep
        cur.append(span)
    if cur:
        merged.append((cur[0][0], cur[-1][1]))
    return merged


def recursive_spans(text: str, start: int, end: int, size: int, overlap: int) -> list[tuple[int, int]]:
    return _merge(text, _split(text, start, end, size, SEPARATORS), size, overlap)


def chunk_recursive(doc: Document, size: int = 512, overlap: int = 64) -> list[Chunk]:
    spans = recursive_spans(doc.text, 0, len(doc.text), size, overlap)
    return [make_chunk(doc, n, s, e) for n, (s, e) in enumerate(spans) if doc.text[s:e].strip()]

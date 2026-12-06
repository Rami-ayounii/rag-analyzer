"""Helpers shared by the chunkers."""

from ..schema import Chunk, Document
from ..text import count_tokens


def make_chunk(doc: Document, n: int, start: int, end: int, *, prefix: str = "",
               context: tuple[int, int] | None = None, context_id: str | None = None,
               **meta) -> Chunk:
    """Build a Chunk from a char span of `doc.text`.

    prefix:  text prepended to the chunk before embedding (e.g. "Doc > Section").
    context: optional larger span the LLM sees instead of the chunk (parent-child).
    """
    body = doc.text[start:end].strip()
    text = f"{prefix}\n\n{body}" if prefix else body
    ctx = None
    if context is not None:
        cbody = doc.text[context[0]:context[1]].strip()
        ctx = f"{prefix}\n\n{cbody}" if prefix else cbody
    return Chunk(
        chunk_id=f"{doc.doc_id}#{n}",
        doc_id=doc.doc_id,
        text=text,
        start=start,
        end=end,
        page=doc.page_at(start),
        n_tokens=count_tokens(text),
        context_text=ctx,
        context_id=context_id,
        meta=meta,
    )


def doc_title(doc: Document) -> str:
    """Human-readable document title from the PDF path, used in chunk headers."""
    return doc.source.rsplit("/", 1)[-1].rsplit(".", 1)[0]

"""Structure-aware chunking: one chunk per document section.

pymupdf4llm turned PDF headings into Markdown "#" lines. We cut at headings,
so a chunk is a coherent section, and we prefix every chunk with its
breadcrumb:

    "Fiche de Projet CoBiotic > Business model > Pricing"

The breadcrumb is the key trick: a chunk that says "80 TND per cow per month"
does not mention CoBiotic, but its header does, so the query "CoBiotic price"
can match it. (This is a free version of "contextual chunking", which asks an
LLM to write such a header.)

Tiny sections (a lone bold line detected as heading) are merged into the next
one; sections over `max_size` are split recursively.
"""

import re

from ..schema import Chunk, Document
from ..text import count_tokens
from .base import doc_title, make_chunk
from .recursive import recursive_spans

_HEADING = re.compile(r"^(#{1,6}) +(.+?)\s*$", re.M)


def _clean_heading(h: str) -> str:
    return re.sub(r"[*_`]", "", h).strip()[:80]


def sections(doc: Document) -> list[tuple[int, int, str]]:
    """(start, end, breadcrumb) for each heading-delimited section."""
    heads = list(_HEADING.finditer(doc.text))
    bounds = [0] + [m.start() for m in heads] + [len(doc.text)]
    stack: list[tuple[int, str]] = []  # (level, title)
    out = []
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        if i > 0:
            m = heads[i - 1]
            level = len(m.group(1))
            stack = [x for x in stack if x[0] < level] + [(level, _clean_heading(m.group(2)))]
        crumb = " > ".join([doc_title(doc)] + [t for _, t in stack if t])
        if doc.text[s:e].strip():
            out.append((s, e, crumb))
    return out


def merged_sections(doc: Document, min_size: int) -> list[tuple[int, int, str]]:
    """Merge sections smaller than min_size tokens into the following one."""
    out, pending = [], None
    for s, e, crumb in sections(doc):
        if pending:
            s, crumb = pending[0], pending[1]
        if count_tokens(doc.text[s:e]) < min_size:
            pending = (s, crumb)
            continue
        pending = None
        out.append((s, e, crumb))
    if pending:
        if out:
            out[-1] = (out[-1][0], len(doc.text), out[-1][2])
        else:
            out.append((pending[0], len(doc.text), pending[1]))
    return out


def chunk_structure(doc: Document, max_size: int = 768, min_size: int = 64,
                    overlap: int = 64) -> list[Chunk]:
    chunks = []
    for s, e, crumb in merged_sections(doc, min_size):
        for cs, ce in recursive_spans(doc.text, s, e, max_size, overlap):
            if doc.text[cs:ce].strip():
                chunks.append(make_chunk(doc, len(chunks), cs, ce, prefix=crumb, section=crumb))
    return chunks

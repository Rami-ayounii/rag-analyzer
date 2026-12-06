"""Data types shared by every stage of the pipeline.

    Document --chunker--> Chunk --embed/index--> retriever --> RetrievedChunk --> pipeline
"""

from dataclasses import dataclass, field


@dataclass
class Document:
    doc_id: str
    source: str            # relative path of the PDF, e.g. "Water Salinity/Zairi_hydrogeol.pdf"
    domain: str            # top folder, e.g. "Water Salinity"
    text: str              # Markdown with the page markers removed
    page_starts: list[int] # page_starts[i] = char offset where page i+1 begins in `text`
    language: str

    def page_at(self, offset: int) -> int:
        """1-based page number of the character at `offset`."""
        page = 1
        for i, start in enumerate(self.page_starts):
            if start <= offset:
                page = i + 1
            else:
                break
        return page


@dataclass
class Chunk:
    chunk_id: str          # "<doc_id>#<n>"
    doc_id: str
    text: str              # what gets embedded / indexed
    start: int             # char span in Document.text
    end: int
    page: int
    n_tokens: int
    # What the LLM sees when this chunk is retrieved. Usually the same as `text`.
    # Parent-child sets it to the larger parent section: search with small
    # precise pieces, answer with the surrounding context.
    context_text: str | None = None
    context_id: str | None = None   # chunks sharing a parent share this id (dedup key)
    meta: dict = field(default_factory=dict)

    @property
    def llm_text(self) -> str:
        return self.context_text if self.context_text is not None else self.text

    @property
    def group_id(self) -> str:
        return self.context_id or self.chunk_id


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int              # 1-based
    why: str = ""          # e.g. "dense=0.71 bm25#3" for explaining results

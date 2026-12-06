"""Retrievers. Each one ranks a chunk collection against a query.

    dense   bge-m3 vectors, cosine similarity          (meaning, cross-lingual)
    bm25    lexical term matching, from scratch        (exact words, numbers, names)
    hybrid  dense + bm25 fused with Reciprocal Rank Fusion
    rerank  hybrid top-N re-scored by a cross-encoder  (slow, precise)

All return list[RetrievedChunk], deduplicated by parent (group_id) so a
parent-child collection never returns the same parent twice.
"""

from functools import lru_cache

from ..chunking import get_chunks
from ..schema import Chunk, RetrievedChunk
from .bm25 import BM25
from .dense import DenseIndex
from .hybrid import rrf
from .rerank import rerank


def dedup_groups(ranked: list[tuple[int, float, str]], chunks: list[Chunk], k: int) -> list[RetrievedChunk]:
    """Keep the best-ranked chunk of each group (parent); re-number ranks."""
    out, seen = [], set()
    for idx, score, why in ranked:
        g = chunks[idx].group_id
        if g in seen:
            continue
        seen.add(g)
        out.append(RetrievedChunk(chunks[idx], float(score), len(out) + 1, why))
        if len(out) == k:
            break
    return out


class Retriever:
    """mode: dense | bm25 | hybrid | hybrid_rerank | dense_rerank"""

    def __init__(self, chunker: str, mode: str = "dense"):
        self.chunker, self.mode = chunker, mode
        self.chunks = get_chunks(chunker, verbose=False)
        self._dense = _dense_index(chunker) if "dense" in mode or "hybrid" in mode else None
        self._bm25 = _bm25_index(chunker) if "bm25" in mode or "hybrid" in mode else None

    @property
    def name(self) -> str:
        return f"{self.chunker}+{self.mode}"

    def ranked(self, query: str, k: int) -> list[tuple[int, float, str]]:
        """Raw ranking over chunk indices (no dedup)."""
        pool = 200 if "hybrid" in self.mode else k
        if self.mode.startswith("dense"):
            res = [(i, s, f"dense={s:.3f}") for i, s in self._dense.search(query, max(k, 50))]
        elif self.mode == "bm25":
            res = [(i, s, f"bm25={s:.2f}") for i, s in self._bm25.search(query, k)]
        else:
            d = self._dense.search(query, pool)
            b = self._bm25.search(query, pool)
            res = rrf({"dense": d, "bm25": b})
        if self.mode.endswith("rerank"):
            res = rerank(query, self.chunks, res[:30])
        return res

    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        return dedup_groups(self.ranked(query, k * 5), self.chunks, k)


@lru_cache(maxsize=None)
def _dense_index(chunker: str) -> DenseIndex:
    return DenseIndex(get_chunks(chunker, verbose=False))


@lru_cache(maxsize=None)
def _bm25_index(chunker: str) -> BM25:
    return BM25(get_chunks(chunker, verbose=False))

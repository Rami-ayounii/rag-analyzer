"""Retrievers. Each one ranks a chunk collection against a query.

    dense   bge-m3 vectors, cosine similarity          (meaning, cross-lingual)
    bm25    lexical term matching, from scratch        (exact words, numbers, names)
    tfidf   TF-IDF vectors + cosine, course formulas   (lexical baseline for BM25)
    hybrid  dense + bm25 fused with Reciprocal Rank Fusion
    rerank  hybrid top-N re-scored by a cross-encoder  (slow, precise)

A dense mode can name its encoder after ":" (see encoders.py): "dense:w2v-idf",
"dense:mbert-cls". Without ":", the encoder is bge-m3.

A lexical mode can name a preprocessing variant after "@" (see preprocess.py):
"bm25@stem", "tfidf@lemma", "hybrid_rerank@stem". Without "@", BM25 uses the
original bm25_tokens, which is the same as the "stop" variant.

All return list[RetrievedChunk], deduplicated by parent (group_id) so a
parent-child collection never returns the same parent twice.
"""

import json
import time
from functools import lru_cache

from ..chunking import get_chunks
from ..corpus import STORE, docs_by_id
from ..preprocess import VARIANTS, analyze, analyze_many
from ..schema import Chunk, RetrievedChunk
from .bm25 import BM25
from .dense import DenseIndex
from .hybrid import rrf
from .rerank import rerank
from .tfidf import TfIdf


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
    """mode: dense | bm25 | tfidf | hybrid | hybrid_rerank | dense_rerank, optionally "@<variant>"."""

    def __init__(self, chunker: str, mode: str = "dense"):
        self.chunker, self.mode = chunker, mode
        self.base, _, variant = mode.partition("@")
        self.variant = variant or None
        self.base, _, encoder = self.base.partition(":")   # "dense:w2v-idf" -> dense with that encoder
        self.encoder = encoder or "bge-m3"
        if self.variant and self.variant not in VARIANTS:
            raise ValueError(f"unknown preprocessing variant {self.variant!r}")
        self.chunks = get_chunks(chunker, verbose=False)
        lexical = self.base in ("bm25", "tfidf") or "hybrid" in self.base
        uses_dense = "dense" in self.base or "hybrid" in self.base
        self._dense = _dense_index(chunker, self.encoder) if uses_dense else None
        kind = "tfidf" if self.base == "tfidf" else "bm25"
        self._lex = _lexical_index(chunker, kind, self.variant) if lexical else None

    @property
    def name(self) -> str:
        return f"{self.chunker}+{self.mode}"

    def _lexical(self, query: str, k: int) -> list[tuple[int, float]]:
        if self.variant is None:
            return self._lex.search(query, k)  # original BM25 path, bm25_tokens on both sides
        terms = analyze(query, self.variant)
        if self.base == "tfidf":
            return self._lex.search(terms, k)
        return self._lex.search(query, k, terms=terms)

    def ranked(self, query: str, k: int) -> list[tuple[int, float, str]]:
        """Raw ranking over chunk indices (no dedup)."""
        pool = 200 if "hybrid" in self.base else k
        if self.base.startswith("dense"):
            res = [(i, s, f"dense={s:.3f}") for i, s in self._dense.search(query, max(k, 50))]
        elif self.base in ("bm25", "tfidf"):
            res = [(i, s, f"{self.base}={s:.3f}") for i, s in self._lexical(query, k)]
        else:
            d = self._dense.search(query, pool)
            b = self._lexical(query, pool)
            res = rrf({"dense": d, "bm25": b})
        if self.base.endswith("rerank"):
            res = rerank(query, self.chunks, res[:30])
        return res

    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        return dedup_groups(self.ranked(query, k * 5), self.chunks, k)


@lru_cache(maxsize=None)
def _dense_index(chunker: str, encoder: str = "bge-m3") -> DenseIndex:
    return DenseIndex(get_chunks(chunker, verbose=False), encoder)


def chunk_terms(chunker: str, variant: str) -> list[list[str]]:
    """Index terms of every chunk for one preprocessing variant, cached on disk.

    Lemmatizing a whole collection with spaCy takes minutes, so the result is
    stored as JSON in store/lex/.
    """
    path = STORE / "lex" / f"{chunker}__{variant}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    chunks = get_chunks(chunker, verbose=False)
    docs = docs_by_id()
    langs = [docs[c.doc_id].language for c in chunks]
    t = time.time()
    terms = analyze_many([c.text for c in chunks], langs, variant)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(terms, ensure_ascii=False), encoding="utf-8")
    print(f"[lex] {chunker} / {variant}: {len(chunks)} chunks in {time.time() - t:.1f}s", flush=True)
    return terms


@lru_cache(maxsize=None)
def _lexical_index(chunker: str, kind: str, variant: str | None):
    if kind == "tfidf":
        return TfIdf(chunk_terms(chunker, variant or "stop"))
    chunks = get_chunks(chunker, verbose=False)
    return BM25(chunks, docs=chunk_terms(chunker, variant) if variant else None)

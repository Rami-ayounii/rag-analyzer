"""Cross-encoder reranking (bge-reranker-v2-m3).

A bi-encoder (bge-m3) embeds the query and the chunk *separately*, then
compares two vectors: fast, because chunk vectors are precomputed, but the
query never "sees" the chunk.

A cross-encoder reads "[query] [SEP] [chunk]" *together* through the whole
transformer and outputs one relevance score. Every query word can attend to
every chunk word, so it is far more precise, but it costs one forward pass per
(query, chunk) pair and nothing can be precomputed.

Hence the two-stage design: a cheap retriever narrows ~25k chunks down to 30,
and the cross-encoder re-orders those 30.
"""

import hashlib
import json
from functools import lru_cache

from ..corpus import STORE
from ..schema import Chunk

MODEL_NAME = "BAAI/bge-reranker-v2-m3"
CACHE = STORE / "rerank"


@lru_cache(maxsize=1)
def _model():
    import torch
    from sentence_transformers import CrossEncoder
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = CrossEncoder(MODEL_NAME, device=dev, max_length=1024)
    if dev == "cuda":
        m.model.half()
    return m


def rerank(query: str, chunks: list[Chunk], candidates: list[tuple[int, float, str]]) -> list[tuple[int, float, str]]:
    # Score the text the LLM will see (parent for parent-child), capped by max_length.
    texts = [chunks[i].llm_text for i, _, _ in candidates]
    key = hashlib.sha1(json.dumps([query, texts]).encode()).hexdigest()[:16]
    path = CACHE / f"{key}.json"
    if path.exists():
        scores = json.loads(path.read_text())
    else:
        scores = [float(s) for s in _model().predict([(query, t) for t in texts], batch_size=8)]
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(scores))
    out = [(i, s, f"{why} -> rerank={s:.2f}") for (i, _, why), s in zip(candidates, scores)]
    return sorted(out, key=lambda x: -x[1])

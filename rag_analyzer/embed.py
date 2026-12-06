"""bge-m3 embeddings on the local GPU, with a content-addressed disk cache.

bge-m3: multilingual (French question can match English text), 1024-dim,
up to 8192 input tokens. Vectors are L2-normalised, so cosine similarity is a
plain dot product: score = chunk_vecs @ query_vec.

Cache key = sha1 of the exact texts, so changing a chunker re-embeds only
when the chunk texts actually change.
"""

import hashlib
import time
from functools import lru_cache

import numpy as np

from .corpus import STORE

MODEL_NAME = "BAAI/bge-m3"
CACHE = STORE / "vectors"


@lru_cache(maxsize=1)
def _model():
    import torch
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(MODEL_NAME, device="cuda" if torch.cuda.is_available() else "cpu")
    if m.device.type == "cuda":
        m.half()  # fp16: half the memory, ~2x faster, same rankings in practice
    m.max_seq_length = 2048  # our chunks are <= ~1.1k tokens; caps memory for odd outliers
    return m


def _key(texts: list[str]) -> str:
    h = hashlib.sha1(MODEL_NAME.encode())
    for t in texts:
        h.update(t.encode("utf-8", "replace"))
        h.update(b"\0")
    return h.hexdigest()[:16]


def embed_texts(texts: list[str], batch_size: int = 16, verbose: bool = False) -> np.ndarray:
    """Embed passages (cached). Returns float32 (n, 1024), unit-normalised."""
    if not texts:
        return np.zeros((0, 1024), dtype=np.float32)
    path = CACHE / f"{_key(texts)}.npy"
    if path.exists():
        return np.load(path)
    t = time.time()
    # Sort by length so each batch has similar lengths (much less padding).
    order = np.argsort([len(x) for x in texts])[::-1]
    vecs = _model().encode([texts[i] for i in order], batch_size=batch_size,
                           normalize_embeddings=True, convert_to_numpy=True,
                           show_progress_bar=verbose)
    out = np.empty_like(vecs, dtype=np.float32)
    out[order] = vecs
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    if verbose:
        print(f"[embed] {len(texts)} texts in {time.time() - t:.1f}s")
    return out


def embed_query(q: str) -> np.ndarray:
    """bge-m3 needs no query instruction prefix (unlike bge-en v1.5 or e5)."""
    return embed_texts([q])[0]

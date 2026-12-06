"""Dense retrieval: a "vector database" in five lines of numpy.

All chunk vectors sit in one (n, d) matrix. Because vectors are unit
length, cosine similarity = dot product, so one matrix-vector product scores
every chunk. Exact search over ~25k vectors takes ~1 ms; vector databases
only become necessary at millions of vectors, where they trade a little
recall for speed with approximate indexes (HNSW, IVF).

The encoder is bge-m3 by default; encoders.py has the static (Word2Vec) and
raw-BERT baselines used in the static-vs-contextual experiment.
"""

import numpy as np

from ..encoders import get_encoder
from ..schema import Chunk


class DenseIndex:
    def __init__(self, chunks: list[Chunk], encoder: str = "bge-m3"):
        self.encoder = get_encoder(encoder)
        self.vectors = self.encoder.encode_passages([c.text for c in chunks])  # (n, d)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.vectors @ self.encoder.encode_query(query)  # cosine similarity with every chunk
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]

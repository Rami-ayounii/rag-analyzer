"""Dense retrieval: a "vector database" in five lines of numpy.

All chunk vectors sit in one (n, 1024) matrix. Because vectors are unit
length, cosine similarity = dot product, so one matrix-vector product scores
every chunk. Exact search over ~25k vectors takes ~1 ms; vector databases
only become necessary at millions of vectors, where they trade a little
recall for speed with approximate indexes (HNSW, IVF).
"""

import numpy as np

from ..embed import embed_query, embed_texts
from ..schema import Chunk


class DenseIndex:
    def __init__(self, chunks: list[Chunk]):
        self.vectors = embed_texts([c.text for c in chunks], verbose=True)  # (n, 1024)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.vectors @ embed_query(query)        # cosine similarity with every chunk
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]

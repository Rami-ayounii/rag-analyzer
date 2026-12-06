"""BM25 from scratch: the classic lexical ranking function (Elasticsearch default).

For a query with terms t and a chunk d:

    score(d) = sum over t of  IDF(t) * tf(t,d) * (k1 + 1)
                              ---------------------------------------------
                              tf(t,d) + k1 * (1 - b + b * len(d) / avg_len)

    IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

  * IDF: rare terms ("Elfarji", "HDPE", "26,000") weigh a lot, common ones little.
  * tf saturation (k1=1.5): the 10th occurrence of a word adds much less than the 1st.
  * length normalisation (b=0.75): long chunks don't win just by containing more words.

Strengths: exact names, codes and numbers, which dense embeddings blur.
Weakness: no synonyms and no cross-language matching ("salinité" != "salinity").
"""

import math
from collections import Counter

import numpy as np

from ..schema import Chunk
from ..text import bm25_tokens


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75,
                 docs: list[list[str]] | None = None):
        """docs: pre-tokenised chunk terms (see preprocess.py); default is bm25_tokens(chunk.text)."""
        self.k1, self.b = k1, b
        if docs is None:
            docs = [bm25_tokens(c.text) for c in chunks]
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg = float(self.len.mean())
        df = Counter(t for d in self.tf for t in d)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        # inverted index: term -> list of chunk ids containing it (only score those)
        self.postings: dict[str, list[int]] = {}
        for i, d in enumerate(self.tf):
            for t in d:
                self.postings.setdefault(t, []).append(i)

    def search(self, query: str, k: int, terms: list[str] | None = None) -> list[tuple[int, float]]:
        """terms: the query already preprocessed like the docs; default is bm25_tokens(query)."""
        scores = np.zeros(len(self.tf), dtype=np.float32)
        for t in set(bm25_tokens(query) if terms is None else terms):
            if t not in self.idf:
                continue
            idf = self.idf[t]
            for i in self.postings[t]:
                f = self.tf[i][t]
                norm = 1 - self.b + self.b * self.len[i] / self.avg
                scores[i] += idf * f * (self.k1 + 1) / (f + self.k1 * norm)
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]

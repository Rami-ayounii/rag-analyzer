"""TF-IDF retrieval from scratch, with the exact formulas of the NLP course (Ch. II):

    TF(t, d)  = count of t in d / number of terms in d
    IDF(t)    = log10(N / df(t))
    w(t, d)   = TF(t, d) * IDF(t)

A chunk and the query both become TF-IDF vectors, and chunks are ranked by
cosine similarity. A term that appears in every chunk gets IDF = log10(1) = 0,
so it is silent, like "le" in the course example.

Compared with BM25, plain TF-IDF has no tf saturation (the 10th "bon" counts as
much as the 1st) and only a crude length normalisation (dividing by |d|).
The experiment shows how much those two BM25 refinements are worth.
"""

import math
from collections import Counter


class TfIdf:
    def __init__(self, docs: list[list[str]]):
        """docs: one list of index terms per chunk (already preprocessed)."""
        n = len(docs)
        df = Counter(t for d in docs for t in set(d))
        self.idf = {t: math.log10(n / f) for t, f in df.items()}
        self.vecs: list[dict[str, float]] = []
        self.norms: list[float] = []
        self.postings: dict[str, list[int]] = {}
        for i, d in enumerate(docs):
            vec = self._vector(d)
            self.vecs.append(vec)
            self.norms.append(math.sqrt(sum(w * w for w in vec.values())))
            for t in vec:
                self.postings.setdefault(t, []).append(i)

    def _vector(self, terms: list[str]) -> dict[str, float]:
        """Sparse TF-IDF vector; zero weights (IDF = 0 or unknown term) are dropped."""
        if not terms:
            return {}
        tf = Counter(terms)
        n = len(terms)
        return {t: c / n * self.idf[t] for t, c in tf.items() if self.idf.get(t, 0) > 0}

    def weight(self, term: str, doc: int) -> float:
        return self.vecs[doc].get(term, 0.0)

    def search(self, query_terms: list[str], k: int) -> list[tuple[int, float]]:
        q = self._vector(query_terms)
        q_norm = math.sqrt(sum(w * w for w in q.values()))
        if not q_norm:
            return []
        dots: dict[int, float] = {}
        for t, wq in q.items():  # only chunks sharing a term with the query can score
            for i in self.postings.get(t, ()):
                dots[i] = dots.get(i, 0.0) + wq * self.vecs[i][t]
        scored = [(i, s / (q_norm * self.norms[i])) for i, s in dots.items() if self.norms[i]]
        scored.sort(key=lambda x: -x[1])
        return scored[:k]

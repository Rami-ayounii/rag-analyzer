"""Text encoders for dense retrieval: static vs. contextual embeddings (NLP course, Ch. II & VI).

    bge-m3        contextual, trained for retrieval (contrastive), multilingual   (the default)
    mbert-cls     raw multilingual BERT, [CLS] vector of the last layer
    mbert-mean    raw multilingual BERT, mean of the last-layer token vectors
    w2v-mean      static Word2Vec (trained here, word2vec.py): mean of the word vectors
    w2v-idf       same, each word weighted by its IDF in the chunk collection

Every encoder returns L2-normalised float32 vectors, so cosine = dot product.
Raw BERT was never trained to make sentence vectors comparable with cosine: its
vectors crowd into a narrow cone (anisotropy), which `anisotropy()` measures.
"""

import hashlib
import math
import time
from collections import Counter
from functools import lru_cache

import numpy as np

from .corpus import STORE
from .preprocess import analyze, guess_lang

MBERT = "google-bert/bert-base-multilingual-cased"
CACHE = STORE / "vectors"


def _unit(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-8)).astype(np.float32)


class BgeM3:
    name = "bge-m3"

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        from .embed import embed_texts
        return embed_texts(texts, verbose=True)

    def encode_query(self, text: str) -> np.ndarray:
        from .embed import embed_query
        return embed_query(text)


@lru_cache(maxsize=1)
def _mbert():
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MBERT).to(device).eval()
    if device == "cuda":
        model.half()
    return AutoTokenizer.from_pretrained(MBERT), model, device


class RawBert:
    """Pretrained multilingual BERT used as-is (no sentence-level training)."""

    def __init__(self, pooling: str):
        assert pooling in ("cls", "mean")
        self.pooling, self.name = pooling, f"mbert-{pooling}"

    def _encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        import torch
        tok, model, device = _mbert()
        out = []
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=512, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.no_grad():
                h = model(**enc).last_hidden_state.float()                 # (B, L, 768)
            if self.pooling == "cls":
                v = h[:, 0]                                                # the [CLS] token
            else:
                m = enc["attention_mask"].unsqueeze(-1).float()            # ignore padding tokens
                v = (h * m).sum(1) / m.sum(1)
            out.append(v.cpu().numpy())
        return _unit(np.concatenate(out))

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        h = hashlib.sha1(f"{MBERT}|{self.pooling}".encode())
        for t in texts:
            h.update(t.encode("utf-8", "replace") + b"\0")
        path = CACHE / f"{h.hexdigest()[:16]}.npy"
        if path.exists():
            return np.load(path)
        t = time.time()
        vecs = self._encode(texts)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, vecs)
        print(f"[embed] {self.name}: {len(texts)} texts in {time.time() - t:.1f}s", flush=True)
        return vecs

    def encode_query(self, text: str) -> np.ndarray:
        return self._encode([text])[0]


class Word2VecMean:
    """A text vector = (IDF-weighted) mean of its words' Word2Vec vectors.

    Stop words and words outside the vocabulary are skipped. A text with no known
    word gets a zero vector (it can't match anything).
    """

    def __init__(self, idf: bool):
        from .word2vec import load
        self.idf_weighting, self.name = idf, "w2v-idf" if idf else "w2v-mean"
        vocab, vectors = load()
        self.index = {w: i for i, w in enumerate(vocab)}
        self.vectors = vectors
        self.idf: dict[str, float] = {}

    def _terms(self, text: str, lang: str | None = None) -> list[str]:
        return [w for w in analyze(text, "stop", lang or guess_lang(text)) if w in self.index]

    def _encode(self, terms: list[str]) -> np.ndarray:
        if not terms:
            return np.zeros(self.vectors.shape[1], dtype=np.float32)
        weights = np.array([self.idf.get(w, 1.0) if self.idf_weighting else 1.0 for w in terms])
        v = (self.vectors[[self.index[w] for w in terms]] * weights[:, None]).sum(0) / max(weights.sum(), 1e-8)
        return _unit(v)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        docs = [self._terms(t) for t in texts]
        n = len(docs)
        df = Counter(w for d in docs for w in set(d))
        self.idf = {w: math.log10(n / f) for w, f in df.items()}   # same IDF as the course's TF-IDF
        return np.stack([self._encode(d) for d in docs])

    def encode_query(self, text: str) -> np.ndarray:
        return self._encode(self._terms(text))


ENCODERS = {
    "bge-m3": BgeM3,
    "mbert-cls": lambda: RawBert("cls"),
    "mbert-mean": lambda: RawBert("mean"),
    "w2v-mean": lambda: Word2VecMean(idf=False),
    "w2v-idf": lambda: Word2VecMean(idf=True),
}


def get_encoder(name: str):
    if name not in ENCODERS:
        raise ValueError(f"unknown encoder {name!r}, expected one of {list(ENCODERS)}")
    return ENCODERS[name]()


def anisotropy(vectors: np.ndarray, n_pairs: int = 5000, seed: int = 0) -> float:
    """Average cosine similarity between random pairs of DIFFERENT texts.

    Near 0: vectors spread in all directions (isotropic), so cosine is informative.
    Near 1: everything points the same way, and cosine barely separates texts.
    """
    rng = np.random.default_rng(seed)
    keep = np.linalg.norm(vectors, axis=1) > 0
    v = vectors[keep]
    i, j = rng.integers(0, len(v), n_pairs), rng.integers(0, len(v), n_pairs)
    m = i != j
    return float((v[i[m]] * v[j[m]]).sum(1).mean())

"""Word2Vec Skip-gram with Negative Sampling (SGNS), from scratch in PyTorch (NLP course, Ch. II).

    1. Training pairs: a sliding window of size C over the text gives (center, context) pairs.
    2. Two matrices: W (input, |V| x N) and W' (output / context vectors, |V| x N).
    3. Instead of a softmax over the whole vocabulary (O(|V|) per pair), each pair is
       a binary task: the true context word should score high (label 1) and k words
       drawn at random from the vocabulary should score low (label 0):

           loss = -log s(w_c . w'_o) - sum over k negatives n of log s(-w_c . w'_n)

       Negatives are drawn from the unigram distribution raised to 3/4, which samples
       rare words a bit more often than their raw frequency (Mikolov et al., 2013).
    4. Frequent words ("de", "the") are randomly dropped from each epoch with probability
       1 - sqrt(t / f(w)) (subsampling), so they don't dominate the training pairs.
    5. After training, the output matrix W' and the scoring are thrown away: the word
       embeddings ARE the rows of W.

The model is trained on this project's own corpus (about 600k words, French and English
mixed). That is tiny compared with the billions of words of the published vectors,
which is part of what the experiment shows.
"""

import json
import time
from collections import Counter

import numpy as np

from .corpus import STORE, load_corpus
from .preprocess import analyze

MODEL_DIR = STORE / "models" / "w2v"


def corpus_sentences() -> list[list[str]]:
    """One token list per document: lowercased, accent-free words, stop words KEPT
    (they are context for the other words; subsampling handles their frequency)."""
    return [analyze(d.text, "norm", d.language) for d in load_corpus()]


def build_vocab(sentences: list[list[str]], min_count: int = 3) -> tuple[list[str], np.ndarray]:
    counts = Counter(w for s in sentences for w in s)
    vocab = sorted((w for w, c in counts.items() if c >= min_count), key=lambda w: (-counts[w], w))
    return vocab, np.array([counts[w] for w in vocab], dtype=np.float64)


def training_pairs(ids: np.ndarray, doc: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """All (center, context) pairs within `window` positions, never across two documents."""
    centers, contexts = [], []
    for off in range(1, window + 1):
        same_doc = doc[:-off] == doc[off:]
        a, b = ids[:-off][same_doc], ids[off:][same_doc]
        centers += [a, b]       # left -> right and right -> left
        contexts += [b, a]
    return np.concatenate(centers), np.concatenate(contexts)


def train(sentences: list[list[str]] | None = None, dim: int = 200, window: int = 5, negatives: int = 5,
          epochs: int = 5, min_count: int = 3, subsample: float = 1e-4, batch_size: int = 8192,
          lr: float = 0.003, seed: int = 0, verbose: bool = True) -> tuple[list[str], np.ndarray]:
    """Train SGNS; returns (vocabulary, W) with one embedding row per word."""
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    sentences = sentences if sentences is not None else corpus_sentences()
    vocab, counts = build_vocab(sentences, min_count)
    index = {w: i for i, w in enumerate(vocab)}
    ids = np.array([index[w] for s in sentences for w in s if w in index], dtype=np.int64)
    doc = np.array([k for k, s in enumerate(sentences) for w in s if w in index], dtype=np.int64)

    freq = counts / counts.sum()
    keep_prob = np.minimum(1.0, np.sqrt(subsample / freq))     # subsampling of frequent words
    noise = torch.tensor(counts ** 0.75 / (counts ** 0.75).sum(), dtype=torch.float)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    V = len(vocab)
    W = torch.nn.Embedding(V, dim).to(device)        # input vectors: the embeddings we keep
    W_out = torch.nn.Embedding(V, dim).to(device)    # context vectors: discarded after training
    torch.nn.init.uniform_(W.weight, -0.5 / dim, 0.5 / dim)
    torch.nn.init.zeros_(W_out.weight)
    opt = torch.optim.Adam(list(W.parameters()) + list(W_out.parameters()), lr=lr)
    noise = noise.to(device)

    for epoch in range(epochs):
        t = time.time()
        kept = rng.random(len(ids)) < keep_prob[ids]
        c, o = training_pairs(ids[kept], doc[kept], window)
        perm = rng.permutation(len(c))
        c, o = torch.from_numpy(c[perm]).to(device), torch.from_numpy(o[perm]).to(device)
        total = 0.0
        for s in range(0, len(c), batch_size):
            center, context = c[s:s + batch_size], o[s:s + batch_size]
            neg = torch.multinomial(noise, len(center) * negatives, replacement=True).view(len(center), negatives)
            v = W(center)                                                   # (B, d)
            pos = (v * W_out(context)).sum(-1)                              # (B,)
            negs = torch.bmm(W_out(neg), v.unsqueeze(-1)).squeeze(-1)       # (B, k)
            loss = -(F.logsigmoid(pos) + F.logsigmoid(-negs).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(center)
        if verbose:
            print(f"[w2v] epoch {epoch + 1}/{epochs}: {len(c):,} pairs, loss {total / len(c):.3f} "
                  f"({time.time() - t:.1f}s)", flush=True)
    return vocab, W.weight.detach().cpu().numpy()


def save(vocab: list[str], vectors: np.ndarray) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    np.save(MODEL_DIR / "vectors.npy", vectors.astype(np.float32))
    (MODEL_DIR / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")


def load() -> tuple[list[str], np.ndarray]:
    """Load the trained vectors, training and saving them first if needed."""
    if not (MODEL_DIR / "vectors.npy").exists():
        save(*train())
    vocab = json.loads((MODEL_DIR / "vocab.json").read_text(encoding="utf-8"))
    return vocab, np.load(MODEL_DIR / "vectors.npy")


def neighbours(word: str, vocab: list[str], vectors: np.ndarray, k: int = 8) -> list[tuple[str, float]]:
    """Most similar words by cosine similarity (to check what the model learned)."""
    index = {w: i for i, w in enumerate(vocab)}
    if word not in index:
        return []
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True).clip(1e-8)
    sims = unit @ unit[index[word]]
    order = [i for i in np.argsort(-sims) if i != index[word]][:k]
    return [(vocab[i], round(float(sims[i]), 3)) for i in order]

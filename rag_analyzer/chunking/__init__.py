"""Chunking strategies and the named configurations the experiments use.

Every chunk collection is cached on disk by name (store/chunks/<name>.pkl):
build once, reuse in every experiment.
"""

import pickle
import time

from ..corpus import STORE, load_corpus
from ..schema import Chunk
from .fixed import chunk_fixed
from .parent_child import chunk_parent_child, chunk_sentence_window
from .recursive import chunk_recursive
from .semantic import chunk_semantic
from .structure import chunk_structure

CHUNKERS = {
    "fixed_256":     (chunk_fixed, dict(size=256, overlap=32)),
    "fixed_512":     (chunk_fixed, dict(size=512, overlap=64)),
    "fixed_1024":    (chunk_fixed, dict(size=1024, overlap=128)),
    "recursive_512": (chunk_recursive, dict(size=512, overlap=64)),
    "structure":     (chunk_structure, dict(max_size=768, min_size=64)),
    "semantic":      (chunk_semantic, dict(percentile=85, max_size=512, min_size=64)),
    "parent_child":  (chunk_parent_child, dict(parent_size=1024, child_size=128)),
    "sentence_window": (chunk_sentence_window, dict(k=3)),
}


def get_chunks(name: str, verbose: bool = True) -> list[Chunk]:
    path = STORE / "chunks" / f"{name}.pkl"
    if path.exists():  # local cache written by this function only, so pickle is safe here
        return pickle.loads(path.read_bytes())
    fn, params = CHUNKERS[name]
    t = time.time()
    chunks = [c for doc in load_corpus() for c in fn(doc, **params)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(chunks))
    if verbose:
        print(f"[chunk] {name}: {len(chunks)} chunks in {time.time() - t:.1f}s")
    return chunks

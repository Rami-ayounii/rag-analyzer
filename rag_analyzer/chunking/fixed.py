"""Fixed-size chunking: cut every N tokens, with an overlap.

The baseline. It ignores all structure: a chunk can start mid-sentence and a
table can be cut in half. Overlap is the cheap fix for facts that straddle a
boundary: with overlap O, any passage shorter than O tokens is guaranteed to be
whole in at least one chunk.

    tokens: [0 ............................................... T]
    chunk1: [0 ------- 256]
    chunk2:          [224 ------- 480]          (size 256, overlap 32)
    chunk3:                    [448 ------- 704]
"""

from ..schema import Chunk, Document
from ..text import _ENC
from .base import make_chunk


def chunk_fixed(doc: Document, size: int = 512, overlap: int = 64) -> list[Chunk]:
    assert 0 <= overlap < size
    tokens = _ENC.encode(doc.text, disallowed_special=())
    _, offsets = _ENC.decode_with_offsets(tokens)  # char offset of each token
    offsets = list(offsets) + [len(doc.text)]
    chunks, step = [], size - overlap
    for n, t0 in enumerate(range(0, max(len(tokens) - overlap, 1), step)):
        t1 = min(t0 + size, len(tokens))
        chunks.append(make_chunk(doc, n, offsets[t0], offsets[t1]))
        if t1 == len(tokens):
            break
    return chunks

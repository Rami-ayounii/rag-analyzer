"""Semantic chunking: cut where the topic changes.

1. Split the document into sentences.
2. Embed each sentence together with its neighbours (a small window smooths
   out noise from very short sentences).
3. Distance between consecutive windows = 1 - cosine similarity.
4. Cut wherever the distance is in the top (100 - percentile)% for this
   document, i.e. at the biggest topic jumps.
5. Enforce size limits: groups larger than max_size are split recursively,
   groups smaller than min_size are merged into the next one.

Cost: one embedding per sentence at indexing time (tens of thousands), versus
zero for the other chunkers. Whether that buys better retrieval is exactly
what the experiment measures.
"""

import numpy as np

from ..schema import Chunk, Document
from ..text import count_tokens, split_sentences
from .base import make_chunk
from .recursive import recursive_spans


def chunk_semantic(doc: Document, percentile: float = 85, window: int = 1,
                   max_size: int = 512, min_size: int = 64) -> list[Chunk]:
    from ..embed import embed_texts  # local import: loads the GPU model only when needed

    sents = split_sentences(doc.text)
    if len(sents) < 3:
        return [make_chunk(doc, 0, 0, len(doc.text))]
    windows = [doc.text[sents[max(0, i - window)][0]:sents[min(len(sents) - 1, i + window)][1]]
               for i in range(len(sents))]
    vecs = embed_texts(windows)                                  # (n, 1024), unit-normalised
    dist = 1 - np.sum(vecs[:-1] * vecs[1:], axis=1)              # dist[i]: between sentence i and i+1
    threshold = np.percentile(dist, percentile)
    breaks = {i + 1 for i, d in enumerate(dist) if d > threshold}  # new group starts at i+1

    groups, start_idx = [], 0
    for i in range(1, len(sents) + 1):
        if i == len(sents) or i in breaks:
            groups.append((sents[start_idx][0], sents[i - 1][1]))
            start_idx = i

    spans, carry = [], None
    for s, e in groups:
        if carry is not None:
            s, carry = carry, None
        if count_tokens(doc.text[s:e]) < min_size:
            carry = s
            continue
        spans.extend(recursive_spans(doc.text, s, e, max_size, 0))
    if carry is not None:
        if spans:
            spans[-1] = (spans[-1][0], len(doc.text))
        else:
            spans.append((carry, len(doc.text)))
    return [make_chunk(doc, n, s, e) for n, (s, e) in enumerate(spans) if doc.text[s:e].strip()]

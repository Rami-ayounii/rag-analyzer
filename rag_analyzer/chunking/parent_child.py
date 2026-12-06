"""Small-to-big retrieval: search small chunks, give the LLM big ones.

The chunk-size dilemma:
  * small chunks embed precisely (one idea per vector) -> better ranking
  * big chunks carry the context the LLM needs to answer -> better answers

Parent-child does both. Parents are document sections (structure chunker,
up to `parent_size` tokens). Each parent is split into small children
(`child_size` tokens). Only children are embedded; when a child matches, the
pipeline sends its parent to the LLM, once even if several children of the
same parent match.

Sentence-window is the extreme version: the child is one sentence and the
parent is the +-k sentences around it.
"""

from ..schema import Chunk, Document
from ..text import split_sentences
from .base import make_chunk
from .recursive import recursive_spans
from .structure import merged_sections


def chunk_parent_child(doc: Document, parent_size: int = 1024, child_size: int = 128,
                       min_section: int = 64) -> list[Chunk]:
    chunks = []
    for s, e, crumb in merged_sections(doc, min_section):
        for p_i, (ps, pe) in enumerate(recursive_spans(doc.text, s, e, parent_size, 0)):
            parent_id = f"{doc.doc_id}@{ps}"
            for cs, ce in recursive_spans(doc.text, ps, pe, child_size, 16):
                if doc.text[cs:ce].strip():
                    chunks.append(make_chunk(doc, len(chunks), cs, ce, prefix=crumb,
                                             context=(ps, pe), context_id=parent_id, section=crumb))
    return chunks


def chunk_sentence_window(doc: Document, k: int = 3) -> list[Chunk]:
    sents = split_sentences(doc.text)
    chunks = []
    for i, (s, e) in enumerate(sents):
        ws, we = sents[max(0, i - k)][0], sents[min(len(sents) - 1, i + k)][1]
        chunks.append(make_chunk(doc, i, s, e, context=(ws, we), context_id=f"{doc.doc_id}@w{ws}"))
    return chunks

"""Small text utilities: token counting, normalisation, sentence splitting."""

import re
import unicodedata
from functools import lru_cache

import tiktoken

# One tokenizer for all budgets. cl100k is not bge-m3's or Llama's tokenizer,
# but every count stays within ~15% of theirs, which is enough to compare strategies.
_ENC = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_ENC.encode(text, disallowed_special=()))


def encode(text: str) -> list[int]:
    return _ENC.encode(text, disallowed_special=())


def decode(tokens: list[int]) -> str:
    return _ENC.decode(tokens)


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


# Strip HTML comments and real tags but NOT "P<0,001" (a bare "<[^>]+>" would eat it).
_TAGS = re.compile(r"<!--.*?-->|</?[a-zA-Z][^>]*>", re.S)


def normalize_for_match(s: str) -> str:
    """Normalise text so an evidence quote can be found inside a chunk.

    Removes markup, accents, case, punctuation-like Markdown, and ALL whitespace.
    Removing whitespace also repairs the broken-accent extraction artefacts in
    some PDFs ("spe cifique" -> "specifique").
    """
    s = _TAGS.sub(" ", s)
    s = strip_accents(s.lower())
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"[*_`#|>\-–—]", "", s)
    return re.sub(r"\s+", "", s)


_STOP = set(
    """a an the of and or in on at to for with by from is are was were be been this that these those it its as
    not no but if then than so such into over under about between per via
    le la les un une des de du d l et ou en au aux dans par pour sur avec sans est sont été etre être ce cet cette ces
    il elle ils elles qui que quoi dont ne pas plus se sa son ses leur leurs y on nous vous
    what which who whom how many much quel quelle quels quelles combien selon according""".split()
)


def bm25_tokens(text: str) -> list[str]:
    """Lexical tokens for BM25: lowercase, accent-free words, stopwords removed."""
    words = re.findall(r"\w+", strip_accents(_TAGS.sub(" ", text).lower()))
    return [w for w in words if w not in _STOP and (len(w) > 1 or w.isdigit())]


_SENT = re.compile(r"(?<=[.!?;])\s+(?=[A-ZÀ-Ý0-9\"'(\[])|\n{2,}|\n(?=\s*(?:[-*•]|\d+[.)]|#|\|))")


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Split into sentence-like spans; returns (start, end) char offsets.

    Paragraph breaks, list items, table rows and headings also end a "sentence",
    because PDFs converted to Markdown have many units without final punctuation.
    A colon does NOT end a sentence: v1 split on ":" and cut "Investissement Total :"
    away from "10 MDT" (q18). The old results are kept as semantic_v1 and sentence_window_v1.
    """
    spans, pos = [], 0
    for m in _SENT.finditer(text):
        if text[pos:m.start()].strip():
            spans.append((pos, m.start()))
        pos = m.end()
    if text[pos:].strip():
        spans.append((pos, len(text)))
    return spans

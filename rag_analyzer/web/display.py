"""How a passage is shown on the demo page. Display only.

Retrieval, the LLM and every experiment keep using the raw chunk text; this
module only decides what the audience reads:

    clean()        drop the markup left by the PDF-to-Markdown conversion
                   (<mark>, <br>, <sup>, ## headings, **bold**, table pipes)
    highlight()    split the cleaned text into segments, marking the evidence
                   quote ("proof") and the words of the question ("term")
    snippet()      the window worth showing: around the evidence if there is
                   one, else where the question's words are densest
    badges()       "dense#1 bm25#3 -> rerank=1.00" as readable labels
    short_title()  a short document name instead of the full PDF path
"""

import re
import unicodedata
from pathlib import PurePosixPath

from ..text import _TAGS, bm25_tokens, strip_accents

# ------------------------------------------------------------------ cleaning

_BR = re.compile(r"<br\s*/?>", re.I)
_TABLE_RULE = re.compile(r"\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?")
_EMPH = re.compile(r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])")


def clean(text: str) -> str:
    """Plain, readable text: tags removed (their content kept), Markdown marks removed."""
    t = _BR.sub(" ", text)
    t = _TAGS.sub("", t)  # keeps the inner text of <mark>, <u>, <sup>; drops page-marker comments
    lines = []
    for line in t.splitlines():
        s = line.strip()
        if _TABLE_RULE.fullmatch(s):
            continue  # |---|---| separator rows
        s = re.sub(r"^#{1,6}\s*", "", s)
        s = re.sub(r"^[-*+]\s+", "• ", s)
        s = s.replace("**", "").replace("__", "")
        s = _EMPH.sub(r"\1", s)
        if s.startswith("|") or s.endswith("|"):
            s = " · ".join(c.strip() for c in s.strip("|").split("|") if c.strip())
        lines.append(s)
    t = "\n".join(lines)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return re.sub(r"\n{2,}", "\n", t).strip()  # one line per paragraph: compact on screen


# ------------------------------------------------------------------ locating text

# Same rules as text.normalize_for_match, applied character by character so a match
# in the normalised string can be mapped back to a position in the cleaned text.
_DROP = set("*_`#|>-–—·•") | {" ", "\t", "\n", "\r", " ", " "}
_QUOTES = {"’": "'", "‘": "'", "“": '"', "”": '"'}


def _normalised_with_map(text: str) -> tuple[str, list[int]]:
    out, where = [], []
    for i, ch in enumerate(text):
        for c in strip_accents(_QUOTES.get(ch, ch).lower()):
            if c in _DROP or c.isspace() or unicodedata.combining(c):
                continue
            out.append(c)
            where.append(i)
    return "".join(out), where


def find_evidence(text: str, evidence: list[str]) -> tuple[int, int] | None:
    """(start, end) of the first evidence quote in `text`; quotes are already normalised."""
    norm, where = _normalised_with_map(text)
    for e in evidence:
        k = norm.find(e) if e else -1
        if k >= 0:
            return where[k], where[k + len(e) - 1] + 1
    return None


def query_terms(*queries: str) -> set[str]:
    """Content words of the question (and its rewrites), lowercase and accent-free."""
    return {t for q in queries if q for t in bm25_tokens(q) if len(t) > 2 or t.isdigit()}


def _term_spans(text: str, terms: set[str]) -> list[tuple[int, int]]:
    spans = []
    for m in re.finditer(r"\w+", text):
        w = strip_accents(m.group().lower())
        if w in terms or (len(w) >= 6 and any(len(t) >= 6 and w[:6] == t[:6] for t in terms)):
            spans.append((m.start(), m.end()))
    return spans


# ------------------------------------------------------------------ segments

def highlight(text: str, proof: tuple[int, int] | None, terms: set[str]) -> list[dict]:
    """Split `text` into [{"t": str, "hl": None | "proof" | "term"}], in order."""
    marks = [(a, b, "term") for a, b in _term_spans(text, terms)
             if not (proof and a < proof[1] and b > proof[0])]
    if proof:
        marks.append((proof[0], proof[1], "proof"))
    marks.sort()
    segs, pos = [], 0
    for a, b, kind in marks:
        if a > pos:
            segs.append({"t": text[pos:a], "hl": None})
        segs.append({"t": text[a:b], "hl": kind})
        pos = b
    if pos < len(text):
        segs.append({"t": text[pos:], "hl": None})
    return segs


def _clip(segs: list[dict], start: int, end: int) -> list[dict]:
    out, pos = [], 0
    for s in segs:
        a, b = pos, pos + len(s["t"])
        pos = b
        if b <= start or a >= end:
            continue
        out.append({"t": s["t"][max(start - a, 0):len(s["t"]) - max(b - end, 0)], "hl": s["hl"]})
    return out


def _window(text: str, proof, spans, width: int) -> tuple[int, int]:
    if len(text) <= width:
        return 0, len(text)
    if proof:
        mid = (proof[0] + proof[1]) // 2
        start = max(0, min(mid - width // 2, proof[0] - 40))
    elif spans:  # where the question's words are densest
        best, start = -1, 0
        for a, _ in spans:
            n = sum(1 for x, _ in spans if a <= x < a + width)
            if n > best:
                best, start = n, max(0, a - 60)
    else:
        return 0, width
    start = min(start, len(text) - width)
    # Begin on a sentence or line start if one is close, else on a word boundary.
    cut = max(text.rfind(". ", max(0, start - 120), start), text.rfind("\n", max(0, start - 120), start))
    if cut >= 0:
        start = cut + 1
    elif start > 0:
        sp = text.find(" ", start)
        start = sp + 1 if 0 <= sp < start + 30 else start
    end = min(len(text), start + width)
    if end < len(text):
        sp = text.rfind(" ", start, end)
        end = sp if sp > start + width // 2 else end
    return start, end


def snippet(text: str, proof, terms: set[str], width: int) -> dict:
    """The full highlighted text plus the window worth showing first."""
    segs = highlight(text, proof, terms)
    a, b = _window(text, proof, _term_spans(text, terms), width)
    short = _clip(segs, a, b)
    if short:
        short[0]["t"] = short[0]["t"].lstrip()
        short[-1]["t"] = short[-1]["t"].rstrip()
    return {"snippet": short, "full": segs, "cut_before": a > 0, "cut_after": b < len(text)}


# ------------------------------------------------------------------ labels

_LABELS = {"dense": "Dense", "bm25": "BM25", "tfidf": "TF-IDF", "rerank": "Reranker", "rrf": "RRF"}
_SCORE_LABELS = {"dense": "Cosinus", "bm25": "Score BM25", "tfidf": "Score TF-IDF", "rerank": "Reranker"}


def _fr_number(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def badges(why: str) -> list[dict]:
    """'dense#1 bm25#3 -> rerank=1.00' -> [{label: Dense, value: 1er}, {BM25, 3e}, {Reranker, 1,00}]."""
    out = []
    for name, rank in re.findall(r"(\w+)#(\d+)", why):
        n = int(rank)
        out.append({"label": _LABELS.get(name, name), "value": "1er" if n == 1 else f"{n}e", "kind": "rank"})
    for name, score in re.findall(r"(\w+)=(-?[\d.]+)", why):
        out.append({"label": _SCORE_LABELS.get(name, name), "value": _fr_number(float(score)), "kind": "score"})
    return out


def short_title(source: str, limit: int = 64) -> tuple[str, str]:
    """('Water Salinity/an-assessment-of-...pdf') -> ('An assessment of …', 'Water Salinity')."""
    p = PurePosixPath(source)
    name = re.sub(r"[_\-]+", " ", p.stem)
    name = re.sub(r"\s+", " ", name).strip()
    name = name[:1].upper() + name[1:]
    if len(name) > limit:
        name = name[:limit].rsplit(" ", 1)[0] + " …"
    folder = str(p.parent) if str(p.parent) != "." else ""
    return name, folder

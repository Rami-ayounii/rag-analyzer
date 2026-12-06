"""Load the ingested corpus (data/corpus/*.md + manifest) and the question set."""

import json
import re
from functools import lru_cache
from pathlib import Path

import yaml

from .schema import Document

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "manifest.json"
QUESTIONS = ROOT / "questions.yaml"
STORE = ROOT / "store"

_PAGE = re.compile(r"<!-- page: (\d+) -->\n*")


def _parse(md: str) -> tuple[str, list[int]]:
    """Remove page markers, remembering where each page starts in the clean text."""
    out, starts, pos = [], [], 0
    for m in _PAGE.finditer(md):
        out.append(md[pos:m.start()])
        starts.append(sum(len(p) for p in out))
        pos = m.end()
    out.append(md[pos:])
    return "".join(out), starts or [0]


@lru_cache(maxsize=1)
def load_corpus() -> tuple[Document, ...]:
    docs = []
    for entry in json.loads(MANIFEST.read_text(encoding="utf-8")):
        if entry["status"] != "kept":
            continue
        md = (ROOT / entry["corpus_file"]).read_text(encoding="utf-8")
        text, starts = _parse(md)
        docs.append(Document(
            doc_id=entry["doc_id"],
            source=entry["source"],
            domain=entry["source"].split("/")[0] if "/" in entry["source"] else "(root)",
            text=text,
            page_starts=starts,
            language=entry.get("language", "unknown"),
        ))
    return tuple(docs)


def docs_by_id() -> dict[str, Document]:
    return {d.doc_id: d for d in load_corpus()}


def load_questions() -> list[dict]:
    qs = yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))
    for q in qs:
        for key in ("evidence", "source_doc"):
            if isinstance(q.get(key), str):
                q[key] = [q[key]]
    return qs

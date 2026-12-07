"""Demo web interface: a small FastAPI server and one static page.

    python -m rag_analyzer.web            # then open http://127.0.0.1:8000

Endpoints
    GET  /api/status    GPU name, whether the models are loaded
    GET  /api/presets   the golden-set questions (for the question picker)
    POST /api/warmup    load bge-m3 + reranker once, before the audience is watching
    POST /api/compare   retrieval only (no LLM): BM25 vs dense vs hybrid + rerank
    POST /api/ask       full pipeline: steps, passages sent to the LLM, cited answer

Only listens on 127.0.0.1. Document text and LLM output are returned as plain
JSON strings; the page inserts them with textContent, never as HTML.
"""

import threading
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ..corpus import docs_by_id, load_questions
from ..pipelines import PIPELINES
from ..retrieval import Retriever
from ..text import normalize_for_match
from . import display

STATIC = Path(__file__).parent / "static"
COMPARE_MODES = [("bm25", "BM25"), ("dense", "Dense (bge-m3)"), ("hybrid_rerank", "Hybride + rerank")]
CHUNKERS = ["recursive_512", "structure", "fixed_512", "fixed_256", "fixed_1024", "semantic", "parent_child"]
RETRIEVERS = ["hybrid_rerank", "hybrid", "dense", "bm25"]

app = FastAPI(title="RAG Analyzer")
_gpu_lock = threading.Lock()  # one request at a time on the GPU (and on the LLM quota)
_state = {"warm": False}


@lru_cache(maxsize=None)
def _retriever(chunker: str, mode: str) -> Retriever:
    return Retriever(chunker, mode)


def _questions() -> dict[str, dict]:
    return {q["id"]: q for q in load_questions()}


def _evidence(qid: str | None) -> list[str]:
    q = _questions().get(qid or "")
    return [normalize_for_match(e) for e in (q or {}).get("evidence") or []]


def _passage(r, evidence: list[str], terms: set[str], width: int) -> dict:
    """One passage as the page shows it: cleaned text, the useful window, readable labels."""
    doc = docs_by_id()[r.chunk.doc_id]
    raw = r.chunk.llm_text
    is_evidence = bool(evidence) and any(e in normalize_for_match(raw) for e in evidence)
    text = display.clean(raw)
    proof = display.find_evidence(text, evidence) if is_evidence else None
    title, folder = display.short_title(doc.source)
    return {"rank": r.rank, "source": doc.source, "title": title, "folder": folder, "page": r.chunk.page,
            "why": r.why, "badges": display.badges(r.why), "score": round(float(r.score), 4),
            "evidence": is_evidence, **display.snippet(text, proof, terms, width)}


# ------------------------------------------------------------------ API

class CompareIn(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    qid: str | None = None
    chunker: str = "recursive_512"
    k: int = Field(default=5, ge=1, le=10)


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    qid: str | None = None
    pipeline: str = "rewrite"
    chunker: str = "structure"
    retriever: str = "hybrid_rerank"


def _check(value: str, allowed: list[str], what: str) -> None:
    if value not in allowed:
        raise HTTPException(400, f"{what} inconnu : {value}. Valeurs possibles : {', '.join(allowed)}")


@app.get("/api/status")
def status():
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {"gpu": gpu, "warm": _state["warm"]}


@app.get("/api/presets")
def presets():
    return [{"id": q["id"], "question": q["question"], "category": q["category"],
             "language": q.get("language"), "answer": q.get("answer")} for q in load_questions()]


@app.get("/api/options")
def options():
    return {"chunkers": CHUNKERS, "retrievers": RETRIEVERS, "pipelines": list(PIPELINES)}


@app.post("/api/warmup")
def warmup():
    with _gpu_lock:
        for chunker in ("recursive_512", "structure"):
            for mode, _ in COMPARE_MODES:
                _retriever(chunker, mode).search("warmup", k=1)
        _state["warm"] = True
    return {"warm": True}


@app.post("/api/compare")
def compare(body: CompareIn):
    _check(body.chunker, CHUNKERS, "Découpage")
    evidence = _evidence(body.qid)
    terms = display.query_terms(body.question)
    columns = []
    with _gpu_lock:
        for mode, label in COMPARE_MODES:
            results = _retriever(body.chunker, mode).search(body.question, k=20)
            passages = [_passage(r, evidence, terms, width=320) for r in results]
            ev_rank = next((p["rank"] for p in passages if p["evidence"]), None)
            columns.append({"mode": mode, "label": label, "evidence_rank": ev_rank,
                            "passages": passages[:body.k]})
    return {"has_evidence": bool(evidence), "chunker": body.chunker, "columns": columns}


@app.post("/api/ask")
def ask(body: AskIn):
    _check(body.pipeline, list(PIPELINES), "Pipeline")
    _check(body.chunker, CHUNKERS, "Découpage")
    _check(body.retriever, RETRIEVERS, "Recherche")
    from ..llm import DailyLimit, available
    if not available():
        raise HTTPException(503, "Aucune clé d'API LLM dans .env : ajoutez GROQ_API_KEY puis relancez le serveur.")
    evidence = _evidence(body.qid)
    with _gpu_lock:
        try:
            tr = PIPELINES[body.pipeline](body.question, _retriever(body.chunker, body.retriever))
        except DailyLimit as e:
            raise HTTPException(429, f"Quota quotidien du LLM atteint. Les questions déjà posées restent en cache. ({e})")
        except Exception as e:  # network / provider errors: tell the presenter what failed
            raise HTTPException(502, f"Le fournisseur LLM a renvoyé une erreur : {type(e).__name__}: {e}")
    steps = []
    for s in tr["steps"]:
        if "query" in s:
            steps.append({"kind": "search", "stage": s["stage"], "text": s["query"], "ms": round(s["latency"] * 1000)})
        else:
            steps.append({"kind": "llm", "stage": s["stage"], "text": s["output"].strip(),
                          "seconds": s["latency"], "tokens_in": s["tokens_in"], "tokens_out": s["tokens_out"]})
    answer = tr["answer"].strip()
    # Highlight the words of the question and of its rewrites (which add the other language).
    terms = display.query_terms(body.question, *(s["text"] for s in steps if s["kind"] == "search"))
    return {"answer": answer, "abstained": "cannot answer" in answer.lower(),
            "steps": steps, "passages": [_passage(r, evidence, terms, width=460) for r in tr["context_results"]],
            "llm_calls": tr["llm_calls"], "tokens_in": tr["tokens_in"], "tokens_out": tr["tokens_out"],
            "has_evidence": bool(evidence),
            "reference": (_questions().get(body.qid or "") or {}).get("answer")}


# ------------------------------------------------------------------ page

@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/static/{name}")
def static(name: str):
    path = (STATIC / name).resolve()
    if path.parent != STATIC.resolve() or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)

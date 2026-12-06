"""Collect retrieval + generation results into one compact JSON for the results page.

    python -m rag_analyzer.report_data  ->  store/results/report_data.json
"""

import json

import numpy as np

from .chunking import get_chunks
from .corpus import docs_by_id, load_questions
from .run import RESULTS
from .text import normalize_for_match


def main():
    qs = load_questions()
    docs = docs_by_id()
    ret = json.loads((RESULTS / "retrieval.json").read_text(encoding="utf-8"))
    gen_path = RESULTS / "generation.json"
    gen = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.exists() else {}
    ev_norm = {q["id"]: [normalize_for_match(e) for e in q.get("evidence") or []] for q in qs}
    src = {q["id"]: set(q.get("source_doc") or []) for q in qs}

    def mark(qid, doc_id, rank, ev_ranks):
        # The stored preview is truncated, so use the ranks computed on the full chunk text.
        if rank in (ev_ranks or []):
            return "E"
        return "d" if docs[doc_id].source in src[qid] else ""

    def short(doc_id):
        s = docs[doc_id].source
        return s.rsplit("/", 1)[-1].rsplit(".", 1)[0][:48]

    # chunker stats + evidence reachability
    chunkers = {}
    for name in sorted({v["chunker"] for v in ret.values()}):
        cs = get_chunks(name, verbose=False)
        toks = np.array([c.n_tokens for c in cs])
        texts = [normalize_for_match(c.llm_text) for c in cs]
        unreach = sorted({q["id"] for q in qs for e in ev_norm[q["id"]] if not any(e in t for t in texts)})
        ctx_toks = np.array([len(c.llm_text) for c in cs]) / 4
        chunkers[name] = {"n": len(cs), "mean_tok": round(float(toks.mean())), "p50_tok": round(float(np.median(toks))),
                          "max_tok": int(toks.max()), "unreachable": unreach,
                          "llm_tok": round(float(ctx_toks.mean()))}

    retrieval = {}
    for key, v in ret.items():
        rows = {}
        for m in v["questions"]:
            r = {k: m.get(k) for k in ("first_rank", "full_rank", "budget_hit", "doc_rank", "n_context",
                                       "context_tokens", "coverage", "evidence_ranks")}
            r["top"] = [{"rank": t["rank"], "doc": short(t["doc_id"]), "page": t["page"], "why": t["why"],
                         "mark": mark(m["id"], t["doc_id"], t["rank"], m.get("evidence_ranks")),
                         "text": " ".join(t["text"].split())[:420]} for t in m["top"][:5]]
            rows[m["id"]] = r
        retrieval[key] = {"chunker": v["chunker"], "retriever": v["retriever"], "summary": v["summary"], "q": rows}

    generation = {}
    for name, v in gen.items():
        rows = {}
        for r in v["questions"]:
            steps = []
            for s in r["steps"]:
                st = {"stage": s["stage"]}
                if "query" in s:
                    st["query"] = s["query"][:600]
                    st["top"] = [(short(cid.split("#")[0]) if cid.split("#")[0] in docs else cid, sc) for cid, sc in s["top"][:3]]
                if "output" in s and s["stage"] != "answer":
                    st["output"] = s["output"][:900]
                if "tokens_in" in s:
                    st["tok"] = [s["tokens_in"], s["tokens_out"]]
                steps.append(st)
            rows[r["id"]] = {
                "answer": r["answer"], "judge": r["judge"], "calls": r["llm_calls"],
                "tok_in": r["tokens_in"], "tok_out": r["tokens_out"], "latency": r["latency"],
                "context": [{"doc": short(c.split("#")[0]), "id": c} for c in r["context"]],
                "first_rank": r["retrieval"].get("first_rank"), "budget_hit": r["retrieval"].get("budget_hit"),
                "coverage": r["retrieval"].get("coverage"), "steps": steps,
            }
        generation[name] = {"chunker": v["chunker"], "retriever": v["retriever"], "pipeline": v["pipeline"], "q": rows}

    questions = [{k: q.get(k) for k in ("id", "question", "answer", "evidence", "category", "language",
                                         "source_doc", "expected_domains", "rubric")} for q in qs]
    out = {"questions": questions, "chunkers": chunkers, "retrieval": retrieval, "generation": generation,
           "corpus": {"docs": len(docs), "tokens": 493450}}
    path = RESULTS / "report_data.json"
    path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{path} {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

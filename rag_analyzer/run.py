"""Experiment runner.

    python -m rag_analyzer.run retrieval              # every chunker x retriever, no LLM needed
    python -m rag_analyzer.run preprocessing          # TF-IDF / BM25 x preprocessing variants (NLP Ch. II)
    python -m rag_analyzer.run nlg                    # BLEU / ROUGE / BERTScore vs LLM judge (NLP Ch. VI)
    python -m rag_analyzer.run embeddings             # Word2Vec vs raw BERT vs bge-m3 (NLP Ch. II / VI)
    python -m rag_analyzer.run generation             # selected end-to-end configs (needs API key)
    python -m rag_analyzer.run generation --only q01,q05

Results go to store/results/*.json; report.py turns them into the results page.
"""

import argparse
import json
import time

from functools import lru_cache

from .corpus import STORE, docs_by_id, load_questions
from .encoders import anisotropy
from .evaluate import score_retrieval, summarize
from .preprocess import VARIANTS
from .retrieval import Retriever, chunk_terms

RESULTS = STORE / "results"

CHUNKERS = ["fixed_256", "fixed_512", "fixed_1024", "recursive_512", "structure",
            "semantic", "parent_child", "sentence_window"]
RETRIEVERS = ["dense", "bm25", "hybrid", "hybrid_rerank"]


def _result_row(r):
    c = r.chunk
    return {"rank": r.rank, "chunk_id": c.chunk_id, "doc_id": c.doc_id, "page": c.page,
            "score": round(r.score, 4), "why": r.why, "tokens": c.n_tokens,
            "text": c.text[:600], "llm_text_tokens": len(c.llm_text) // 4}


def run_retrieval(chunkers=CHUNKERS, retrievers=RETRIEVERS, out_name: str = "retrieval.json") -> dict:
    qs = load_questions()
    path = RESULTS / out_name
    out = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}  # merge with earlier runs
    for ch in chunkers:
        for mode in retrievers:
            t = time.time()
            ret = Retriever(ch, mode)
            per_q = []
            for q in qs:
                t_q = time.time()
                res = ret.search(q["question"], k=20)
                m = score_retrieval(q, res)
                m.update(id=q["id"], category=q["category"], latency=round(time.time() - t_q, 3),
                         top=[_result_row(r) for r in res[:10]])
                per_q.append(m)
            s = summarize(per_q)
            s.update(n_chunks=len(ret.chunks), seconds=round(time.time() - t, 1))
            if ret._dense is not None:  # how spread out the chunk vectors are (static vs contextual)
                s["anisotropy"] = round(anisotropy(ret._dense.vectors), 4)
            cross = [m for m in per_q if m["id"] in crosslingual_ids() and "mrr" in m]
            if cross:  # question language != source document language
                s["crosslingual_n"] = len(cross)
                s["crosslingual_hit@5"] = sum(m["hit@5"] for m in cross) / len(cross)
                s["crosslingual_mrr"] = sum(m["mrr"] for m in cross) / len(cross)
            if ret.variant:  # vocabulary statistics: what each preprocessing step does to the index
                terms = chunk_terms(ch, ret.variant)
                s.update(vocab_size=len({w for d in terms for w in d}),
                         avg_terms_per_chunk=round(sum(map(len, terms)) / len(terms), 1))
            out[ret.name] = {"chunker": ch, "retriever": mode, "variant": ret.variant,
                             "summary": s, "questions": per_q}
            print(f"{ret.name:32s} hit@5={s['hit@5']:.2f} mrr={s['mrr']:.2f} "
                  f"budget={s['budget_hit']:.2f} cov={s.get('synthesis_coverage', 0):.2f}  ({s['seconds']}s)",
                  flush=True)
            RESULTS.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


# Preprocessing ablation (NLP course Ch. II): each lexical retriever x each variant,
# on the baseline chunker and the two best chunkers from the retrieval grid.
PREPROC_CHUNKERS = ["fixed_512", "recursive_512", "structure"]
PREPROC_RETRIEVERS = [f"{kind}@{v}" for kind in ("tfidf", "bm25") for v in VARIANTS]


def run_preprocessing(chunkers=PREPROC_CHUNKERS, retrievers=PREPROC_RETRIEVERS) -> dict:
    return run_retrieval(chunkers, retrievers, out_name="preprocessing.json")


# Static vs contextual embeddings (NLP course Ch. II and VI): every encoder on two chunkers.
# fixed_256 keeps every chunk under BERT's 512-token limit; recursive_512 is the best chunker.
EMB_CHUNKERS = ["fixed_256", "recursive_512"]
EMB_RETRIEVERS = ["bm25", "dense:w2v-mean", "dense:w2v-idf", "dense:mbert-cls", "dense:mbert-mean", "dense"]


def run_embeddings(chunkers=EMB_CHUNKERS, retrievers=EMB_RETRIEVERS) -> dict:
    return run_retrieval(chunkers, retrievers, out_name="embeddings.json")


@lru_cache(maxsize=1)
def crosslingual_ids() -> frozenset:
    """Questions asked in a different language from their source document(s)."""
    lang_of = {d.source: d.language for d in docs_by_id().values()}
    out = set()
    for q in load_questions():
        src = q.get("source_doc") or []
        src = [src] if isinstance(src, str) else src
        if src and all(lang_of.get(s) not in (None, q.get("language")) for s in src):
            out.add(q["id"])
    return frozenset(out)


# End-to-end configurations: change one thing at a time from the baseline.
GENERATION_CONFIGS = [
    # (name, chunker, retriever, pipeline)
    ("baseline", "fixed_512", "dense", "naive"),
    ("best_chunker", None, "dense", "naive"),          # None = filled from retrieval results
    ("hybrid_rerank", None, "hybrid_rerank", "naive"),
    ("rewrite", None, "hybrid_rerank", "rewrite"),
    ("multiquery", None, "hybrid_rerank", "multiquery"),
    ("hyde", None, "hybrid_rerank", "hyde"),
    ("agentic", None, "hybrid_rerank", "agentic"),
]


def best_chunker() -> str:
    data = json.loads((RESULTS / "retrieval.json").read_text(encoding="utf-8"))
    dense = {v["chunker"]: v["summary"] for v in data.values() if v["retriever"] == "dense"}
    return max(dense, key=lambda c: (dense[c]["budget_hit"], dense[c]["mrr"]))


def run_generation(only: list[str] | None = None, configs: list[str] | None = None) -> dict:
    from .judge import judge
    from .pipelines import PIPELINES

    qs = [q for q in load_questions() if not only or q["id"] in only]
    best = best_chunker()
    path = RESULTS / "generation.json"
    out = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for name, ch, mode, pipe in GENERATION_CONFIGS:
        if configs and name not in configs:
            continue
        ch = ch or best
        ret = Retriever(ch, mode)
        rows = {r["id"]: r for r in out.get(name, {}).get("questions", [])}
        for q in qs:
            tr = PIPELINES[pipe](q["question"], ret)
            ctx = tr.pop("context_results")
            ctx_scored = [type(c)(c.chunk, c.score, i, c.why) for i, c in enumerate(ctx, 1)]
            m = score_retrieval(q, ctx_scored, budget=10 ** 6)  # context already packed
            j = judge(q, tr["answer"])
            rows[q["id"]] = {"id": q["id"], "category": q["category"], **tr, "retrieval": m, "judge": j,
                             "context_docs": sorted({c.chunk.doc_id for c in ctx})}
            print(f"{name:14s} {q['id']} {j['label']:12s} calls={tr['llm_calls']} tok={tr['tokens_in']}", flush=True)
            out[name] = {"chunker": ch, "retriever": mode, "pipeline": pipe,
                         "questions": [rows[k] for k in sorted(rows)]}
            RESULTS.mkdir(parents=True, exist_ok=True)  # save after every question: resumable
            path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def run_nlg() -> dict:
    """BLEU / ROUGE / BERTScore on the saved answers (no LLM call), compared with the judge."""
    from .nlg import METRICS, score_generation

    gen = json.loads((RESULTS / "generation.json").read_text(encoding="utf-8"))
    out = score_generation(gen, {q["id"]: q for q in load_questions()})
    (RESULTS / "nlg.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(out['rows'])} answers scored. BERTScore baseline (unrelated pairs): "
          + ", ".join(f"{k}={v:.3f}" for k, v in out["bertscore_baseline"].items()))
    print(f"\n{'metric':11s} {'mean':>6s} {'spearman':>9s} {'AUC':>6s}   (vs LLM judge)")
    for m, a in out["agreement"].items():
        print(f"{m:11s} {a['mean']:6.3f} {a['spearman']:9.3f} {a['auc_correct']:6.3f}")
    print(f"\n{'config':14s} {'n':>3s} {'judge':>6s} " + " ".join(f"{m:>8s}" for m in METRICS))
    for c, s in out["per_config"].items():
        print(f"{c:14s} {s['n']:3d} {s['judge']:6.3f} " + " ".join(f"{s[m]:8.3f}" for m in METRICS))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["retrieval", "preprocessing", "embeddings", "generation", "nlg"])
    ap.add_argument("--only", help="comma-separated question ids")
    ap.add_argument("--configs", help="comma-separated generation config names")
    ap.add_argument("--chunkers")
    ap.add_argument("--retrievers")
    a = ap.parse_args()
    if a.what == "retrieval":
        run_retrieval(a.chunkers.split(",") if a.chunkers else CHUNKERS,
                      a.retrievers.split(",") if a.retrievers else RETRIEVERS)
    elif a.what == "nlg":
        run_nlg()
    elif a.what == "embeddings":
        run_embeddings(a.chunkers.split(",") if a.chunkers else EMB_CHUNKERS,
                       a.retrievers.split(",") if a.retrievers else EMB_RETRIEVERS)
    elif a.what == "preprocessing":
        run_preprocessing(a.chunkers.split(",") if a.chunkers else PREPROC_CHUNKERS,
                          a.retrievers.split(",") if a.retrievers else PREPROC_RETRIEVERS)
    else:
        from .llm import DailyLimit
        try:
            run_generation(a.only.split(",") if a.only else None, a.configs.split(",") if a.configs else None)
        except DailyLimit as e:
            print(f"\nSTOPPED: {e}")
    # Results are already on disk. Skip interpreter teardown, which can hang on
    # Windows while CUDA / tokenizer threads shut down.
    import os
    import sys
    sys.stdout.flush()
    os._exit(0)

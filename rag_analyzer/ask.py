"""Live demo: ask one question and watch the pipeline work.

    python -m rag_analyzer.ask "Quel est le coût total du projet ?"
    python -m rag_analyzer.ask "..." --pipeline naive --chunker recursive_512 --retriever bm25

Default = the best configuration from the experiments: structure chunking,
hybrid BM25 + bge-m3 with RRF, cross-encoder reranking, LLM query rewriting.
Prints each pipeline step, the passages sent to the LLM (source, page, score
trail), and the cited answer.
"""

import argparse
import os
import re
import sys

# PDF text and LLM output are untrusted: drop terminal control characters (ANSI escape
# sequences start with \x1b) so a document cannot rewrite what the terminal shows.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def safe(text: str) -> str:
    return _CONTROL.sub("", text)

from .corpus import docs_by_id
from .pipelines import PIPELINES
from .retrieval import Retriever


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--pipeline", default="rewrite", choices=list(PIPELINES))
    ap.add_argument("--chunker", default="structure")
    ap.add_argument("--retriever", default="hybrid_rerank")
    a = ap.parse_args()

    ret = Retriever(a.chunker, a.retriever)
    tr = PIPELINES[a.pipeline](a.question, ret)
    docs = docs_by_id()

    print(f"\n=== {a.pipeline} | {ret.name} ===\n")
    for s in tr["steps"]:
        if "query" in s:
            print(f"[{s['stage']}] search: {s['query']!r}  ({s['latency'] * 1000:.0f} ms)")
        else:
            print(f"[{s['stage']}] LLM: {s['output'].strip()[:200]!r}  ({s['latency']:.1f} s)")

    print("\n--- passages sent to the LLM ---")
    for i, r in enumerate(tr["context_results"], 1):
        text = safe(" ".join(r.chunk.text.split()))[:220]
        print(f"[{i}] {safe(docs[r.chunk.doc_id].source)}, p. {r.chunk.page}   ({r.why})\n    {text}...")

    print(f"\n--- answer ({tr['llm_calls']} LLM calls, {tr['tokens_in']} tokens in, {tr['latency']} s) ---")
    print(safe(tr["answer"]))
    sys.stdout.flush()
    os._exit(0)  # skip interpreter teardown, which can hang on Windows with CUDA threads (as in run.py)


if __name__ == "__main__":
    main()

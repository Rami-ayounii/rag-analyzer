"""Side-by-side view of what each strategy retrieved for one question.

    python -m rag_analyzer.compare q07
    python -m rag_analyzer.compare q07 --configs fixed_512+dense,structure+hybrid_rerank

Marks: [E] chunk holds the evidence quote, [d] right document but not the
passage, [ ] unrelated document.
"""

import argparse
import json

from .corpus import docs_by_id, load_questions
from .run import RESULTS
from .text import normalize_for_match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qid")
    ap.add_argument("--configs")
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args()
    q = next(q for q in load_questions() if q["id"] == a.qid)
    data = json.loads((RESULTS / "retrieval.json").read_text(encoding="utf-8"))
    docs = docs_by_id()
    evs = [normalize_for_match(e) for e in q.get("evidence") or []]
    sources = set(q.get("source_doc") or [])
    print(f"{q['id']} [{q['category']}] {q['question']}\n  answer: {q['answer']}\n  evidence: {q.get('evidence')}\n")
    names = a.configs.split(",") if a.configs else list(data)
    for name in names:
        row = next(r for r in data[name]["questions"] if r["id"] == a.qid)
        print(f"== {name}  first_rank={row.get('first_rank')}  budget_hit={row.get('budget_hit')}")
        for t in row["top"][:a.k]:
            mark = "E" if t["rank"] in (row.get("evidence_ranks") or []) else ("d" if docs[t["doc_id"]].source in sources else " ")
            snippet = " ".join(t["text"].split())[:110]
            print(f"  [{mark}] #{t['rank']} {t['doc_id'][:38]:38s} p{t['page']:<3} {t['why'][:40]:40s} {snippet}")
        print()


if __name__ == "__main__":
    main()

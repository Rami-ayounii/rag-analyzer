"""Retrieval scoring against the evidence quotes in questions.yaml.

A retrieved chunk "contains" an evidence quote if the normalised quote is a
substring of the normalised chunk text (see text.normalize_for_match). This is
independent of the chunker, so every strategy is judged by the same rule.

Metrics per question (answerable ones):
  first_rank   rank of the first chunk holding ANY evidence quote (None = not in top-K)
  full_rank    rank by which ALL evidence quotes have been seen (multi-passage questions)
  hit@k        full_rank <= k
  mrr          1 / first_rank
  budget_hit   all evidence inside the chunks that fit the LLM context budget
               (the fair metric: big chunks fill the budget with fewer, longer chunks)
  doc_rank     rank of the first chunk from the right source document,
               to tell "found the doc, missed the passage" from "missed the doc"
Synthesis questions: coverage = share of expected domains present in the budget context.
"""

from .corpus import docs_by_id
from .schema import RetrievedChunk
from .text import count_tokens, normalize_for_match

CONTEXT_BUDGET = 2000  # tokens of retrieved text sent to the LLM
KS = (1, 3, 5, 10)


def pack_budget(results: list[RetrievedChunk], budget: int = CONTEXT_BUDGET) -> list[RetrievedChunk]:
    """Take ranked chunks in order until the token budget is full.

    The first chunk is always taken (truncated later by the prompt if huge).
    A chunk that does not fit is skipped and smaller later ones may still fit.
    """
    out, used = [], 0
    for r in results:
        n = count_tokens(r.chunk.llm_text)
        if out and used + n > budget:
            continue
        out.append(r)
        used += n
    return out


def evidence_ranks(q: dict, results: list[RetrievedChunk]) -> list[int | None]:
    """For each evidence quote, the rank of the first chunk that contains it."""
    ranks = []
    for ev in q["evidence"]:
        e = normalize_for_match(ev)
        ranks.append(next((r.rank for r in results if e in normalize_for_match(r.chunk.llm_text)), None))
    return ranks


def score_retrieval(q: dict, results: list[RetrievedChunk], budget: int = CONTEXT_BUDGET) -> dict:
    packed = pack_budget(results, budget)
    docs = docs_by_id()
    out = {"n_context": len(packed), "context_tokens": sum(count_tokens(r.chunk.llm_text) for r in packed)}

    if q["category"] == "synthesis":
        domains = {docs[r.chunk.doc_id].domain for r in packed}
        exp = q.get("expected_domains") or []
        out["coverage"] = sum(d in domains for d in exp) / len(exp) if exp else None
        out["domains"] = sorted(domains)
        return out
    if not q.get("evidence"):
        return out  # unanswerable: nothing to find

    ranks = evidence_ranks(q, results)
    found = [r for r in ranks if r is not None]
    first = min(found) if found else None
    full = max(ranks) if all(r is not None for r in ranks) else None
    sources = set(q["source_doc"] or [])
    doc_rank = next((r.rank for r in results if docs[r.chunk.doc_id].source in sources), None)
    budget_ranks = {r.rank for r in packed}
    out.update(
        first_rank=first,
        full_rank=full,
        evidence_ranks=ranks,
        mrr=1 / first if first else 0.0,
        doc_rank=doc_rank,
        budget_hit=bool(full and all(r in budget_ranks for r in ranks)),
        **{f"hit@{k}": bool(full and full <= k) for k in KS},
    )
    return out


def summarize(per_q: list[dict]) -> dict:
    """Average the per-question metrics over answerable (and synthesis) questions."""
    ans = [m for m in per_q if "mrr" in m]
    syn = [m for m in per_q if m.get("coverage") is not None]
    s = {"n": len(ans)}
    if ans:
        for k in KS:
            s[f"hit@{k}"] = sum(m[f"hit@{k}"] for m in ans) / len(ans)
        s["mrr"] = sum(m["mrr"] for m in ans) / len(ans)
        s["budget_hit"] = sum(m["budget_hit"] for m in ans) / len(ans)
        s["doc_hit@5"] = sum(bool(m["doc_rank"] and m["doc_rank"] <= 5) for m in ans) / len(ans)
        s["avg_context_chunks"] = sum(m["n_context"] for m in ans) / len(ans)
    if syn:
        s["synthesis_coverage"] = sum(m["coverage"] for m in syn) / len(syn)
    return s

"""RAG pipelines: what happens between the user's question and the answer.

    naive       question -> retrieve -> pack context -> LLM answer
    rewrite     LLM rewrites the question into a search query first
    multiquery  LLM writes 3 query variants (incl. other language); results fused with RRF
    hyde        LLM writes a fake answer passage; we search with THAT (answer-like text
                sits closer to real answer chunks in embedding space than a question does)
    agentic     LLM reads the context and decides: answer, or search again (max 3 rounds)

Every pipeline returns a trace: each stage with its inputs, outputs, LLM tokens
and timing. The trace is how you see *how* an answer happened.
"""

import time

from .evaluate import CONTEXT_BUDGET, pack_budget
from .llm import generate, parse_json
from .retrieval import Retriever, dedup_groups
from .retrieval.hybrid import rrf
from .schema import RetrievedChunk

PROMPT_VERSION = "v1"

ANSWER_SYSTEM = """You answer questions using ONLY the numbered context passages.
Rules:
- Cite the passages you use like [1] or [2][3].
- If the passages do not contain the answer, reply exactly: "I cannot answer from the documents." Do not guess and do not compute values the passages do not state.
- Answer in the language of the question. Be concise: 1-3 sentences for factual questions."""


def format_context(chunks: list[RetrievedChunk]) -> str:
    from .corpus import docs_by_id
    docs = docs_by_id()
    parts = []
    for i, r in enumerate(chunks, 1):
        src = docs[r.chunk.doc_id].source
        parts.append(f"[{i}] (source: {src}, page {r.chunk.page})\n{r.chunk.llm_text}")
    return "\n\n".join(parts)


class Trace:
    def __init__(self, pipeline: str, question: str):
        self.d = {"pipeline": pipeline, "question": question, "steps": [], "llm_calls": 0,
                  "tokens_in": 0, "tokens_out": 0}
        self.t0 = time.time()

    def llm(self, stage: str, messages, **kw):
        r = generate(messages, **kw)
        self.d["llm_calls"] += 1
        self.d["tokens_in"] += r.tokens_in
        self.d["tokens_out"] += r.tokens_out
        self.d["steps"].append({"stage": stage, "output": r.text, "tokens_in": r.tokens_in,
                                "tokens_out": r.tokens_out, "latency": round(r.latency, 2)})
        return r.text

    def retrieve(self, stage: str, retriever: Retriever, query: str, k: int = 20):
        t = time.time()
        res = retriever.search(query, k)
        self.d["steps"].append({"stage": stage, "query": query, "latency": round(time.time() - t, 3),
                                "top": [(r.chunk.chunk_id, round(r.score, 4)) for r in res[:5]]})
        return res

    def finish(self, context: list[RetrievedChunk], answer: str) -> dict:
        self.d["context"] = [r.chunk.chunk_id for r in context]
        self.d["context_results"] = context  # kept in memory for scoring, dropped before saving
        self.d["answer"] = answer
        self.d["latency"] = round(time.time() - self.t0, 2)
        return self.d


def _answer(tr: Trace, question: str, context: list[RetrievedChunk]) -> str:
    msgs = [{"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": f"Context:\n\n{format_context(context)}\n\nQuestion: {question}"}]
    return tr.llm("answer", msgs, max_tokens=1500 if len(question) > 250 else 400)


def _renumber(results: list[RetrievedChunk]) -> list[RetrievedChunk]:
    return [RetrievedChunk(r.chunk, r.score, i, r.why) for i, r in enumerate(results, 1)]


# ---------------------------------------------------------------- pipelines

def naive(question: str, retriever: Retriever) -> dict:
    tr = Trace("naive", question)
    ctx = pack_budget(tr.retrieve("retrieve", retriever, question))
    return tr.finish(ctx, _answer(tr, question, ctx))


def rewrite(question: str, retriever: Retriever) -> dict:
    tr = Trace("rewrite", question)
    q2 = tr.llm("rewrite", f"""Rewrite this question as a search query for a document collection in French and English.
Keep every name, number and technical term. Add key synonyms. Output only the query on one line.

Question: {question}""", max_tokens=100).strip()
    ctx = pack_budget(tr.retrieve("retrieve", retriever, q2))
    return tr.finish(ctx, _answer(tr, question, ctx))


def multiquery(question: str, retriever: Retriever) -> dict:
    tr = Trace("multiquery", question)
    out = tr.llm("generate_queries", f"""Write 3 different search queries to find passages answering the question.
One must be in French and one in English; keep names and numbers. Return JSON: {{"queries": ["...", "...", "..."]}}

Question: {question}""", max_tokens=200, json_mode=True)
    queries = [question] + [q for q in parse_json(out).get("queries", [])[:3] if isinstance(q, str)]
    idx_of = {id(c): i for i, c in enumerate(retriever.chunks)}
    rankings = {}
    for i, q in enumerate(queries):  # the original question is always one of the queries
        res = tr.retrieve(f"retrieve_{i}", retriever, q, k=20)
        rankings[f"q{i}"] = [(idx_of[id(r.chunk)], r.score) for r in res]
    fused = rrf(rankings)  # chunks found by several query variants rise to the top
    ctx = pack_budget(dedup_groups(fused, retriever.chunks, 20))
    return tr.finish(ctx, _answer(tr, question, ctx))


def hyde(question: str, retriever: Retriever) -> dict:
    tr = Trace("hyde", question)
    fake = tr.llm("hypothetical_doc", f"""Write a short passage (3-4 sentences) that could appear in a technical report or
scientific article and that answers the question. Invent plausible specifics if needed; it will only be used for search.

Question: {question}""", max_tokens=250, temperature=0.0).strip()
    ctx = pack_budget(tr.retrieve("retrieve", retriever, fake))
    return tr.finish(ctx, _answer(tr, question, ctx))


def agentic(question: str, retriever: Retriever, max_rounds: int = 3) -> dict:
    """Iterative retrieval: the LLM inspects what it found and may search again.

    Each round adds new passages (up to the budget per round); the total
    context can grow to max_rounds * budget, which is the price of this method.
    """
    tr = Trace("agentic", question)
    context: list[RetrievedChunk] = []
    seen, query = set(), question
    for rnd in range(max_rounds):
        new = [r for r in tr.retrieve(f"retrieve_{rnd}", retriever, query) if r.chunk.group_id not in seen]
        new = pack_budget(new, CONTEXT_BUDGET if rnd == 0 else CONTEXT_BUDGET // 2)
        seen.update(r.chunk.group_id for r in new)
        context = _renumber(context + new)
        if rnd == max_rounds - 1:
            break
        out = tr.llm(f"decide_{rnd}", f"""You are researching a question with a search tool over a document collection (French and English).

Question: {question}

Passages found so far:
{format_context(context)}

Do the passages contain everything needed to answer the question fully?
Reply with JSON only:
{{"enough": true}}  or  {{"enough": false, "missing": "<what is missing>", "query": "<new search query for the missing part>"}}""",
                     max_tokens=150, json_mode=True)
        d = parse_json(out)
        if d.get("enough", True) or not d.get("query"):
            break
        query = d["query"]
    return tr.finish(context, _answer(tr, question, context))


PIPELINES = {"naive": naive, "rewrite": rewrite, "multiquery": multiquery, "hyde": hyde, "agentic": agentic}

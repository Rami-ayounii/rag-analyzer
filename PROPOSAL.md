# RAG Analyzer — Learning Project Proposal

**Goal:** learn chunking and RAG strategies technique by technique, by writing the code myself and testing every technique on my own documents and questions, ready for interviews in 3–5 days.
**Final deliverable:** a RAG analyzer that compares every technique I built, from cached results.
**Previous version:** `archive/rag_research_architecture_proposal.md` (research-grade, superseded).

---

## 1. Principles

1. **Understand every line.** No LangChain or LlamaIndex, and no vector database. Plain Python, numpy and dataclasses.
2. **One technique at a time.** Each technique goes through the same loop: concept → implement → test → run → compare → note.
3. **I write the core logic.** For each technique Claude provides the concept, the signature, the docstring and the tests. I write the body, and Claude reviews it.
4. **Questions only I can answer.** The evaluation uses my own documents and my own reference answers.
5. **Compute once.** Every chunk collection, embedding set and run is cached by its config hash. Comparisons read the cache only.
6. **Fair comparisons.** Change one variable at a time, and hold the context token budget fixed.

---

## 2. Corpus

- **Source:** `Projects 2025-2026/`, **PDFs only**.

| Step | Count |
|---|---|
| PDFs in folder | 52 |
| Image-only PDFs (< ~200 chars/page: `Product*.pdf`, `Startup/Pics/*.pdf`, one scanned microplastics PDF) | −7 skipped |
| Oversized outlier (`deuxieme_communication_nationale…ccnucc.pdf`, 372k chars ≈ 15% of corpus) | −1 excluded initially |
| **Kept** | **≈44 PDFs, ≈2.3M chars, ≈600k tokens** |

- **Languages:** mixed French and English, so the embedding model and reranker must be multilingual.
- **Ingestion:** `pymupdf4llm` converts each PDF to Markdown. Headings are kept for structure-aware chunking, and page numbers are kept for citations.
- **Manifest:** `data/manifest.json` lists every PDF as kept or skipped, with the reason. I review it before chunking.

---

## 3. Architecture

```mermaid
flowchart LR
    A[PDFs] --> B[ingest.py<br/>filter + to Markdown]
    B --> C[data/corpus/*.md]
    C --> D[chunking/*<br/>strategy X]
    D --> E[store/chunks]
    E --> F[embed.py<br/>bge-m3]
    F --> G[store/vectors]
    Q[questions.yaml] --> H[run.py]
    G --> H
    E --> H
    H --> I[pipelines/*<br/>query → retrieve → rerank → context → LLM]
    I --> J[store/runs/*.json]
    J --> K[evaluate.py]
    K --> L[compare.py / analysis.ipynb]
```

```
RAG analyzer/
  PROPOSAL.md
  questions.yaml            my questions + reference answers + evidence quotes
  rag_analyzer/
    ingest.py               PDF filter + Markdown conversion          (Claude)
    schema.py               Document, Chunk, RetrievedChunk, RunResult (Claude)
    chunking/               fixed, recursive, structure, semantic, parent_child   (ME)
    embed.py                bge-m3 wrapper + vector cache             (Claude, I read)
    retrieval/              dense (numpy), bm25, hybrid (RRF), rerank             (ME)
    pipelines/              naive, rewrite, multiquery_hyde, agentic              (ME)
    llm.py                  generate(prompt) → text + token usage     (Claude)
    cache.py                config hash → file                        (Claude)
    evaluate.py             hit@k, MRR, LLM judge                     (together)
    run.py                  CLI entry point
    compare.py              side-by-side strategies per question
  tests/                    one test file per technique = my spec
  notes/                    one note per technique + interview Q&A
  store/                    cache (gitignored)
  analysis.ipynb            final comparison
```

**Models**

| Role | Choice | Where |
|---|---|---|
| Embeddings | `BAAI/bge-m3` (multilingual, 1024-dim, 8192-token input) | local GPU (RTX 4050, 6 GB) |
| Reranker | `BAAI/bge-reranker-v2-m3` | local GPU |
| Generation + judge | Gemini Flash free tier (swappable: Groq, Claude Haiku) | API, key in `.env` |

---

## 4. Token budget, explained

"Token budget" refers to three separate things:

1. **Embedding input limit, per chunk.**
   - bge-m3 reads up to 8192 tokens. Models with a 512-token limit *silently truncate* longer chunks.
   - The **vector dimension is fixed by the model** (1024) and does not depend on the chunking strategy. A strategy changes only *how many* vectors exist:
     - 256-token chunks give ≈2,700 vectors.
     - 1024-token chunks give ≈700 vectors.
   - Even 5,000 vectors take only ≈20 MB.
2. **LLM context budget, per question.**
   - Top-5 small chunks is ≈1.3k tokens, while top-5 large chunks is ≈5k. A fixed *k* therefore favours large chunks.
   - **Rule:** fill a fixed budget (≈2,000 tokens) with as many ranked chunks as fit.
3. **API usage, in total.**
   - Calls per question:
     - Naive RAG: 1.
     - Query rewriting, multi-query and HyDE: 2–4.
     - Agentic: up to ≈4.
     - Contextual chunking: 1 per *chunk*, so it is optional and limited to a subset.
   - Estimate: ≈20 questions × ≈15 runs × ≈3k tokens ≈ **1M tokens**, which fits free tiers, and caching means each run is paid once.

`run.py` logs real token counts per stage, so these estimates get checked.

---

## 5. Evaluation dataset — `questions.yaml` (I write it)

About 20 answerable questions plus about 4 unanswerable ones, covering these categories:
- exact fact
- number or date
- multi-part
- table
- French
- English
- cross-document
- unanswerable

```yaml
- id: q01
  question: "..."
  answer: "..."
  source_doc: "Water Salinity/Zairi_hydrogeol.pdf"
  evidence: "short exact quote from the document"
  category: number
  language: en
```

The `evidence` quote makes retrieval scoring **independent of chunking**: a retrieved chunk is a hit if it contains the quote (fuzzy match), whatever the chunker.

---

## 6. Metrics

- **Retrieval:** hit@k and MRR, computed against the evidence quote.
- **Answer:** an LLM judge labels each answer correct, partial, wrong or properly abstained, checking it against my reference answer. I spot-check about 10 verdicts to measure how reliable the judge is.
- **Operations:** LLM calls, tokens in and out, and latency per stage.

---

## 7. Curriculum

Every step follows the same loop: concept → implement TODO → `pytest` → `run` → `compare` → note + interview Q&A.

| Day | Step | Technique | Held fixed |
|---|---|---|---|
| 1 | S0 | Environment, ingestion, manifest review | — |
| 1 | S1 | Write `questions.yaml` | — |
| 1 | S2 | **Fixed-size chunking + dense retrieval + naive RAG** (baseline) | — |
| 2 | S3 | Recursive chunking | dense, naive, budget |
| 2 | S4 | Structure-aware chunking (Markdown headings) | dense, naive, budget |
| 2 | S5 | Semantic chunking (similarity drops between sentences) | dense, naive, budget |
| 2 | S6 | Parent-child / sentence-window | dense, naive, budget |
| 3 | S7 | BM25 from scratch | best chunker |
| 3 | S8 | Hybrid retrieval with Reciprocal Rank Fusion | best chunker |
| 3 | S9 | Cross-encoder reranking | best chunker |
| 4 | S10 | Query rewriting, multi-query, HyDE | best chunker + best retriever |
| 4 | S11 | Iterative/agentic RAG (maximum 3 steps) | best chunker |
| 5 | S12 | Selected combination grid + `analysis.ipynb` + interview review | — |

**Optional if time allows:** contextual chunking on a subset, RAPTOR, CRAG.

---

## 8. Caching

| Artifact | Key |
|---|---|
| Chunk collection | `hash(chunker + params)` |
| Vectors | `hash(collection + embedding model)` |
| Run result | `hash(collection + rag config + question + llm + prompt version)` |

Re-running a finished combination prints `cached` and does no computation.

---

## 9. Done when

- Every technique in the curriculum has passing tests, cached runs and a note.
- `compare.py --question <id>` shows each strategy's retrieved chunks side by side.
- `analysis.ipynb` builds every comparison table from the cache alone.
- I can explain each technique, its trade-offs and its code without notes.

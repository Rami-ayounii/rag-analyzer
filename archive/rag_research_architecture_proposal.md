# Modular RAG Research Framework
## Proposed Architecture and Experimental Plan

**Status:** Initial proposal — intended for refinement  
**Working title:** RAG Research Framework: Comparing Chunking and Retrieval-Augmented Generation Strategies

---

## 1. Project Overview

The goal is to build a modular experimental framework for studying how document chunking strategies and RAG (Retrieval-Augmented Generation) strategies interact.

The framework should allow each chunking strategy to be tested against multiple RAG strategies using a shared evaluation dataset and a reproducible experiment pipeline. It should make it easy to add, remove, configure, and compare strategies without rewriting the rest of the system.

The initial scope is a full-factorial comparison of **5 chunking configurations × 5 RAG configurations = 25 combinations**, evaluated against the same set of questions.

### Main research question

> Which combinations of chunking and RAG strategies produce the best retrieval and answer quality, under what conditions, and at what computational cost?

### Secondary questions

- How does chunking affect retrieval quality and final answer quality?
- Can reranking compensate for weak initial retrieval?
- Do query rewriting and iterative retrieval help on ambiguous or multi-hop questions?
- Which configurations work best for exact facts, long-context questions, and questions that cannot be answered from the corpus?
- What trade-offs exist between quality, latency, token usage, and cost?

These are research questions, not assumptions about which strategy will perform best.

---

## 2. Design Principles

1. **Modularity:** each major component has a clear responsibility and stable interface.
2. **Reproducibility:** every result is linked to a versioned experiment configuration.
3. **Controlled comparisons:** keep the corpus, evaluation questions, generation settings, and evaluation procedure consistent wherever possible.
4. **Traceability:** preserve source-document references through parsing, chunking, retrieval, generation, and evaluation.
5. **Extensibility:** new chunking, retrieval, reranking, and orchestration strategies should be pluggable.
6. **Cost awareness:** track token usage, model calls, latency, and estimated monetary cost.
7. **Separation of concerns:** retrieval quality, generation quality, and end-to-end answer quality should be evaluated separately.
8. **Model independence:** provider and model choices should be configurable rather than hard-coded.
9. **Privacy:** review document sensitivity before sending content to external services.

---

## 3. High-Level Architecture

```mermaid
flowchart TD
    A[Source Documents] --> B[Ingestion and Parsing]
    B --> C[Normalized Document Store]
    C --> D[Chunking Experiment Manager]

    D --> D1[Fixed-Size Chunking]
    D --> D2[Recursive Chunking]
    D --> D3[Structure-Aware Chunking]
    D --> D4[Semantic Chunking]
    D --> D5[Parent-Child / Hierarchical Chunking]

    D1 --> E[Chunk Collections with Source Metadata]
    D2 --> E
    D3 --> E
    D4 --> E
    D5 --> E

    E --> F[Indexing Layer]
    F --> F1[Vector Index]
    F --> F2[Lexical / BM25 Index]
    F --> F3[Metadata Index]

    G[Evaluation Dataset] --> H[Experiment Orchestrator]
    F --> H
    H --> I[RAG Strategy Pipeline]

    I --> I1[Query Processing]
    I1 --> I2[Retrieval]
    I2 --> I3[Optional Reranking]
    I3 --> I4[Context Construction]
    I4 --> I5[Answer Generation]

    I5 --> J[Execution Traces and Answers]
    G --> K[Evaluation]
    J --> K
    K --> L[Metrics and Error Analysis]
    L --> M[Comparison Reports / Dashboard]
```

The **experiment orchestrator** coordinates the pipeline: it selects a chunking/index configuration and a RAG configuration, runs the evaluation questions, records outputs, and sends the results to evaluation.

Some strategies require special handling. For example, parent-child chunking may retrieve small child chunks but pass larger parent sections to generation. The framework should represent such requirements explicitly rather than forcing all strategies into identical internal steps.

---

## 4. Main Components and Responsibilities

### 4.1 Ingestion and parsing

**Responsibilities**
- Load supported files, initially PDF, DOCX, TXT, and Markdown.
- Extract text and useful structure.
- Normalize text without destroying meaningful headings, tables, or code.
- Assign stable document IDs.
- Preserve source path, page number, section, and other available metadata.
- Report parsing failures and low-quality extraction.

**Output:** normalized documents with source metadata.

**Open decisions:** parser libraries, OCR requirements, table handling, supported file types, and duplicate-document detection.

### 4.2 Normalized document store

Stores the canonical parsed representation used by all chunking experiments.

A normalized document should preserve:
- `document_id`
- `source_uri` or source path
- `title`
- `text`
- `metadata`
- optional structure such as headings, page boundaries, and section boundaries
- parser/version information

The same normalized corpus should feed every chunking strategy in a controlled comparison.

### 4.3 Chunking module

Each chunking strategy implements a common interface and returns standardized chunk records.

**Initial strategies**
1. **Fixed-size:** split by a configured token or character length, optionally with overlap.
2. **Recursive:** split using a hierarchy of separators to preserve natural boundaries where possible.
3. **Structure-aware:** use document structure such as headings, sections, paragraphs, and pages.
4. **Semantic:** use semantic similarity or embedding-based boundaries to form chunks.
5. **Parent-child / hierarchical:** create smaller retrievable child chunks linked to larger parent sections.

**Configurable parameters may include**
- target chunk size
- minimum and maximum chunk size
- overlap
- splitting separators
- semantic similarity threshold
- parent and child sizes
- structure-preservation rules

These parameters should be tuned on a validation set where appropriate, not on the final test set.

**Required output fields**
- `chunk_id`
- `document_id`
- `text`
- `start_offset` and `end_offset`, where available
- page/section/heading references, where available
- `parent_chunk_id`, when applicable
- `chunking_strategy`
- `chunking_config_id`
- metadata needed for citations and evaluation

**Important:** chunk IDs should be stable within a versioned chunk collection. Changing the chunking configuration should create a new collection/version, not silently overwrite old experimental data.

### 4.4 Indexing module

Builds and manages retrieval indexes for each chunk collection.

Potential index types:
- **Vector index:** dense-vector similarity search.
- **Lexical index:** keyword retrieval such as BM25.
- **Metadata index:** filters by document, section, date, type, or other fields.

The index layer should hide provider-specific details behind an interface. It should support rebuilding, versioning, and recording the configuration used to build each index.

Embedding and vector-store technologies remain undecided.

### 4.5 Query processing

Optional operations performed before retrieval:
- query normalization
- query rewriting
- multi-query generation
- metadata-filter extraction
- query decomposition for complex questions

Query processing should be configurable and should record its input and output in the execution trace.

### 4.6 Retrieval module

Retrieves candidate evidence chunks from an index.

Initial retrieval approaches:
- **Vector retrieval:** dense similarity search.
- **BM25 retrieval:** lexical matching.
- **Hybrid retrieval:** combines lexical and vector results.

The retrieval interface should return ranked chunks with IDs, scores, and retrieval metadata. The framework should record top-k and other retrieval parameters.

### 4.7 Reranking module

An optional stage that reranks candidate chunks using a more targeted relevance model or scoring procedure.

Record:
- candidates before reranking
- final ranking
- model or method identifier
- reranking latency and cost, if applicable

Reranking is an optional component, not a separate end-to-end pipeline that duplicates ingestion or generation.

### 4.8 Context construction

Converts retrieved evidence into the context passed to the generator.

Possible operations:
- deduplication
- ordering and score-based selection
- parent expansion for hierarchical chunking
- context compression
- truncation to a configured context budget
- inclusion of source references

The framework should record both the retrieved candidates and the final context. This helps distinguish retrieval failures from context-construction failures.

### 4.9 RAG orchestration

Defines how the system executes query processing, retrieval, optional reranking, context construction, and generation.

Initial RAG configurations could include:

1. **Standard vector RAG:** one retrieval pass followed by generation.
2. **Hybrid RAG:** combines vector and lexical retrieval.
3. **Hybrid + reranking:** retrieves candidates, then reranks them before context construction.
4. **Query-rewriting RAG:** transforms the original query before retrieval.
5. **Iterative / agentic RAG:** may perform multiple retrieval and reasoning steps based on intermediate results.

These five configurations are an initial proposal. Their exact definitions must be specified so comparisons are meaningful. For example, query rewriting can be combined with hybrid retrieval, so the experiment configuration should distinguish the base retrieval method from optional enhancements.

### 4.10 Answer generation

Produces a response based on the question and selected evidence.

The generation module should support:
- configurable model/provider
- versioned prompt templates
- temperature and other generation parameters, where supported
- source citations
- explicit abstention when the evidence is insufficient
- token usage, latency, and error recording

The model provider and exact model are deliberately left undecided.

### 4.11 Evaluation

Evaluation should be separated into distinct dimensions.

**Retrieval quality**
- Recall@k
- Precision@k, where labels support it
- Mean Reciprocal Rank (MRR)
- nDCG@k

**Answer quality**
- correctness against a reference answer
- relevance to the question
- completeness, where measurable
- faithfulness to retrieved evidence
- citation correctness and support
- appropriate abstention for unanswerable questions

**Operational metrics**
- end-to-end latency
- number of model/retrieval calls
- input/output tokens
- estimated cost
- failures and retries

Use programmatic metrics where suitable and human or LLM-assisted judgments where needed. LLM-judge evaluations should be calibrated against a manually reviewed sample and should not be treated as unquestionable ground truth.

### 4.12 Experiment management and reporting

Responsibilities:
- generate experiment combinations from configuration files
- validate component compatibility
- run the same question set across selected configurations
- support caching and safe resumption after failure
- store raw outputs and execution traces
- aggregate metrics
- compare strategies overall and by question category
- export tables, plots, and reports

Every result should be traceable to its experiment ID, question ID, chunking configuration, RAG configuration, and relevant model/prompt/index versions.

---

## 5. Initial Experimental Matrix

The initial full-factorial matrix has five chunking strategies and five RAG configurations.

| Chunking strategy | Vector RAG | Hybrid RAG | Hybrid + reranking | Query rewriting | Iterative / agentic |
|---|---:|---:|---:|---:|---:|
| Fixed-size | ✓ | ✓ | ✓ | ✓ | ✓ |
| Recursive | ✓ | ✓ | ✓ | ✓ | ✓ |
| Structure-aware | ✓ | ✓ | ✓ | ✓ | ✓ |
| Semantic | ✓ | ✓ | ✓ | ✓ | ✓ |
| Parent-child / hierarchical | ✓* | ✓* | ✓* | ✓* | ✓* |

**Total:** 25 configurations.

`*` Some combinations may require a strategy-specific adapter. For example, parent-child retrieval needs a defined rule for returning child evidence and expanding parent context. Compatibility should be tested and documented rather than assumed.

### Experiment controls

Keep these fixed where possible:
- normalized document corpus
- evaluation questions and reference answers
- embedding model within a given controlled comparison
- generation model and prompt
- answer-generation settings
- evaluation method and metric definitions
- context/token budget, or at least report differences explicitly

For chunking experiments, index contents necessarily change. Record the chunk count, chunk-size distribution, and total indexed content for each chunking configuration.

---

## 6. Evaluation Dataset

Create a fixed dataset of questions with reference answers and evidence labels.

A useful initial target is **30–50 questions**, then expand after the pipeline is validated.

Each question record could contain:
- `question_id`
- `question`
- `reference_answer`
- `supporting_document_ids`
- `supporting_chunk_or_passage_ids`, if known
- `question_category`
- `answerability` (answerable, unanswerable, or ambiguous)
- optional difficulty label

Include diverse question types:
- direct factual lookup
- exact names, values, and dates
- questions requiring multiple pieces of evidence
- questions involving tables or structured information
- ambiguous questions
- unanswerable questions
- questions where relevant information appears in multiple documents

Avoid using the final test set to tune chunk sizes, retrieval parameters, or prompts. If tuning is necessary, create separate development/validation questions.

---

## 7. Baselines and Failure Analysis

In addition to the 25 main combinations, include a small number of diagnostic baselines:

1. **LLM-only:** answer without retrieving documents.
2. **Standard RAG baseline:** a simple, well-defined retrieval-and-generation pipeline.
3. **Oracle-context baseline:** provide known supporting evidence directly to generation, bypassing retrieval.

These baselines help distinguish:
- answers produced from model knowledge without evidence
- retrieval failures
- context-construction failures
- generation failures despite adequate evidence

For each failed answer, try to classify the primary cause:
- parsing or missing source content
- poor chunk boundary
- retrieval miss
- poor ranking
- context truncation or irrelevant context
- unsupported generation
- missing/incorrect citation
- failure to abstain
- orchestration error

---

## 8. Reproducibility, Tracing, and Storage

Store enough information to reproduce or diagnose every run.

### Suggested run trace fields

- `run_id`
- `experiment_id`
- `question_id`
- `chunking_config_id`
- `rag_config_id`
- `index_version`
- `prompt_version`
- `model/provider identifiers`
- query transformations
- retrieved chunk IDs and scores
- reranked chunk IDs and scores
- final context chunk IDs
- generated answer and citations
- reference answer and evaluation results
- latency by stage
- token usage and estimated cost
- errors, retries, and timestamps

Cache keys should include all settings that can change the output. Avoid caching only by question text, because different configurations may produce different results.

---

## 9. Proposed Repository Structure

```text
rag-research/
├── configs/
│   ├── ingestion/
│   ├── chunking/
│   ├── indexing/
│   ├── retrieval/
│   ├── rag/
│   ├── evaluation/
│   └── experiments/
├── data/
│   ├── raw/
│   ├── processed/
│   └── evaluation/
├── src/
│   └── rag_research/
│       ├── schemas/
│       ├── ingestion/
│       ├── documents/
│       ├── chunking/
│       ├── indexing/
│       ├── query_processing/
│       ├── retrieval/
│       ├── reranking/
│       ├── context/
│       ├── orchestration/
│       ├── generation/
│       ├── evaluation/
│       ├── experiments/
│       └── reporting/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── experiments/
├── results/
│   ├── traces/
│   ├── metrics/
│   └── reports/
├── scripts/
├── pyproject.toml
└── README.md
```

The `data/raw/` and `results/` directories may contain sensitive or generated content. Exclude them from version control by default, and define clear rules for backups and retention.

---

## 10. Core Interfaces (Conceptual)

The following examples illustrate the desired separation of responsibilities. They are not final implementation decisions.

```python
class DocumentParser:
    def parse(self, source) -> list:
        """Return normalized documents with source metadata."""
        raise NotImplementedError


class ChunkingStrategy:
    def chunk(self, document, config) -> list:
        """Return standardized chunks."""
        raise NotImplementedError


class IndexBuilder:
    def build(self, chunks, config):
        """Build and version the required retrieval indexes."""
        raise NotImplementedError


class RetrievalStrategy:
    def retrieve(self, query, index_bundle, config) -> list:
        """Return ranked evidence chunks."""
        raise NotImplementedError


class Reranker:
    def rerank(self, query, candidates, config) -> list:
        """Return candidates in revised relevance order."""
        raise NotImplementedError


class ContextBuilder:
    def build(self, query, ranked_chunks, config):
        """Return final generation context and source mappings."""
        raise NotImplementedError


class AnswerGenerator:
    def generate(self, query, context, config):
        """Return an answer, citations, and usage metadata."""
        raise NotImplementedError


class Evaluator:
    def evaluate(self, question, run_result, references, config) -> dict:
        """Return metric values and evaluation details."""
        raise NotImplementedError
```

A separate experiment orchestrator should combine these interfaces, validate configurations, execute runs, and persist traces. Avoid embedding experiment-loop logic inside individual strategies.

---

## 11. Implementation Roadmap

### Phase 1 — Define foundations
- finalize document, chunk, question, run, and evaluation schemas
- define component interfaces
- define configuration format and experiment IDs
- decide how source references and chunk IDs are preserved

### Phase 2 — Build one end-to-end baseline
- parse a representative subset of documents
- implement recursive chunking
- build one retrieval index
- implement standard RAG
- prepare an initial question set with reference answers and evidence
- save complete traces

### Phase 3 — Add chunking strategies
- fixed-size
- structure-aware
- semantic
- parent-child / hierarchical
- add unit tests and chunk-quality diagnostics

### Phase 4 — Add RAG strategies
- vector retrieval
- BM25 and hybrid retrieval
- reranking
- query rewriting
- iterative / agentic retrieval

### Phase 5 — Implement experiment automation
- generate the 25 configurations
- run identical evaluation questions across configurations
- cache results and support resumption
- validate that configurations are comparable and compatible

### Phase 6 — Evaluate and analyze
- compute retrieval and answer metrics
- analyze by question category
- classify failure modes
- compare quality against latency and cost
- generate tables, plots, and a written report

### Phase 7 — Refine and extend
- expand the dataset
- test chunking parameters
- add more strategies only when the evaluation pipeline is reliable
- document limitations and threats to validity

---

## 12. Open Decisions to Resolve Later

These are intentionally undecided in this proposal.

- Which programming language and framework versions to use.
- Which document parsing libraries to use and whether OCR is required.
- Which embedding model and generation model to use.
- Which vector store and lexical search implementation to use.
- Which reranking method/provider to use.
- Whether semantic chunking uses embedding similarity, an LLM, or another boundary method.
- How to implement and constrain iterative/agentic RAG.
- Which answer-quality metrics and judge model to use.
- Whether to build a dashboard or start with generated reports.
- How to handle confidential documents, API data processing, and local storage.
- Whether the first benchmark should use all available documents or a representative subset.

---

## 13. Initial Scope Recommendation

For the first milestone, do **not** implement all 25 configurations immediately.

Start with:
- a representative subset of the corpus
- one baseline chunking strategy
- one baseline RAG strategy
- 30–50 questions with reference answers and supporting evidence
- complete trace and metric recording

Once one run can be reproduced end-to-end, add the remaining chunking and RAG strategies behind the agreed interfaces. This reduces debugging complexity and helps ensure that observed differences come from the experimental variables rather than inconsistent pipeline behavior.

---

## 14. Success Criteria

The initial framework is successful when it can:

- parse a documented subset of source files and preserve source references
- produce versioned chunk collections from multiple strategies
- build and select the correct index for each collection
- execute every supported chunking/RAG combination from configuration
- run the same question dataset across configurations
- save answers, evidence, traces, metrics, and cost/latency information
- resume interrupted experiments without unnecessarily repeating completed work
- compare results overall and by question category
- add a new strategy without modifying unrelated modules

---

**Document status:** Draft architecture proposal. Refine the research questions, interfaces, strategy definitions, and evaluation protocol before committing to specific models or technologies.

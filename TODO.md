# TODO

## Setup
- [x] Install CUDA build of PyTorch in the `pfa` env → `torch 2.14.0+cu130`, GPU verified
- [x] Groq key in `.env` (generator `openai/gpt-oss-120b`, judge `qwen/qwen3.8-27b`)
- [x] Install `sentence-transformers`
- [x] bge-m3 downloaded (2026-11-07, 2.27 GB)
- [x] bge-reranker-v2-m3 downloaded (2026-11-08, 2.27 GB)

## Progress
- [x] S0a: Rewrite proposal → `PROPOSAL.md` (old one in `archive/`)
- [x] S0b: Run `ingest.py` and review `data/manifest.json` (44/52 kept, ~493k tokens)
- [x] S1: Write `questions.yaml` (29 questions, all evidence verified)
- [x] Code for all techniques written (2026-11-07): chunking/, retrieval/, pipelines.py, evaluate.py, judge.py, run.py, compare.py; 9 tests pass
- [x] Retrieval experiments: 40 runs (10 chunker variants × 4 retrievers) in `store/results/retrieval.json`
- [x] Generation: baseline, best_chunker (structure), hybrid_rerank (2026-11-10)
- [ ] Generation: rewrite, multiquery, hyde, agentic. gpt-oss-120b is capped at ~200k tokens/day on Groq, so this runs over ~2 days. Resume with:
      `LLM_WAIT_DAILY=1 <pfa python> -m rag_analyzer.run generation --configs rewrite,multiquery,hyde,agentic`
- [x] Results page v1: https://claude.ai/artifact/UAQLtBFCegFAEeiEpntUGB
      Rebuild: `<pfa python> -m rag_analyzer.report_data && <pfa python> -m rag_analyzer.build_report <out.html>`, then republish to the same URL.
      When the 4 pipelines finish: update the GENERATION narrative in `build_report.py` (remove the "Still running" note).

## Next ideas
- [ ] **REMINDER: connect the agentic pipeline to some MCP servers to see what tool use adds.**
      Today `pipelines.agentic` has one tool, which is a search over the corpus. Expose more tools over MCP,
      for example web search, a calculator for the per-hectare question q25, or a filesystem over the
      original PDFs. Then compare on questions the corpus alone can't answer (q24–q27) and check whether
      the agent picks the right tool or hallucinates.

## Notes
- evaluate.py normalizer strips tags with `<!--.*?-->|</?[a-zA-Z][^>]*>`, not `<[^>]+>` (breaks on "P<0,001"). Done in `text.py`.
- Run everything with the `pfa` interpreter: `C:\Users\ramia\miniconda3\envs\pfa\python.exe -m rag_analyzer.run ...`. In some shells `python` resolves to `D:\Projects\pfe\.venv`, which lacks the deps.

# Step 5: NLG metrics (BLEU, ROUGE, BERTScore) vs. the LLM judge (NLP course, Ch. VI part 2)

**Question:** can the classic reference-based metrics replace the LLM judge for
scoring this RAG system's answers? And which of them agrees best with the judge?

**Setup**

- **Answers:** the 127 saved answers in `store/results/generation.json`:
  - 6 pipeline setups (baseline, best_chunker, hybrid_rerank, rewrite, multiquery, hyde),
  - 23 answerable questions each, except HyDE, which only ran on 12.
  - No LLM call is needed.
- **Excluded:**
  - The 4 unanswerable questions: their reference is a meta statement ("Not in the documents").
  - The 2 synthesis questions: they have no reference answer.
  - Reference-based metrics simply don't apply to these. The LLM judge and its rubric still do.
- **Everything written from scratch** in `rag_analyzer/nlg.py`:
  - **BLEU-4**: clipping, brevity penalty, +1 smoothing for n > 1.
  - **ROUGE-1/2/L**: precision, recall and F1. ROUGE-L uses the LCS.
  - **BERTScore**: greedy cosine matching of token embeddings.
    - Backbone: layer 17 of `BAAI/bge-m3` (XLM-RoBERTa-large), the layer bert-score uses for that architecture. It was already downloaded, so nothing to install.
    - Rescaling baseline: the average score of an answer against the references of *other* questions (P 0.710, R 0.729, F 0.719).
- **Text before scoring:** citation markers (`【1†L1-L9】`, `[2]`) and Markdown are removed.
  Words are lowercased and accent-free (the `norm` variant from step 1).
- **Agreement with the judge**, two measures:
  - Spearman correlation with the judge score (correct 1, partial 0.5, otherwise 0).
  - AUC for "correct" vs. "not correct": the probability that a random correct answer scores higher than a random non-correct one. 0.5 means the metric can't tell them apart.
- **Reproduce:** `python -m rag_analyzer.run nlg` → `store/results/nlg.json`.

## Results: agreement with the judge (127 answers)

| Metric | Mean | Spearman | AUC (correct vs not) |
|---|---|---|---|
| BLEU-4 | 0.208 | 0.27 | 0.70 |
| ROUGE-1 precision | 0.307 | 0.22 | 0.65 |
| **ROUGE-1 recall** | 0.679 | **0.50** | **0.89** |
| ROUGE-1 F1 (= SQuAD token F1) | 0.404 | 0.29 | 0.71 |
| ROUGE-2 F1 | 0.281 | 0.35 | 0.76 |
| ROUGE-L F1 | 0.382 | 0.33 | 0.74 |
| BERTScore precision | 0.274 | 0.13 | 0.59 |
| **BERTScore recall** | 0.490 | 0.43 | 0.83 |
| BERTScore F1 (rescaled) | 0.371 | 0.32 | 0.74 |
| BERTScore F1 (raw) | 0.823 | 0.32 | 0.74 |

## Results: per setup

| Setup | n | Judge | BLEU | ROUGE-1 R | ROUGE-L F | BERTScore R | BERTScore F |
|---|---|---|---|---|---|---|---|
| baseline      | 23 | 0.78 | 0.16 | 0.61 | 0.33 | 0.42 | 0.32 |
| best_chunker  | 23 | 0.89 | 0.19 | 0.66 | 0.36 | 0.48 | 0.37 |
| hybrid_rerank | 23 | 0.91 | 0.23 | 0.70 | 0.40 | 0.52 | 0.39 |
| rewrite       | 23 | 0.93 | 0.23 | 0.74 | 0.41 | 0.52 | 0.39 |
| multiquery    | 23 | 0.89 | 0.21 | 0.66 | 0.38 | 0.48 | 0.37 |
| hyde          | 12 | 1.00 | 0.25 | 0.75 | 0.46 | 0.54 | 0.41 |

## Findings

1. **Recall is the right side for this task.**
   - The answers are full sentences (about 20 words) and the references are short facts (about 10 words).
   - So every precision-oriented score is dragged down by extra words that aren't wrong: BLEU, ROUGE precision, BERTScore precision.
   - The question that matters is the one recall asks: "is the reference fact inside the answer?"
   - ROUGE-1 recall agrees best with the judge (AUC 0.89). BLEU, which is built for translation and measures precision, is among the worst (0.70).
   - This is the course's point, "BLEU = precision (translation), ROUGE = recall (summarization)", seen on real data.
2. **BERTScore doesn't beat ROUGE here.**
   - On references longer than 5 words: ROUGE-1 recall AUC 0.825 vs. BERTScore recall 0.824.
   - The key facts are numbers and names ("$1,762,000", "80 TND"), which match exactly or not at all. Synonym robustness doesn't help with those.
   - BERTScore is weak on very short, number-only references. "Seulement 1 %." against the correct answer "Environ 1 % des vêtements usagés… sont recyclés" scores 0.04 recall:
     a token embedded in a 3-word fragment has a different contextual vector from the same token inside a sentence.
3. **Raw vs. rescaled BERTScore:**
   - Raw F1 values bunch up between about 0.72 and 0.9. Even unrelated pairs average 0.72.
   - Rescaling spreads them out but doesn't change the ranking: the same Spearman and AUC.
4. **At the setup level, every metric ranks the pipelines almost like the judge.**
   - Spearman 0.97 over the 5 setups with 23 questions; 0.87 for BERTScore F1.
   - Baseline is worst, rewrite best.
   - So the metrics are good enough to compare *systems*, but too noisy to grade a *single answer*: a correct answer can get ROUGE-1 recall 0.30 (q11, where the reference also lists "391,000 liters").
5. **The reverse failure also happens.** In q21 the answer copies most reference words ("plus de 7 000 tonnes… de denim") but misses "80 % des déchets au Maroc".
   The judge says *partial*, while ROUGE-1 recall is 0.60.

## Limits

- **The judge isn't ground truth either.** It's a different LLM with its own biases (position, verbosity), and this measures agreement with it, not with a human.
  The next check is to hand-label about 30 answers and measure judge vs. human and metric vs. human, as in the course's LLM-as-a-judge slides.
- **Small data.** The judge labels 107 of 127 answers "correct", so AUC rests on 20 negatives, 7 of which are abstentions (easy to detect).

## Takeaway

For short factual answers, use a recall-oriented metric (ROUGE-1 recall) for cheap regression checks between pipeline versions.
Keep the LLM judge, checked against human labels, for grading individual answers.
BLEU shouldn't be used to evaluate QA answers.

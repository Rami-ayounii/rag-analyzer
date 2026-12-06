# Step 1: Text preprocessing for lexical retrieval (NLP course, Ch. II)

**Question:** how much does each preprocessing step from the course pipeline
(lowercasing, accent normalization, stop-word removal, stemming, lemmatization)
change retrieval quality? And is BM25 really better than plain TF-IDF?

**Setup**

- **Retrievers:** TF-IDF, written from scratch with the course formulas
  (`TF = count/|d|`, `IDF = log10(N/df)`, cosine similarity), and BM25 (k1 = 1.5, b = 0.75).
- **Variants:** each one adds a single step to the previous one.
  - `raw`: `\w+` words, case and accents kept.
  - `lower`: + lowercasing.
  - `norm`: + accent stripping.
  - `stop`: + FR/EN stop-word removal. This is the original BM25 tokenizer.
  - `stem`: + Snowball stemming (NLTK).
  - `lemma`: lemmas from spaCy (`fr_core_news_sm` / `en_core_web_sm`) instead of stems.
- **Language:** each chunk uses its document's language (30 EN, 14 FR documents).
  A query's language is guessed from its function words; the labels in `questions.yaml` are not used.
- **Data:** 3 chunkers (fixed_512, recursive_512, structure) and the 23 answerable questions of the golden set.
  Values below are averaged over the 3 chunkers.
- **Reproduce:** `python -m rag_analyzer.run preprocessing` → `store/results/preprocessing.json`.
- **Check:** `bm25@stop` gives exactly the same scores as the original BM25 run
  (MRR 0.721 / 0.730 / 0.665), so this experiment is comparable with the earlier results.

## Results

| Variant | Vocabulary (recursive_512) | Terms / chunk | TF-IDF Hit@5 | TF-IDF MRR | BM25 Hit@5 | BM25 MRR |
|---|---|---|---|---|---|---|
| raw   | 32,387 | 229.6 | 0.59 | 0.494 | 0.67 | 0.561 |
| lower | 27,783 | 229.6 | 0.59 | 0.512 | 0.72 | 0.606 |
| norm  | 27,442 | 229.6 | 0.62 | 0.525 | 0.75 | 0.618 |
| stop  | 27,306 | 162.5 | **0.74** | **0.590** | 0.84 | 0.705 |
| stem  | 21,915 | 162.5 | 0.72 | 0.548 | **0.87** | **0.713** |
| lemma | 23,989 | 161.9 | 0.68 | 0.498 | 0.78 | 0.680 |

## Findings

1. **BM25 beats TF-IDF for every variant**, by about 0.10–0.15 MRR.
   - The two refinements BM25 adds are tf saturation and length normalization against the average chunk length.
   - Without tf saturation, a chunk that repeats one query word many times gets an inflated score.
2. **Normalization shrinks the vocabulary and helps a little.**
   - Lowercasing merges 4,600 surface forms.
   - Stripping accents merges 340 more, which also repairs FR/EN spelling variants such as "salinité" / "salinite".
3. **Stop-word removal is the biggest single gain** (BM25 MRR 0.618 → 0.705).
   - It removes about 30% of the terms in each chunk.
   - The course warns that stop-word removal can invert meaning ("pas bon" → "bon").
     That matters for sentiment analysis and generation, but not for this retrieval task.
4. **Stemming helps BM25 slightly but hurts TF-IDF.**
   - It cuts the vocabulary by 20%.
   - With BM25 it is about +1 question at Hit@5. With 23 questions, one question is worth 0.043,
     so the difference with `stop` is within noise.
5. **Lemmatization is slower (about 20–30 s per collection vs 2 s) and does worse than stemming here.** Two reasons:
   - **Stems merge word families that lemmas keep apart.** In q19, "collecte / collecter / collectées" → `collect`
     and "traite / traitement" → `trait`, so the query matches more forms in the source text.
     Lemmas keep the noun and the verb separate. The precision lemmatization gains costs recall.
   - **Lemmatizer errors on French.** "allions" is a form of both *aller* and *allier*, and `fr_core_news_sm` picks *allier*.
     The model also tags a question's words differently from the same words in a document (see the unit test).

**Pipeline bug found and fixed:** at first, the lemma variant removed stop words *after* lemmatization.
"according" (a stop word) came back as "accord" (not a stop word) and added noise to q01.
Stop words are now filtered on the original word form. Lemma BM25 MRR on recursive_512 went from 0.68 to 0.71.

## Takeaways for the pipeline

- Keep BM25 with `stop`, or `stem`, which is no worse. Plain TF-IDF is a baseline only.
- The lexical side of `hybrid` (BM25 + dense with RRF) can use `hybrid_rerank@stem`.
  Whether this changes anything after RRF and reranking is a next experiment.
- **Statistical caveat:** with 23 questions, gaps under about 0.05 are not reliable.
  A paired test on per-question reciprocal ranks (sign test or Wilcoxon signed-rank, Statistics Ch. 1)
  would tell whether `stem` vs `stop` is a real difference.

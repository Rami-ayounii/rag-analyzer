# Step 2: Static vs. contextual embeddings for retrieval (NLP course, Ch. II and Ch. VI part 3)

**Question:** how far do the representations from the course get on this corpus?
The comparison runs from static Word2Vec vectors, to raw pretrained BERT, to a
contextual model trained for retrieval (bge-m3). Why does raw BERT need sentence-level training?

**Setup**

- **Word2Vec Skip-gram with negative sampling, written from scratch in PyTorch** (`rag_analyzer/word2vec.py`).
  - Trained on this corpus only: 44 documents, about 600k words, French and English mixed.
  - 200 dimensions, window 5, 5 negatives drawn from unigram^0.75, frequent-word subsampling (t = 1e-4), 5 epochs, 9,295-word vocabulary.
  - A text vector is the mean of its words' vectors (`w2v-mean`) or the IDF-weighted mean (`w2v-idf`). Stop words and unknown words are skipped.
- **Raw multilingual BERT** (`bert-base-multilingual-cased`), used as-is with no sentence-level training.
  The [CLS] vector (`mbert-cls`) or the mean of the token vectors with padding masked (`mbert-mean`).
- **bge-m3**: contextual and multilingual, trained with contrastive learning for retrieval. This is the project's default dense encoder.
- **BM25** (`stop` variant from step 1) as the lexical reference.
- **Chunkers:**
  - `fixed_256`: every chunk fits BERT's 512-token limit.
  - `recursive_512`: the best chunker overall. A few chunks are truncated for mBERT.
- **Measures:**
  - Hit@k and MRR on the 23 answerable questions.
  - **Anisotropy**: the average cosine between 5,000 random pairs of different chunks.
  - A **cross-lingual subset**: the 4 questions asked in a different language from their source document (q02, q14, q16, q20).
- **Reproduce:** `python -m rag_analyzer.run embeddings` → `store/results/embeddings.json`.
- **Check:** the bge-m3 and BM25 rows reproduce the earlier `retrieval.json` numbers exactly.

## Results

| Encoder | Type | MRR (fixed_256) | MRR (recursive_512) | Hit@5 (recursive_512) | Cross-lingual Hit@5 (recursive_512) | Anisotropy (recursive_512) |
|---|---|---|---|---|---|---|
| BM25 | lexical | 0.636 | **0.730** | 0.87 | 0.50 | – |
| w2v-mean | static | 0.382 | 0.339 | 0.48 | 0.00 | 0.53 |
| w2v-idf | static | 0.354 | 0.366 | 0.61 | 0.00 | 0.50 |
| mbert-cls | contextual, raw | 0.006 | 0.007 | 0.00 | 0.00 | **0.86** |
| mbert-mean | contextual, raw | 0.121 | 0.026 | 0.04 | 0.00 | 0.80 |
| bge-m3 | contextual, retrieval-trained | 0.584 | 0.691 | **0.96** | **1.00** | 0.47 |

For reference, a random ranking gives MRR ≈ 0.003.

## Findings

1. **Raw BERT [CLS] is no better than random for retrieval** (MRR 0.007 vs. 0.003 for a random ranking).
   - Its chunk vectors sit in a narrow cone: two unrelated chunks have cosine 0.86 on average.
   - That's the anisotropy problem from the course slide, with almost exactly the value the slide quotes (> 0.85).
   - Mean pooling is a little better but still near useless.
   - BERT was trained to predict masked words (MLM), not to make whole-text vectors comparable with cosine.
   - Contrastive training is what bge-m3 adds, and it lowers anisotropy to 0.47.
2. **A Word2Vec trained in 25 seconds on 600k words beats raw multilingual BERT by a wide margin** (MRR 0.34–0.38 vs. 0.01–0.12).
   - It has a direct semantic signal: words used in the same contexts get close vectors (Firth's distributional hypothesis).
   - Its neighbours make sense for the domain: olive → huile, denim → jeans / tissu, methane → enteric, emplois → emploi.
3. **Static embeddings stay far behind BM25 and bge-m3.** Three reasons:
   - **Averaging blurs a chunk into its general topic.** Exact facts like a number or a name disappear in the mean.
     IDF weighting helps a little (Hit@5 0.48 → 0.61) by downweighting common words.
   - **Small corpus.** Rare words get unreliable vectors. Many words that occur 3–10 times have neighbours at cosine 0.97, set by one or two contexts.
   - **One vector per word (polysemy) and no cross-lingual link.**
     French and English words never share a context, so "emplois" and "jobs" are unrelated.
     All 4 cross-lingual questions fail (Hit@5 = 0).
4. **bge-m3 is the only encoder that handles cross-lingual questions** (4/4 at Hit@5 on recursive_512, vs. 2/4 for BM25).
   BM25 still has the best overall MRR, because most questions hinge on an exact number or name.
   This is why the project's best pipeline is hybrid (BM25 + bge-m3 with RRF), followed by a cross-encoder reranker.

## Takeaway

The course's story, measured on one corpus:

| Representation | What it fails at here |
|---|---|
| Sparse counts (TF-IDF / BM25, step 1) | Synonyms and other languages |
| Static Word2Vec | Exact facts, polysemy, cross-lingual matching |
| Raw contextual BERT | Comparable sentence vectors, due to anisotropy from MLM pretraining |
| bge-m3 | Fixes the above with contrastive sentence-level training (the idea behind Sentence-BERT and MNRL), and complements BM25 rather than replacing it |

# RAG Analyzer : un assistant documentaire RAG évalué de bout en bout

**Projet NLP & IA Générative** — 3IDSD-SD, ENET'Com Sfax, 2026/2027
**Étudiant :** Rami Ayouni — **Enseignante :** N. Trabelsi
**Code :** `github.com/Rami-ayounii/rag-analyzer` (dépôt privé)

---

## 1. Objectif

### 1.1 Problème

Un LLM seul ne connaît pas les documents privés : il hallucine et ne cite pas ses sources.
Le RAG (Retrieval-Augmented Generation) recherche d'abord les passages utiles, puis fait répondre le LLM à partir de ces passages.
Mais un RAG comporte beaucoup de choix (découpage, type de recherche, reformulation…), et la qualité finale dépend surtout de la recherche.

### 1.2 Objectifs du projet

1. **Construire** un assistant qui répond à des questions sur un corpus réel, en citant les passages utilisés, et qui refuse de répondre quand l'information est absente.
2. **Mesurer** chaque technique du cours au lieu de seulement l'implémenter, avec un protocole fixe : on change une seule chose à la fois et on compare sur les mêmes questions.
3. **Relier les deux cours** :
   - le NLP fournit les représentations du texte (prétraitement, TF-IDF, Word2Vec, BERT) et les métriques (BLEU, ROUGE, BERTScore) ;
   - l'IA Générative fournit le pipeline RAG (chunking, recherche hybride, reranking, reformulation de requête, LLM-juge).

### 1.3 Données

- **Corpus :** 44 PDF personnels (rapports d'activité, fiches projet, articles scientifiques), environ 600 000 mots.
  - 30 documents en anglais, 14 en français.
  - 8 PDF sur 52 sont écartés : 7 sont des images sans texte et 1 est un document hors norme, à lui seul environ 15 % du corpus. Le motif de chaque exclusion est enregistré.
- **Jeu de test (« golden set ») :** 29 questions rédigées à la main.
  Chaque question a une réponse de référence et une citation-preuve copiée du document.
  - 23 questions avec réponse : faits, nombres, tableaux, questions multi-documents.
  - 4 questions sans réponse dans le corpus : le système doit s'abstenir.
  - 2 questions de synthèse, notées avec une grille de critères.
  - 4 questions sont posées dans une autre langue que leur document (questions interlangues).

---

## 2. Architecture

### 2.1 Vue d'ensemble

Le système a deux phases, comme dans le cours, plus un banc d'évaluation.

```
 PHASE HORS LIGNE (indexation, une fois)
 PDF ──► ingestion ──► Markdown ──► chunking ──┬──► index lexical (BM25 / TF-IDF)
        (filtre +       (titres,     (8 stratégies) └──► index dense (vecteurs bge-m3)
         conversion)     pages)

 PHASE EN LIGNE (à chaque question)
 question ──► [reformulation LLM] ──► recherche BM25 ─┐
                (optionnelle)     └──► recherche dense ┴─► fusion RRF ──► reranking
                                                                     (cross-encoder)
          ──► sélection sous budget de 2 000 tokens ──► LLM ──► réponse citée [1][2]

 ÉVALUATION
 golden set ──► Hit@k, MRR (recherche) ──► LLM-juge (réponse) ──► ROUGE / BLEU / BERTScore
```

### 2.2 Les modules

| Module | Rôle |
|---|---|
| `ingest.py` | Filtre les PDF image (moins d'environ 200 caractères par page), convertit en Markdown et garde les numéros de page pour les citations. |
| `chunking/` | 8 stratégies : fixe (256 / 512 / 1024 tokens), récursif, par structure (titres Markdown), sémantique, parent-enfant, fenêtre de phrases. |
| `preprocess.py` | Prétraitement lexical en 6 variantes : brut, minuscules, accents, mots vides, racinisation, lemmatisation. |
| `retrieval/` | BM25 et TF-IDF codés à la main, recherche dense, fusion RRF, reranking cross-encoder. |
| `encoders.py`, `word2vec.py` | Encodeurs comparés : bge-m3, BERT multilingue brut, Word2Vec entraîné sur le corpus. |
| `pipelines.py` | 5 pipelines : naïf, réécriture, multi-requêtes, HyDE, agentique (au plus 3 recherches). |
| `evaluate.py`, `judge.py`, `nlg.py` | Métriques de recherche, LLM-juge, BLEU / ROUGE / BERTScore. |
| `run.py` | Lance chaque expérience et enregistre les résultats en JSON. |

### 2.3 Trois principes de conception

1. **Recherche hybride puis reranking.**
   - BM25 trouve les nombres, codes et noms propres exacts.
   - La recherche dense trouve les paraphrases et les questions dans une autre langue.
   - Leurs scores ne sont pas comparables (cosinus entre 0 et 1, BM25 de 0 à plus de 40). On fusionne donc les **rangs** avec RRF : score = Σ 1/(60 + rang).
   - Un cross-encoder relit ensuite les 30 meilleurs passages avec la question, mot à mot.
2. **Budget de contexte fixe.** On envoie au LLM autant de passages qu'en contiennent 2 000 tokens.
   Avec un nombre de passages fixe (k), les gros chunks seraient avantagés ; le budget rend les stratégies comparables.
3. **Tout est mis en cache.** Les chunks, les vecteurs, les appels LLM et les résultats sont indexés par un hachage de leur configuration.
   Relancer une expérience ne coûte rien, et les résultats sont reproductibles.

### 2.4 Protocole d'évaluation

- **Recherche :**
  - Un passage est « trouvé » s'il contient la citation-preuve. La comparaison ignore la casse, les accents et le Markdown.
  - Ce critère ne dépend pas du découpage : tous les chunkings sont jugés par la même règle.
  - Mesures : **Hit@k** (la preuve est dans les k premiers) et **MRR** (inverse du rang du premier bon passage).
- **Réponse :**
  - Un LLM-juge d'une autre famille que le générateur (pour éviter qu'il favorise son propre modèle) compare la réponse à la référence.
  - Il répond : correcte, partielle, fausse ou abstention.
- **Tests :** 35 tests automatiques (pytest). Ils retrouvent notamment les exemples chiffrés du cours :
  - TF-IDF de « chat » = 0,058 dans « le chat mange » ;
  - l'exercice « bon / mauvais » ;
  - l'écrêtage (clipping) de BLEU.

---

## 3. Choix de technologies

### 3.1 Principe général : coder les briques, réutiliser les modèles

Les algorithmes du cours sont codés à la main en Python et numpy : BM25, TF-IDF, RRF, chunking, Word2Vec, BLEU, ROUGE, BERTScore.
Le but est de comprendre et de contrôler chaque étape.
Les modèles pré-entraînés lourds (embeddings, reranker, LLM) sont réutilisés.
**LangChain et LlamaIndex ne sont pas utilisés** : ils cachent justement les étapes que le projet veut mesurer.

### 3.2 Tableau des choix

| Besoin | Choix | Alternatives considérées | Justification |
|---|---|---|---|
| Langage | Python 3, numpy | – | Écosystème NLP standard. |
| Conversion PDF | **pymupdf4llm** | PyPDF, Docling, Unstructured | Produit du Markdown qui garde les titres (utiles au chunking par structure) et les numéros de page (utiles aux citations). Rapide et local. |
| Embeddings | **BAAI/bge-m3** (1024 dim., 8192 tokens) | all-MiniLM-L6-v2, multilingual-e5, OpenAI text-embedding-3 | Corpus bilingue FR/EN : le modèle doit être multilingue. 8192 tokens en entrée, donc aucun chunk tronqué. Exécuté en local sur GPU, gratuit. Bien classé sur MTEB. |
| Base vectorielle | **Matrice numpy** (recherche exacte) | FAISS, Chroma, Qdrant, pgvector | Avec environ 1 300 à 2 400 chunks, la recherche exacte prend environ 1 ms. Une base vectorielle (index ANN) n'est utile qu'à partir de millions de vecteurs. |
| Recherche lexicale | **BM25 codé à la main** | rank-bm25, Elasticsearch | Formule visible et modifiable : on peut tester chaque variante de prétraitement. |
| Fusion | **RRF (k = 60)** | somme pondérée des scores | Pas de calibration des scores ; récompense l'accord entre les deux méthodes de recherche. |
| Reranking | **BAAI/bge-reranker-v2-m3** | ms-marco-MiniLM, Cohere Rerank | Cross-encoder multilingue, local, cohérent avec bge-m3. |
| LLM générateur | **gpt-oss-120b via Groq** (API compatible OpenAI) | Gemini Flash, Llama local (Ollama) | Gros modèle à poids ouverts, inférence très rapide, offre gratuite. Le fournisseur se change dans `.env` sans modifier le code. |
| LLM-juge | **Qwen** (autre famille) via Groq | même modèle que le générateur | Évite le biais d'auto-préférence ; quota API séparé. |
| Prétraitement | **spaCy** (fr/en, lemmatisation), **NLTK** (racinisation Snowball) | Stanza | Modèles légers et standard. |
| Entraînement Word2Vec | **PyTorch**, codé à la main | gensim | Montrer le Skip-gram avec negative sampling du cours, ligne par ligne. |
| BERT brut | bert-base-multilingual-cased (Hugging Face) | CamemBERT | Multilingue, comme le corpus. Sert de référence « non entraîné pour la similarité ». |
| Tests | **pytest** | – | 35 tests, rapides. |
| Matériel | Portable, GPU RTX 4050 (6 Go) | Colab | Tous les modèles locaux tiennent en fp16. |

---

## 4. Résultats

### 4.1 IA Générative : chunking × méthode de recherche (MRR, 23 questions)

| Chunking | Dense | BM25 | Hybride (RRF) | Hybride + rerank |
|---|---|---|---|---|
| Fixe 256 tokens | 0,58 | 0,64 | 0,59 | 0,75 |
| Fixe 512 | 0,76 | 0,72 | 0,77 | 0,87 |
| Récursif 512 | 0,69 | 0,73 | 0,75 | **0,91** |
| Structure (titres) | 0,69 | 0,66 | 0,67 | 0,87 |
| Sémantique | 0,48 | 0,53 | 0,56 | 0,73 |

- **Le reranking est le gain le plus fort**, sur tous les chunkings (+0,10 à +0,17 de MRR).
- **Le chunking sémantique est le moins bon** sur ces PDF mal extraits.

### 4.2 IA Générative : techniques de requête (réponses jugées)

| Configuration | Correctes (sur 23) | Abstentions correctes (sur 4) | Appels LLM |
|---|---|---|---|
| Baseline (fixe 512, dense) | 17 | 4 | 1 |
| + chunking par structure | 19 | 4 | 1 |
| + hybride + rerank | 19 | 4 | 1 |
| + réécriture de requête | **20** | 4 | 2 |
| + multi-requêtes | **20** | 4 | 2 |

Le système s'abstient correctement sur les 4 questions sans réponse : aucune hallucination.
HyDE (12 questions sur 29) et la version agentique ne sont pas terminés à cause du quota quotidien de l'API.

### 4.3 NLP : prétraitement pour la recherche lexicale (MRR moyen sur 3 chunkings)

| Variante | Vocabulaire | TF-IDF | BM25 |
|---|---|---|---|
| Brut | 32 387 | 0,49 | 0,56 |
| + minuscules + accents | 27 442 | 0,53 | 0,62 |
| + mots vides | 27 306 | **0,59** | 0,71 |
| + racinisation | 21 915 | 0,55 | **0,71** |
| Lemmatisation (spaCy) | 23 989 | 0,50 | 0,68 |

- **BM25 bat TF-IDF partout.** La saturation du tf et la normalisation par la longueur comptent.
- **La suppression des mots vides apporte le plus.**
- **La lemmatisation fait moins bien que la racinisation**, et elle est plus lente. spaCy se trompe par exemple sur « allions » (*allier* au lieu de *aller*).

### 4.4 NLP : embeddings statiques vs contextuels (chunking récursif 512)

| Encodeur | MRR | Hit@5 | Questions interlangues (Hit@5, 4 questions) | Anisotropie |
|---|---|---|---|---|
| BM25 | **0,73** | 0,87 | 0,50 | – |
| Word2Vec (codé à la main, moyenne pondérée IDF) | 0,37 | 0,61 | 0,00 | 0,50 |
| BERT multilingue brut, vecteur [CLS] | 0,01 | 0,00 | 0,00 | **0,86** |
| bge-m3 | 0,69 | **0,96** | **1,00** | 0,47 |

- **BERT brut ne vaut pas mieux que le hasard** (le hasard donne un MRR d'environ 0,003). Ses vecteurs forment un cône étroit : le cosinus moyen entre deux textes sans rapport vaut 0,86 (anisotropie).
  C'est l'entraînement contrastif de bge-m3 qui corrige ce problème.
- **Word2Vec, entraîné en 25 s, dépasse BERT brut**, mais ne relie pas le français et l'anglais.

### 4.5 NLP : métriques de génération (127 réponses, comparées au LLM-juge)

| Métrique | AUC (réponses correctes vs autres) |
|---|---|
| BLEU-4 | 0,70 |
| ROUGE-1 F1 | 0,71 |
| **ROUGE-1 rappel** | **0,89** |
| BERTScore rappel | 0,83 |

- **Les métriques orientées rappel sont les plus fiables.** Les réponses sont plus longues que les références, donc la précision pénalise des mots qui ne sont pas faux.
- **Elles suffisent pour comparer des systèmes** (même classement des pipelines que le juge), mais pas pour noter une réponse isolée.

---

## 5. Démonstration

La démonstration montre le système sur des questions du jeu de test :

1. **Une question en français sur un document anglais (q14).** Les passages retrouvés par BM25, par la recherche dense et par l'hybride + rerank sont affichés côte à côte (`python -m rag_analyzer.compare q14`).
   BM25 classe la preuve 4e et la recherche dense 5e ; l'hybride + rerank la remonte en 1re position.
2. **Une question posée en direct** (`python -m rag_analyzer.ask "…"`). Le pipeline affiche :
   - la requête réécrite par le LLM ;
   - les passages envoyés au LLM, avec leur source, leur page et leur parcours de scores (ex. `dense#2 bm25#2 -> rerank=0.94`) ;
   - la réponse citée [1][2].
3. **Une question sans réponse dans le corpus :** le système répond « I cannot answer from the documents » au lieu d'inventer.
4. **La page de résultats** (tableaux et graphiques des expériences), générée depuis les fichiers de résultats.

---

## 6. Conclusion et limites

**Bilan.** Le meilleur pipeline enchaîne :

1. un chunking qui respecte la structure du texte ;
2. BM25 + bge-m3 fusionnés par RRF ;
3. un cross-encoder de reranking ;
4. une réécriture de la question.

Avec le chunking récursif, il atteint un MRR de 0,91 en recherche.
Avec le chunking par titres, il obtient 20 réponses correctes sur 23, sans hallucination sur les questions sans réponse.
Les expériences confirment le cours : la qualité de la réponse est limitée par la qualité de la recherche, et la recherche lexicale et la recherche dense sont complémentaires.

**Limites.**

- **Seulement 23 questions avec réponse :** un écart de moins d'environ 0,05 n'est pas significatif.
- **Le LLM-juge n'a pas été validé** contre une annotation humaine.
- **HyDE et la version agentique ne sont pas terminés.**

**Perspectives.**

- Affiner (fine-tuning) l'encodeur sur des paires question/passage générées par un LLM.
- Valider le juge sur environ 30 réponses annotées à la main.
- Brancher la version agentique sur des outils via MCP (calcul, recherche web).

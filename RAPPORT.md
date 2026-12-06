# RAG Analyzer : évaluation expérimentale d'un système RAG et des représentations du texte

**Projet NLP & IA Générative** — 3IDSD-SD, ENET'Com Sfax, 2026/2027
**Étudiant :** Rami Ayouni — **Enseignante :** N. Trabelsi
**Code :** `github.com/Rami-ayounii/rag-analyzer` (privé)

## 1. Objectif

Construire un système RAG (Retrieval-Augmented Generation) sur un corpus réel. Le système doit répondre à des questions à partir de documents.
Chaque technique vue en cours est **mesurée**, pas seulement implémentée.
Les briques principales sont écrites à la main en Python/numpy, sans LangChain : chunking, BM25, TF-IDF, fusion RRF, Word2Vec et métriques.

- **Corpus :** 44 PDF personnels (rapports, fiches projet, articles), 30 en anglais et 14 en français, soit environ 600 000 mots.
- **Jeu de test :** 29 questions rédigées à la main, chacune avec une réponse de référence et une citation-preuve :
  - 23 questions avec réponse,
  - 4 questions sans réponse dans le corpus,
  - 2 questions de synthèse.
- **Modèles :**
  - Embeddings : bge-m3.
  - Reranker : bge-reranker-v2-m3.
  - Génération : gpt-oss-120b (via Groq).
  - Juge : un second LLM, d'une autre famille.

## 2. Pipeline

```
PDF → Markdown → chunking → index (BM25 + vecteurs bge-m3) → fusion RRF → reranking (cross-encoder) → LLM → réponse citée
```

- **Recherche (retrieval) :** évaluée par Hit@k et MRR. Un chunk est correct s'il contient la citation-preuve.
- **Réponses :** évaluées par un LLM-juge (correcte / partielle / fausse / abstention).

## 3. Partie IA Générative

### 3.1 Chunking × méthode de recherche (MRR, 23 questions)

| Chunking | Dense | BM25 | Hybride (RRF) | Hybride + rerank |
|---|---|---|---|---|
| Fixe 256 tokens | 0,58 | 0,64 | 0,59 | 0,75 |
| Fixe 512 | 0,76 | 0,72 | 0,77 | 0,87 |
| Récursif 512 | 0,69 | 0,73 | 0,75 | **0,91** |
| Structure (titres Markdown) | 0,69 | 0,66 | 0,67 | 0,87 |
| Sémantique | 0,48 | 0,53 | 0,56 | 0,73 |

- **Le reranking cross-encoder est le gain le plus fort**, sur tous les chunkings (+0,10 à +0,17 de MRR).
- **Le chunking sémantique est le moins bon.** Il produit des morceaux trop petits ou mal coupés sur des PDF mal extraits.

### 3.2 Techniques de requête (réponses jugées)

| Configuration | Réponses correctes (sur 23) | Abstentions correctes (sur 4) | Appels LLM |
|---|---|---|---|
| Baseline (fixe 512, dense) | 17 | 4 | 1 |
| + meilleur chunking | 19 | 4 | 1 |
| + hybride + rerank | 19 | 4 | 1 |
| + réécriture de requête | **20** | 4 | 2 |
| + multi-query | **20** | 4 | 2 |

HyDE (12 questions traitées sur 29) et la version agentique ne sont pas terminés à cause du quota quotidien de l'API ; ils ne sont pas comptés ici.

## 4. Partie NLP

### 4.1 Prétraitement (chapitre II)

Recherche lexicale BM25 et TF-IDF. Le TF-IDF est implémenté avec les formules du cours ; les tests retrouvent l'exemple « le chat mange » (0,058).
Chaque variante ajoute une étape à la précédente. MRR moyen sur 3 chunkings :

| Variante | Vocabulaire | TF-IDF | BM25 |
|---|---|---|---|
| Brut | 32 387 | 0,49 | 0,56 |
| + minuscules + accents | 27 442 | 0,53 | 0,62 |
| + mots vides | 27 306 | **0,59** | 0,71 |
| + racinisation (stemming) | 21 915 | 0,55 | **0,71** |
| lemmatisation (spaCy) | 23 989 | 0,50 | 0,68 |

- **BM25 bat TF-IDF partout.** La saturation du tf et la normalisation par la longueur comptent.
- **La suppression des mots vides est le plus gros gain.**
- **La lemmatisation fait moins bien que la racinisation**, et elle est plus lente.
  - Le stemming regroupe davantage de formes (« collecte / collectées » → `collect`).
  - spaCy se trompe sur « allions » (*allier* au lieu de *aller*).

### 4.2 Embeddings statiques vs contextuels (chapitres II et VI)

Word2Vec Skip-gram avec negative sampling, codé en PyTorch et entraîné sur le corpus. Il est comparé à BERT multilingue brut et à bge-m3.
Chunking récursif 512 ; le hasard donne un MRR d'environ 0,003.

| Encodeur | MRR | Hit@5 | Questions interlangues (Hit@5, 4 questions) | Anisotropie |
|---|---|---|---|---|
| BM25 | **0,73** | 0,87 | 0,50 | – |
| Word2Vec (moyenne pondérée IDF) | 0,37 | 0,61 | 0,00 | 0,50 |
| BERT brut, vecteur [CLS] | 0,01 | 0,00 | 0,00 | **0,86** |
| bge-m3 | 0,69 | **0,96** | **1,00** | 0,47 |

- **BERT brut ne vaut pas mieux que le hasard.** Ses vecteurs forment un cône étroit : le cosinus moyen entre deux textes sans rapport vaut 0,86 (anisotropie).
  C'est l'entraînement contrastif de bge-m3 qui corrige ce problème.
- **Word2Vec, entraîné en 25 s, dépasse largement BERT brut**, mais reste loin derrière BM25 et bge-m3 :
  - la moyenne efface les chiffres exacts,
  - il n'y a qu'un vecteur par mot,
  - il n'existe aucun lien entre le français et l'anglais.
- **Seul bge-m3 gère les questions interlangues.**

### 4.3 Métriques de génération (chapitre VI)

BLEU, ROUGE et BERTScore, implémentés à la main, sur 127 réponses, comparés au LLM-juge.
L'AUC est la capacité à séparer les réponses correctes des autres (0,5 = hasard).

| Métrique | AUC vs juge |
|---|---|
| BLEU-4 | 0,70 |
| ROUGE-1 F1 | 0,71 |
| **ROUGE-1 rappel** | **0,89** |
| BERTScore F1 | 0,74 |
| BERTScore rappel | 0,83 |

- **Les métriques orientées rappel sont les plus fiables.** Les réponses (environ 20 mots) sont plus longues que les références (environ 10 mots), donc la précision pénalise des mots qui ne sont pas faux.
- **BERTScore n'apporte rien de plus que ROUGE ici.** Les faits clés sont des nombres, qui se correspondent exactement ou pas du tout.
- **Bon outil pour comparer des systèmes, pas pour noter une réponse.** Au niveau des configurations, toutes les métriques classent les pipelines comme le juge (Spearman 0,97). Réponse par réponse, elles restent trop bruitées.

## 5. Conclusion et limites

- **Le meilleur pipeline :** chunking récursif, BM25 + bge-m3 fusionnés par RRF, puis un reranker cross-encoder. Il atteint MRR 0,91 et 20/23 réponses correctes.
- **Recherche lexicale et dense sont complémentaires :**
  - BM25 pour les nombres et les noms propres,
  - bge-m3 pour les paraphrases et les questions interlangues.
- **Limites :**
  - Seulement 23 questions : un écart de moins d'environ 0,05 n'est pas significatif.
  - Le LLM-juge n'a pas été validé contre une annotation humaine.
  - Les variantes HyDE et agentique ne sont pas terminées.

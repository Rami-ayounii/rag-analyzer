"""Tests for the NLG metrics (NLP course, Ch. VI part 2)."""

import math

import pytest

from rag_analyzer.nlg import (auc, bertscore_pair, bleu, clean, lcs_length, rescale, rouge_l, rouge_n,
                              spearman, token_embeddings, words)

REF = words("Le chat est sur le tapis.")
PARAPHRASE = words("Le félin est assis au-dessus de la moquette.")  # course "Modèle A": good meaning
SCRAMBLED = words("Le le chat tapis sur est.")                      # course "Modèle B": no meaning


def test_clean_removes_citations_and_markdown():
    assert clean("The report says **7 new jobs**【1†L1-L9】 [2] (source 3).").split() == \
        ["The", "report", "says", "7", "new", "jobs", "."]


def test_bleu_identical_is_one_and_disjoint_is_zero():
    assert bleu(REF, REF) == pytest.approx(1.0)
    assert bleu(words("totally different words"), REF) == 0.0


def test_bleu_clipping():
    # "le le le le": 4 unigrams but "le" occurs only twice in the reference -> clipped precision 2/4.
    cand = ["le", "le", "le", "le"]
    p1 = 2 / 4
    # No 2/3/4-gram matches, so +1 smoothing gives (0+1)/(count+1):
    # 3 bigrams -> 1/4, 2 trigrams -> 1/3, 1 four-gram -> 1/2.
    expected_logp = (math.log(p1) + math.log(1 / 4) + math.log(1 / 3) + math.log(1 / 2)) / 4
    bp = math.exp(1 - len(REF) / len(cand))  # candidate shorter than the reference
    assert bleu(cand, REF) == pytest.approx(bp * math.exp(expected_logp))


def test_brevity_penalty_hurts_short_answers():
    assert bleu(["chat", "tapis"], REF) < bleu(REF[:5], REF)


def test_rouge_course_example_lexical_metrics_are_fooled():
    # The scrambled sentence reuses the reference words: lexical overlap rewards it...
    assert rouge_n(SCRAMBLED, REF, 1)["r"] > rouge_n(PARAPHRASE, REF, 1)["r"]
    # ...but word order breaks its bigrams and its longest common subsequence.
    assert rouge_n(SCRAMBLED, REF, 2)["f"] < rouge_n(SCRAMBLED, REF, 1)["f"]
    assert rouge_l(SCRAMBLED, REF)["f"] < 1.0


def test_lcs():
    assert lcs_length(list("ABCBDAB"), list("BDCABA")) == 4
    assert lcs_length([], ["a"]) == 0


def test_rescale():
    assert rescale(0.85, 0.85) == 0.0
    assert rescale(1.0, 0.85) == pytest.approx(1.0)


def test_spearman_and_auc():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert auc([0.9, 0.8, 0.1], [True, True, False]) == 1.0
    assert auc([0.5, 0.5], [True, False]) == 0.5


def test_bertscore_identical_and_paraphrase():
    ref, same, para, other = token_embeddings([
        "Le chat est sur le tapis.",
        "Le chat est sur le tapis.",
        "Le félin est assis sur la moquette.",
        "Le budget total du projet est de 10 MDT.",
    ])
    assert bertscore_pair(same, ref)["f"] == pytest.approx(1.0, abs=1e-3)
    assert bertscore_pair(para, ref)["f"] > bertscore_pair(other, ref)["f"]

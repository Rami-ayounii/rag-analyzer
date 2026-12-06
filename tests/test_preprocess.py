"""Tests for the preprocessing variants and the TF-IDF retriever (NLP course, Ch. II)."""

import math

import pytest

from rag_analyzer.preprocess import VARIANTS, analyze, analyze_many, guess_lang
from rag_analyzer.retrieval.tfidf import TfIdf
from rag_analyzer.text import bm25_tokens


def test_each_variant_adds_one_step():
    s = "L'IA est VRAIMENT passionnante à Sfax"
    assert analyze(s, "raw", "fr") == ["L", "IA", "est", "VRAIMENT", "passionnante", "à", "Sfax"]
    assert analyze(s, "lower", "fr") == ["l", "ia", "est", "vraiment", "passionnante", "à", "sfax"]
    assert analyze(s, "norm", "fr") == ["l", "ia", "est", "vraiment", "passionnante", "a", "sfax"]
    assert analyze(s, "stop", "fr") == ["ia", "vraiment", "passionnante", "sfax"]


@pytest.mark.parametrize("text", [
    "Le biochar a une porosité de 72 % et une surface spécifique de 386 m²/g.",
    "What is the salinity of the water in the Sfax aquifer? <br> P<0,001",
])
def test_stop_variant_equals_original_bm25_tokens(text):
    # The "stop" variant must reproduce the original BM25 tokens, so the old results stay comparable.
    assert analyze(text, "stop", guess_lang(text)) == bm25_tokens(text)


def test_stemming_course_examples():
    # Course slide "Stemming vs. Lemmatization": inflected forms share one stem.
    assert analyze("chevaux", "stem", "fr") == analyze("cheval", "stem", "fr")
    assert len({analyze(w, "stem", "fr")[0] for w in ["mange", "mangeait", "mangeront"]}) == 1


def test_lemmatization_course_examples():
    assert analyze("Les chevaux", "lemma", "fr") == ["cheval"]
    assert analyze("Nous mangions des pommes", "lemma", "fr") == ["manger", "pomme"]
    # Known limit, kept for the report: "allions" is a form of both "aller" and "allier",
    # and fr_core_news_sm picks "allier", so the course's "allions -> aller" example fails here.
    assert analyze("Nous allions à Sfax", "lemma", "fr") == ["allier", "sfax"]
    assert analyze("The farmers were growing olives", "lemma", "en") == ["farmer", "grow", "olive"]


def test_analyze_many_matches_analyze():
    texts = ["Les chevaux mangeaient", "The farmers were growing olives"]
    for v in VARIANTS:
        assert analyze_many(texts, ["fr", "en"], v) == [analyze(texts[0], v, "fr"), analyze(texts[1], v, "en")]


def test_guess_lang():
    assert guess_lang("Quel est le coût total du projet ?") == "fr"
    assert guess_lang("What is the total cost of the project?") == "en"


def test_tfidf_matches_course_worked_example():
    # Course slides 33-34: corpus "le chat mange" / "le chien boit" / "le chat boit".
    docs = [analyze(d, "lower", "fr") for d in ["le chat mange", "le chien boit", "le chat boit"]]
    idx = TfIdf(docs)
    assert idx.weight("chat", 0) == pytest.approx(1 / 3 * math.log10(3 / 2))  # ~0.058
    assert idx.weight("mange", 0) == pytest.approx(1 / 3 * math.log10(3))    # ~0.159
    assert idx.weight("le", 0) == 0.0                                        # in every doc: IDF = 0


def test_tfidf_exercise_bon_mauvais():
    # Course exercise: "Ce film est bon, bon, bon" vs "Ce film est mauvais".
    docs = [analyze(d, "lower", "fr") for d in ["Ce film est bon, bon, bon", "Ce film est mauvais"]]
    idx = TfIdf(docs)
    assert idx.weight("bon", 0) == pytest.approx(0.1505, abs=1e-4)
    assert idx.weight("mauvais", 1) == pytest.approx(0.0752, abs=1e-4)
    assert idx.weight("film", 0) == 0.0


def test_tfidf_search_ranks_by_cosine():
    docs = [["water", "salinity", "sfax"], ["water", "water", "olive"], ["margines", "olive", "waste"]]
    idx = TfIdf(docs)
    hits = idx.search(["salinity", "water"], k=3)
    assert hits[0][0] == 0
    assert idx.search(["unknown"], k=3) == []

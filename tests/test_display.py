"""Tests for how the demo page shows passages (rag_analyzer/web/display.py)."""

from rag_analyzer.text import normalize_for_match
from rag_analyzer.web import display


def joined(segs):
    return "".join(s["t"] for s in segs)


def test_clean_removes_markup_but_keeps_words():
    raw = ("<!-- page: 3 -->\n## **MATERIALS AND METHODS**\n"
           "The <mark>optimal level</mark> is<br>2 m<sup>3</sup>, *see* <u>Table 1</u>.\n"
           "| Param | Value |\n|---|---|\n| pH | 7,45 |\n- first item")
    out = display.clean(raw)
    for leftover in ("<", ">", "**", "##", "|---|", "page: 3"):
        assert leftover not in out
    assert "MATERIALS AND METHODS" in out
    assert "The optimal level is 2 m3, see Table 1." in out
    assert "pH · 7,45" in out
    assert "• first item" in out


def test_clean_keeps_comparisons_that_look_like_tags():
    assert "P<0,001" in display.clean("significant (P<0,001)")


def test_find_evidence_maps_back_to_the_clean_text():
    text = display.clean("Intro. The optimal level of this water <mark>table</mark> located at 2 meters of depth. End.")
    ev = [normalize_for_match("optimal level of this water table located at 2 meters of depth")]
    a, b = display.find_evidence(text, ev)
    assert text[a:b] == "optimal level of this water table located at 2 meters of depth"


def test_find_evidence_survives_broken_accents_and_case():
    text = "La surface spe cifique est de 386 m²/g."
    a, b = display.find_evidence(text, [normalize_for_match("surface spécifique est de 386")])
    assert text[a:b] == "surface spe cifique est de 386"
    assert display.find_evidence(text, [normalize_for_match("absent quote")]) is None


def test_snippet_centres_on_the_evidence_and_marks_it():
    text = "Header line. " + "Filler sentence about nothing. " * 40 + "The answer is 2 meters. " + "More. " * 30
    proof = display.find_evidence(text, [normalize_for_match("The answer is 2 meters")])
    out = display.snippet(text, proof, set(), width=200)
    assert joined(out["full"]) == text                       # nothing lost, only split
    assert any(s["hl"] == "proof" and "2 meters" in s["t"] for s in out["snippet"])
    assert out["cut_before"] and out["cut_after"]
    assert len(joined(out["snippet"])) <= 200


def test_snippet_without_evidence_goes_where_the_question_words_are():
    text = "Unrelated opening. " * 30 + "La capacité de dessalement de la Tunisie est de 250 000 m3/jour. " + "Autre. " * 30
    terms = display.query_terms("Quelle est la capacité de dessalement actuelle de la Tunisie ?")
    out = display.snippet(text, None, terms, width=180)
    shown = joined(out["snippet"])
    assert "250 000" in shown
    assert {s["t"].lower() for s in out["snippet"] if s["hl"] == "term"} >= {"capacité", "dessalement", "tunisie"}


def test_short_text_is_shown_whole():
    out = display.snippet("Short passage.", None, set(), width=300)
    assert joined(out["snippet"]) == "Short passage." and not out["cut_before"] and not out["cut_after"]


def test_badges_are_readable():
    assert display.badges("dense#1 bm25#3 -> rerank=0.97") == [
        {"label": "Dense", "value": "1er", "kind": "rank"},
        {"label": "BM25", "value": "3e", "kind": "rank"},
        {"label": "Reranker", "value": "0,97", "kind": "score"},
    ]
    assert display.badges("bm25=24.961") == [{"label": "Score BM25", "value": "24,96", "kind": "score"}]


def test_short_title():
    title, folder = display.short_title(
        "Water Salinity/an-assessment-of-the-impact-of-underground-water-level-on-soil-salinity-and-date-palms-production.pdf")
    assert folder == "Water Salinity"
    assert title.startswith("An assessment of the impact") and title.endswith("…") and len(title) <= 66
    assert display.short_title("Zairi_hydrogeol.pdf") == ("Zairi hydrogeol", "")

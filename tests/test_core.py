"""Tests for the mechanics every experiment depends on. Run: python -m pytest -q"""

from rag_analyzer.chunking.fixed import chunk_fixed
from rag_analyzer.chunking.parent_child import chunk_parent_child
from rag_analyzer.chunking.recursive import chunk_recursive
from rag_analyzer.chunking.structure import chunk_structure, sections
from rag_analyzer.evaluate import pack_budget, score_retrieval
from rag_analyzer.retrieval.bm25 import BM25
from rag_analyzer.retrieval.hybrid import rrf
from rag_analyzer.schema import Chunk, Document, RetrievedChunk
from rag_analyzer.text import count_tokens, normalize_for_match

TEXT = """# Report

Intro paragraph about the project. It has two sentences.

## Results

The biochar porosity is 72 %. The surface is 386 m²/g.

| Param | Value |
|---|---|
| pH | 7,45 |

## Conclusion

""" + "Long filler sentence about nothing in particular. " * 120


def doc(text=TEXT):
    return Document("d", "Folder/report.pdf", "Folder", text, [0, len(text) // 2], "en")


def test_fixed_sizes_and_overlap():
    cs = chunk_fixed(doc(), size=100, overlap=20)
    assert all(c.n_tokens <= 102 for c in cs)
    for a, b in zip(cs, cs[1:]):
        assert b.start < a.end, "consecutive chunks must overlap"
    assert cs[0].start == 0 and cs[-1].end == len(TEXT)


def test_recursive_respects_size_and_paragraphs():
    cs = chunk_recursive(doc(), size=100, overlap=0)
    assert all(c.n_tokens <= 110 for c in cs)
    # The short Results section fits in one chunk, so the porosity fact is not cut.
    assert any("72 %" in c.text and "386" in c.text for c in cs)


def test_structure_breadcrumb_prefix():
    crumbs = [c for _, _, c in sections(doc())]
    assert "report > Report > Results" in crumbs
    cs = chunk_structure(doc(), max_size=200, min_size=5)
    res = next(c for c in cs if "72 %" in c.text)
    assert res.text.startswith("report > Report > Results")


def test_parent_child_context_is_bigger():
    cs = chunk_parent_child(doc(), parent_size=300, child_size=40, min_section=5)
    assert all(c.n_tokens < count_tokens(c.llm_text) or c.text == c.llm_text for c in cs)
    assert len({c.group_id for c in cs}) < len(cs), "several children share a parent"


def test_page_tracking():
    d = doc()
    assert d.page_at(0) == 1 and d.page_at(len(TEXT) - 1) == 2


def test_normalize_keeps_less_than_and_fixes_broken_accents():
    assert "p<0,001" in normalize_for_match("difference P<0,001 significative")
    assert normalize_for_match("Surface spe cifique") == normalize_for_match("Surface spécifique")
    assert normalize_for_match("**Porosite** <br> 72 %") == normalize_for_match("Porosite 72 %")


def _chunks(texts):
    return [Chunk(f"d#{i}", "d", t, 0, len(t), 1, count_tokens(t)) for i, t in enumerate(texts)]


def test_bm25_prefers_rare_term():
    cs = _chunks(["water salinity in Sfax", "water water water", "Salem Elfarji collects margines"])
    bm = BM25(cs)
    assert bm.search("Elfarji", 3)[0][0] == 2
    assert bm.search("salinity water", 3)[0][0] == 0


def test_rrf_rewards_agreement():
    fused = rrf({"a": [(1, 0), (2, 0), (3, 0)], "b": [(3, 0), (2, 0), (9, 0)]})
    assert fused[0][0] in (2, 3) and fused[-1][0] in (1, 9)


def test_budget_packing_and_scoring(monkeypatch):
    cs = _chunks(["x " * 1500, "Porosité : 72 %", "y " * 900])
    res = [RetrievedChunk(c, 1.0, i + 1) for i, c in enumerate(cs)]
    packed = pack_budget(res, budget=1600)
    assert [r.rank for r in packed] == [1, 2]  # third does not fit
    q = {"id": "t", "category": "number", "evidence": ["Porosite : 72 %"], "source_doc": ["x.pdf"]}
    import rag_analyzer.evaluate as ev
    monkeypatch.setattr(ev, "docs_by_id", lambda: {"d": Document("d", "x.pdf", "x", "", [0], "en")})
    m = score_retrieval(q, res, budget=1600)
    assert m["first_rank"] == 2 and m["hit@1"] is False and m["hit@3"] is True and m["budget_hit"]

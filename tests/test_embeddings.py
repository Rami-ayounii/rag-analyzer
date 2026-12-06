"""Tests for Word2Vec (SGNS), the document encoders and the anisotropy measure."""

import numpy as np

from rag_analyzer.encoders import RawBert, Word2VecMean, anisotropy
from rag_analyzer.word2vec import build_vocab, neighbours, train, training_pairs


def test_training_pairs_stay_inside_a_document():
    ids = np.array([0, 1, 2, 3, 4])
    doc = np.array([0, 0, 0, 1, 1])
    c, o = training_pairs(ids, doc, window=2)
    pairs = set(zip(c.tolist(), o.tolist()))
    assert (0, 1) in pairs and (1, 0) in pairs and (0, 2) in pairs
    assert (2, 3) not in pairs and (1, 3) not in pairs  # 3 is in another document
    assert (3, 4) in pairs


def test_build_vocab_min_count():
    vocab, counts = build_vocab([["a", "b", "a"], ["a", "c"]], min_count=2)
    assert vocab == ["a"] and counts.tolist() == [3]


def test_sgns_learns_distributional_similarity():
    # "chat" and "chien" share their contexts; "voiture" and "camion" share others (Firth).
    rng = np.random.default_rng(0)
    sents = []
    for _ in range(300):
        animal = ["chat", "chien"][rng.integers(2)]
        vehicle = ["voiture", "camion"][rng.integers(2)]
        sents.append(["le", animal, "mange", "et", "dort", "sur", "le", "tapis"])
        sents.append(["la", vehicle, "roule", "vite", "sur", "la", "route", "goudronnee"])
    vocab, W = train(sents, dim=16, window=2, negatives=3, epochs=15, min_count=1,
                     subsample=1.0, batch_size=512, lr=0.01, verbose=False)
    sims = dict(neighbours("chat", vocab, W, k=len(vocab)))
    assert sims["chien"] > sims["voiture"] and sims["chien"] > sims["camion"]


def _w2v_encoder(idf: bool) -> Word2VecMean:
    """A Word2VecMean with a tiny hand-made vocabulary (no training needed)."""
    enc = Word2VecMean.__new__(Word2VecMean)
    enc.idf_weighting, enc.name = idf, "test"
    enc.index = {"olive": 0, "huile": 1, "eau": 2}
    enc.vectors = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    enc.idf = {}
    return enc


def test_w2v_mean_skips_unknown_and_stop_words():
    enc = _w2v_encoder(idf=False)
    v = enc.encode_query("l'huile d'olive du projet")  # "projet" unknown, "du" a stop word
    assert np.allclose(v, np.array([1, 1]) / np.sqrt(2))
    assert not enc.encode_query("totally unknown words").any()


def test_w2v_idf_weighting_downweights_common_words():
    enc = _w2v_encoder(idf=True)
    vecs = enc.encode_passages(["olive eau", "huile eau", "eau"])  # "eau" in every passage -> IDF 0
    assert np.allclose(vecs[0], [1, 0]) and np.allclose(vecs[1], [0, 1])


def test_anisotropy():
    rng = np.random.default_rng(0)
    spread = rng.normal(size=(500, 64))
    spread /= np.linalg.norm(spread, axis=1, keepdims=True)
    cone = spread * 0.1 + np.ones(64)
    cone /= np.linalg.norm(cone, axis=1, keepdims=True)
    assert abs(anisotropy(spread)) < 0.05
    assert anisotropy(cone) > 0.9


def test_mean_pooling_ignores_padding():
    enc = RawBert("mean")
    alone = enc._encode(["Le biochar"])[0]
    padded = enc._encode(["Le biochar", "Une phrase beaucoup plus longue qui force du padding dans le lot."])[0]
    assert np.allclose(alone, padded, atol=2e-2)  # fp16 on GPU: small numerical differences

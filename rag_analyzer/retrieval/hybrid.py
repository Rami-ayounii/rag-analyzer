"""Hybrid retrieval with Reciprocal Rank Fusion (RRF).

Dense scores (cosine ~0.3-0.8) and BM25 scores (0-40+) are on incomparable
scales, so instead of adding scores RRF adds *ranks*:

    rrf(d) = sum over retrievers r of  1 / (k + rank_r(d)),   k = 60

A chunk ranked 1st by one retriever and absent from the other gets 1/61; a
chunk ranked 5th by both gets 2/65, which is more. RRF rewards agreement, needs
no tuning, and ignores score calibration. k=60 comes from the original paper
(Cormack et al., 2009); it damps the advantage of the very top ranks.
"""


def rrf(rankings: dict[str, list[tuple[int, float]]], k: int = 60) -> list[tuple[int, float, str]]:
    fused: dict[int, float] = {}
    why: dict[int, list[str]] = {}
    for name, ranking in rankings.items():
        for rank, (idx, _) in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
            why.setdefault(idx, []).append(f"{name}#{rank}")
    order = sorted(fused, key=fused.get, reverse=True)
    return [(i, fused[i], " ".join(why[i])) for i in order]

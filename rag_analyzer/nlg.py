"""Reference-based NLG metrics, from scratch (NLP course, Ch. VI part 2).

The generated answers are compared with the reference answers in questions.yaml:

    BLEU-4     precision of 1- to 4-grams, with clipping and a brevity penalty
               (the translation metric: "did I say only correct words?")
    ROUGE-1/2  unigram / bigram overlap, as precision, recall and F1
    ROUGE-L    longest common subsequence (word order, gaps allowed)
               (the summarization metrics: "did I cover the reference?")
    BERTScore  token embeddings of both texts, each token matched to its most
               similar token on the other side (cosine): robust to synonyms,
               paraphrases and even a change of language.

Then each metric is compared with the LLM judge's verdict on the same answers:
does the cheap automatic metric agree with the (expensive) judge?

ROUGE-1 F1 is the same quantity as the SQuAD "token F1" from the course's QA
slides (multiset overlap of words), so it is not computed twice.
"""

import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np

from .preprocess import analyze

# ------------------------------------------------------------------ cleaning

# Citation markers the generator adds: 【1†L1-L9】, [1], [2, 3], (source 1)
_CITE = re.compile(r"【[^】]*】|\[\d+(?:\s*[,–-]\s*\d+)*\]|\(source\s*\d+\)", re.I)


def clean(text: str) -> str:
    """Remove citation markers and Markdown emphasis, which are not part of the answer's content."""
    text = _CITE.sub(" ", text or "")
    return re.sub(r"[*_`#]+", "", text)


def words(text: str) -> list[str]:
    """Lowercased, accent-free words: the 'norm' variant of step 1 (no stop-word removal,
    because BLEU and ROUGE score function words too)."""
    return analyze(clean(text), "norm", "en")


# ------------------------------------------------------------------ BLEU / ROUGE

def ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def bleu(candidate: list[str], reference: list[str], max_n: int = 4) -> float:
    """Sentence BLEU with clipping, brevity penalty and +1 smoothing for n > 1.

    Clipping: a candidate n-gram counts at most as often as it appears in the
    reference, so "le le le" cannot score by repeating "le".
    Smoothing (Lin & Och 2004): short answers often have no matching 4-gram,
    which would make the geometric mean 0 for an otherwise good answer.
    """
    if not candidate or not reference:
        return 0.0
    log_p = 0.0
    for n in range(1, max_n + 1):
        cand, ref = ngrams(candidate, n), ngrams(reference, n)
        clipped = sum(min(c, ref[g]) for g, c in cand.items())
        total = sum(cand.values())
        if n == 1:
            if clipped == 0:
                return 0.0
            p = clipped / total
        else:
            p = (clipped + 1) / (total + 1)
        log_p += math.log(p) / max_n
    c, r = len(candidate), len(reference)
    bp = 1.0 if c > r else math.exp(1 - r / c)
    return bp * math.exp(log_p)


def _prf(overlap: int, n_cand: int, n_ref: int) -> dict:
    p = overlap / n_cand if n_cand else 0.0
    r = overlap / n_ref if n_ref else 0.0
    return {"p": p, "r": r, "f": 2 * p * r / (p + r) if p + r else 0.0}


def rouge_n(candidate: list[str], reference: list[str], n: int) -> dict:
    cand, ref = ngrams(candidate, n), ngrams(reference, n)
    overlap = sum((cand & ref).values())
    return _prf(overlap, sum(cand.values()), sum(ref.values()))


def lcs_length(a: list[str], b: list[str]) -> int:
    """Longest common subsequence, dynamic programming over one row at a time."""
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(candidate: list[str], reference: list[str]) -> dict:
    return _prf(lcs_length(candidate, reference), len(candidate), len(reference))


# ------------------------------------------------------------------ BERTScore

BERTSCORE_MODEL = "BAAI/bge-m3"  # XLM-RoBERTa-large backbone, already downloaded for retrieval
BERTSCORE_LAYER = 17             # the layer bert-score uses for xlm-roberta-large


@lru_cache(maxsize=1)
def _bert():
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BERTSCORE_MODEL)
    model = AutoModel.from_pretrained(BERTSCORE_MODEL)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    if device == "cuda":
        model.half()
    return tok, model, device


def token_embeddings(texts: list[str], batch_size: int = 16) -> list[np.ndarray]:
    """One (n_tokens, d) matrix of unit vectors per text; special tokens (<s>, </s>) removed."""
    import torch
    tok, model, device = _bert()
    out = []
    for i in range(0, len(texts), batch_size):
        batch = [clean(t) for t in texts[i:i + batch_size]]
        enc = tok(batch, padding=True, truncation=True, max_length=512,
                  return_tensors="pt", return_special_tokens_mask=True)
        special = enc.pop("special_tokens_mask")
        with torch.no_grad():
            hidden = model(**{k: v.to(device) for k, v in enc.items()},
                           output_hidden_states=True).hidden_states[BERTSCORE_LAYER]
        hidden = torch.nn.functional.normalize(hidden.float(), dim=-1).cpu().numpy()
        keep = (enc["attention_mask"] == 1) & (special == 0)
        out.extend(hidden[j][keep[j].numpy()] for j in range(len(batch)))
    return out


def bertscore_pair(cand: np.ndarray, ref: np.ndarray) -> dict:
    """Greedy matching: precision = each candidate token's best cosine with the reference,
    recall = each reference token's best cosine with the candidate."""
    if len(cand) == 0 or len(ref) == 0:
        return {"p": 0.0, "r": 0.0, "f": 0.0}
    sim = cand @ ref.T
    p, r = float(sim.max(axis=1).mean()), float(sim.max(axis=0).mean())
    return {"p": p, "r": r, "f": 2 * p * r / (p + r) if p + r else 0.0}


def rescale(score: float, baseline: float) -> float:
    """Raw BERTScores bunch up near 0.8-0.9 even for unrelated texts. Rescaling with the
    score of unrelated pairs (baseline -> 0, identical -> 1) spreads them out; it does
    not change the ranking."""
    return (score - baseline) / (1 - baseline)


# ------------------------------------------------------------------ agreement with the judge

def ranks(x: list[float]) -> np.ndarray:
    """Ranks with ties averaged (the judge's scores 0 / 0.5 / 1 tie a lot)."""
    x = np.asarray(x, dtype=float)
    order = x.argsort()
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        r[x == v] = r[x == v].mean()
    return r


def spearman(x: list[float], y: list[float]) -> float:
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


METRICS = ["bleu", "rouge1_p", "rouge1_r", "rouge1_f", "rouge2_f", "rougeL_f", "bert_p", "bert_r", "bert_f"]


def score_generation(generation: dict, questions: dict[str, dict]) -> dict:
    """Score every answer of every generation config that has a textual reference."""
    rows = []
    for config, v in generation.items():
        for r in v["questions"]:
            q = questions[r["id"]]
            if q["category"] in ("unanswerable", "synthesis"):
                continue  # meta reference ("Not in the documents") or no reference at all
            rows.append({"config": config, "id": r["id"], "category": q["category"],
                         "language": q.get("language"), "answer": r["answer"], "reference": q["answer"],
                         "judge": r["judge"]["label"], "judge_score": r["judge"]["score"]})

    cand_emb = token_embeddings([r["answer"] for r in rows])
    ref_ids = sorted({r["id"] for r in rows})
    ref_emb = dict(zip(ref_ids, token_embeddings([questions[i]["answer"] for i in ref_ids])))

    # Baseline = average BERTScore of an answer against the references of OTHER questions.
    pairs = [bertscore_pair(cand_emb[i], ref_emb[j])
             for i, r in enumerate(rows) for j in ref_ids if j != r["id"]]
    base = {k: float(np.mean([p[k] for p in pairs])) for k in ("p", "r", "f")}

    for i, r in enumerate(rows):
        c, ref = words(r["answer"]), words(r["reference"])
        r1, r2, rl = rouge_n(c, ref, 1), rouge_n(c, ref, 2), rouge_l(c, ref)
        bs = bertscore_pair(cand_emb[i], ref_emb[r["id"]])
        r.update(bleu=bleu(c, ref), rouge1_p=r1["p"], rouge1_r=r1["r"], rouge1_f=r1["f"],
                 rouge2_f=r2["f"], rougeL_f=rl["f"], len_answer=len(c), len_reference=len(ref),
                 bert_raw_f=bs["f"], **{f"bert_{k}": rescale(bs[k], base[k]) for k in ("p", "r", "f")})

    correct = [r["judge"] == "correct" for r in rows]
    judge = [r["judge_score"] for r in rows]
    agreement = {m: {"spearman": spearman([r[m] for r in rows], judge),
                     "auc_correct": auc([r[m] for r in rows], correct),
                     "mean": float(np.mean([r[m] for r in rows]))} for m in METRICS + ["bert_raw_f"]}
    per_config = {}
    for config in generation:
        rs = [r for r in rows if r["config"] == config]
        if rs:
            per_config[config] = {"n": len(rs), "judge": float(np.mean([r["judge_score"] for r in rs])),
                                  **{m: float(np.mean([r[m] for r in rs])) for m in METRICS}}
    return {"bertscore_baseline": base, "agreement": agreement, "per_config": per_config, "rows": rows}


def auc(scores: list[float], positive: list[bool]) -> float:
    """Probability that a random correct answer gets a higher metric than a random
    not-correct one (ties count half). 0.5 = the metric cannot tell them apart."""
    pos = [s for s, p in zip(scores, positive) if p]
    neg = [s for s, p in zip(scores, positive) if not p]
    if not pos or not neg:
        return float("nan")
    wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))

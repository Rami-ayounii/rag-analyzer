"""LLM-as-judge: grade a generated answer against the reference answer.

Labels
  correct    states the reference facts, nothing contradicting them
  partial    some required facts right, some missing (e.g. 1 of 2 parts)
  wrong      contradicts the reference or answers something else
  abstained  said it cannot answer
For unanswerable questions, "abstained" is the right behaviour and a confident
answer is a hallucination.

Judges are biased (leniency, preference for long answers), so spot-check a
sample by hand before trusting the numbers.
"""

import os

from .llm import generate, parse_json


def judge_model() -> str | None:
    """A separate judge model (JUDGE_MODEL in .env) avoids self-preference bias and,
    on Groq, uses a separate daily token quota."""
    return os.getenv("JUDGE_MODEL") or None

FACT_PROMPT = """You grade an AI answer against a reference answer.

Question: {question}
Reference answer: {reference}
AI answer: {answer}

Labels:
- "correct": contains the key facts of the reference (wording and language may differ), no contradiction.
- "partial": some key facts right but others missing or wrong.
- "wrong": key facts wrong, or answers a different question.
- "abstained": the AI says it cannot answer / the documents do not say.

Reply with JSON only: {{"label": "...", "reason": "<one sentence>"}}"""

SYNTH_PROMPT = """You grade an AI answer to an open analytical question against a rubric.

Question: {question}
AI answer: {answer}

Rubric (score each criterion 0 = absent, 1 = partly met, 2 = fully met):
{rubric}

Reply with JSON only: {{"scores": [<one integer per criterion>], "reason": "<two sentences>"}}"""


def judge(q: dict, answer: str) -> dict:
    if q["category"] == "synthesis":
        rubric = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(q["rubric"]))
        r = generate(SYNTH_PROMPT.format(question=q["question"], answer=answer, rubric=rubric),
                     max_tokens=300, json_mode=True, model=judge_model())
        d = parse_json(r.text)
        scores = [int(s) for s in d.get("scores", [])][:len(q["rubric"])]
        return {"label": "rubric", "score": sum(scores) / (2 * len(q["rubric"])) if scores else 0.0,
                "scores": scores, "reason": d.get("reason", "")}

    r = generate(FACT_PROMPT.format(question=q["question"], reference=q["answer"], answer=answer),
                 max_tokens=150, json_mode=True, model=judge_model())
    d = parse_json(r.text)
    label = d.get("label", "wrong")
    if q["category"] == "unanswerable":
        # The reference itself says "not in the documents", so a judge may call an abstention "correct".
        verdict = "correct" if label in ("abstained", "correct") else "hallucinated"
    else:
        verdict = label if label in ("correct", "partial", "wrong") else "abstained"
    score = {"correct": 1.0, "partial": 0.5}.get(verdict, 0.0)
    return {"label": verdict, "score": score, "reason": d.get("reason", "")}

"""Text preprocessing for lexical retrieval (NLP course, Ch. II: the preprocessing pipeline).

Each variant adds one step to the previous one, so comparing neighbours measures
exactly one step:

    raw     \\w+ words, case and accents kept, nothing removed
    lower   + lowercasing                     ("IA", "Ia" -> "ia")
    norm    + accent stripping                ("salinité" -> "salinite")
    stop    + stop-word removal               (this is the original bm25_tokens behaviour)
    stem    + Snowball stemming (FR or EN)    ("chevaux" -> "cheval", "mangeait" -> "mang")
    lemma   stop, but words are spaCy lemmas  ("allions" -> "aller")

Stemming cuts word endings with rules: it's fast, but the result is not always
a real word. Lemmatization uses a dictionary and part-of-speech tags: it's slower
and more precise. Both need to know the language, so each chunk uses its
document's language, and a query's language is guessed from its stop words.
"""

import re
from functools import lru_cache

from .text import _STOP, _TAGS, strip_accents

VARIANTS = ("raw", "lower", "norm", "stop", "stem", "lemma")

_WORD = re.compile(r"\w+")

# Small, unambiguous function-word lists used only to guess a query's language.
_FR = set("le la les un une des du de et est sont dans pour sur avec que qui quel quelle quels quelles "
          "combien au aux ce cette ces il elle nous vous pas".split())
_EN = set("the a an of and is are in on for with that which what who how many does do was were "
          "this these it its by from".split())


def guess_lang(text: str) -> str:
    """'fr' or 'en', from which language's function words appear more often (ties -> 'en')."""
    words = [w.lower() for w in _WORD.findall(text)]
    fr = sum(w in _FR for w in words)
    en = sum(w in _EN for w in words)
    return "fr" if fr > en else "en"


@lru_cache(maxsize=None)
def _stemmer(lang: str):
    from nltk.stem.snowball import SnowballStemmer
    return SnowballStemmer("french" if lang == "fr" else "english")


@lru_cache(maxsize=None)
def _nlp(lang: str):
    import spacy
    name = "fr_core_news_sm" if lang == "fr" else "en_core_web_sm"
    # Only the tagger / lemmatizer are needed: the parser and NER would just cost time.
    return spacy.load(name, disable=["parser", "ner"])


def _keep(word: str) -> bool:
    """Stop-word and length filter, applied to the lowercased, accent-free form."""
    w = strip_accents(word)
    return w not in _STOP and (len(w) > 1 or w.isdigit())


def _finish(words: list[str], variant: str, lang: str) -> list[str]:
    """Apply the steps after word splitting (shared by analyze and analyze_many)."""
    if variant == "raw":
        return words
    words = [w.lower() for w in words]
    if variant == "lower":
        return words
    if variant == "norm":
        return [strip_accents(w) for w in words]
    words = [w for w in words if _keep(w)]
    if variant == "stem":
        # Stem BEFORE stripping accents: the French Snowball rules read the accents.
        stem = _stemmer(lang).stem
        words = [stem(w) for w in words]
    return [strip_accents(w) for w in words]


def _lemma_words(doc) -> list[str]:
    """Lemmas of a spaCy Doc, split into \\w+ pieces (a lemma like "l'" yields "l").

    A word that is a stop word in its surface form is dropped here, before
    lemmatization: otherwise "according" (a stop word) would come back as the
    lemma "accord" (not a stop word) and add noise to the query.
    """
    out = []
    for t in doc:
        if t.is_space or t.is_punct or strip_accents(t.text.lower()) in _STOP:
            continue
        out.extend(_WORD.findall(t.lemma_ or t.text))
    return out


def analyze(text: str, variant: str = "stop", lang: str | None = None) -> list[str]:
    """Turn one text into index terms with the given preprocessing variant."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}, expected one of {VARIANTS}")
    lang = lang or guess_lang(text)
    text = _TAGS.sub(" ", text)
    words = _lemma_words(_nlp(lang)(text)) if variant == "lemma" else _WORD.findall(text)
    return _finish(words, variant, lang)


def analyze_many(texts: list[str], langs: list[str], variant: str) -> list[list[str]]:
    """analyze() over many texts; for 'lemma' this batches texts through spaCy (much faster)."""
    if variant != "lemma":
        return [analyze(t, variant, l) for t, l in zip(texts, langs)]
    out: list[list[str] | None] = [None] * len(texts)
    for lang in set(langs):
        idx = [i for i, l in enumerate(langs) if l == lang]
        docs = _nlp(lang).pipe((_TAGS.sub(" ", texts[i]) for i in idx), batch_size=64)
        for i, doc in zip(idx, docs):
            out[i] = _finish(_lemma_words(doc), "lemma", lang)
    return out

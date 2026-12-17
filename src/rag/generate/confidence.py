"""The answer confidence score: retrieval, citation coverage and completeness, combined.

All three parts are computed without an LLM, so scoring an answer costs nothing extra.
"""

import re

from rag.config import ConfidenceConfig
from rag.generate.citations import citation_coverage

# Splits a question into the parts that each need an answer.
_PART_BREAK = re.compile(r"[?;,]|\band\b|\balso\b|\bas well as\b", re.IGNORECASE)
# Words, plus identifiers such as `max_retries`, `server.port` and `ERR-429`.
_TERM = re.compile(r"\w+(?:[._\-]\w+)*")
_CITATION = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")
# Words that carry no topic. Question words are here, because the answer won't repeat them.
_STOPWORDS = frozenset(
    """a an the of to in on at by for from with without about as is are was were be been being
    do does did can could should would will may might must it its this that these those there
    what which who whom whose when where why how or not no if then than so such i you we they
    and also me my your our their please tell explain describe give list""".split()
)


def key_terms(text: str) -> set[str]:
    """The lowercase topic words of `text`: identifiers whole, stopwords and citations out.

    A trailing plural "s" is cut from plain words longer than 3 letters, so "timeouts" and
    "timeout" match. Identifiers such as `max_retries` are kept as written.
    """
    terms = set()
    for term in _TERM.findall(_CITATION.sub(" ", text).lower()):
        if term in _STOPWORDS:
            continue
        plural = len(term) > 3 and term.isalpha() and term.endswith("s")
        terms.add(term[:-1] if plural else term)
    return terms


def question_parts(question: str) -> list[set[str]]:
    """The key terms of each part of the question. Parts with no key terms are left out."""
    parts = (key_terms(part) for part in _PART_BREAK.split(question))
    return [terms for terms in parts if terms]


def completeness(question: str, answer_text: str, min_overlap: float) -> float:
    """The share of the question's parts that the answer mentions.

    A part is covered when the answer contains at least `min_overlap` of its key terms.
    This checks that each part is mentioned, not that it is answered correctly. A question
    with no key terms has nothing to check, so it scores 1.
    """
    parts = question_parts(question)
    if not parts:
        return 1.0
    answer_terms = key_terms(answer_text)
    covered = sum(len(part & answer_terms) / len(part) >= min_overlap for part in parts)
    return covered / len(parts)


def score_answer(
    question: str, answer_text: str, retrieval: float, config: ConfidenceConfig
) -> dict[str, float]:
    """The three scores and their weighted average, as `retrieval`, `citation_coverage`,
    `completeness` and `composite`. All are between 0 and 1.

    `answer_text` is the checked text, so removed citations don't count.
    """
    scores = {
        "retrieval": retrieval,
        "citation_coverage": citation_coverage(answer_text),
        "completeness": completeness(question, answer_text, config.min_term_overlap),
    }
    weights = {
        "retrieval": config.weight_retrieval,
        "citation_coverage": config.weight_citations,
        "completeness": config.weight_completeness,
    }
    total = sum(weights.values())
    scores["composite"] = sum(weights[name] * scores[name] for name in weights) / total
    return scores

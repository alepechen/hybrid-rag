from dataclasses import replace
from pathlib import Path

import pytest

from rag.config import ConfidenceConfig, load_config
from rag.generate.confidence import completeness, key_terms, question_parts, score_answer

WEIGHTS = ConfidenceConfig(
    weight_retrieval=0.5, weight_citations=0.3, weight_completeness=0.2, min_term_overlap=0.5
)


def test_key_terms_keep_identifiers_and_drop_stopwords_and_citations() -> None:
    terms = key_terms("What is the max_retries default for server.port and ERR-429? See [1][2].")

    assert terms == {"max_retries", "default", "server.port", "err-429", "see"}


def test_plural_s_is_cut_from_longer_words_only() -> None:
    assert key_terms("retries timeouts is bus max_retries") == {
        "retrie",
        "timeout",
        "bus",
        "max_retries",
    }


def test_question_is_split_into_parts() -> None:
    parts = question_parts("What is max_retries, and how do I set the read timeout? Also logging")

    assert parts == [{"max_retries"}, {"set", "read", "timeout"}, {"logging"}]


def test_completeness_counts_the_parts_the_answer_mentions() -> None:
    question = "What is max_retries and what is the read timeout?"

    assert completeness(question, "max_retries is 3 and the read timeout is 30 s [1].", 0.5) == 1.0
    assert completeness(question, "max_retries is 3 [1].", 0.5) == 0.5
    assert completeness(question, "I like turtles.", 0.5) == 0.0


def test_completeness_needs_enough_of_a_parts_terms() -> None:
    question = "How do I rotate the access token signing key?"  # terms: rotate access token ...

    assert completeness(question, "Rotate the key.", 0.5) == 0.0
    assert completeness(question, "Rotate the access token signing key.", 0.5) == 1.0


def test_completeness_ignores_citation_numbers() -> None:
    assert completeness("What is 1?", "It is 3 [1].", 0.5) == 0.0


def test_question_without_key_terms_counts_as_complete() -> None:
    assert completeness("What is it?", "Anything.", 0.5) == 1.0


def test_composite_is_the_weighted_average() -> None:
    scores = score_answer("What is max_retries?", "max_retries is 3 [1]. Also 4.", 0.8, WEIGHTS)

    assert scores == {
        "retrieval": 0.8,
        "citation_coverage": 0.5,
        "completeness": 1.0,
        "composite": pytest.approx(0.5 * 0.8 + 0.3 * 0.5 + 0.2 * 1.0),
    }


def test_weights_are_relative() -> None:
    doubled = replace(WEIGHTS, weight_retrieval=1.0, weight_citations=0.6, weight_completeness=0.4)
    args = ("What is max_retries?", "It is 3 [1].", 0.6)

    assert score_answer(*args, doubled)["composite"] == pytest.approx(
        score_answer(*args, WEIGHTS)["composite"]
    )


def test_a_zero_weight_leaves_that_part_out() -> None:
    only_retrieval = replace(WEIGHTS, weight_citations=0, weight_completeness=0)

    scores = score_answer("What is max_retries?", "No citation here.", 0.7, only_retrieval)

    assert scores["composite"] == pytest.approx(0.7)


def test_shipped_config_has_the_weights(config_path: Path) -> None:
    confidence = load_config(config_path).confidence

    assert (confidence.weight_retrieval, confidence.weight_citations) == (0.5, 0.3)


def test_composite_without_retrieval_uses_the_other_two() -> None:
    scores = score_answer("What is max_retries?", "max_retries is 3 [1]. Also 4.", None, WEIGHTS)

    assert "retrieval" not in scores
    assert scores["composite"] == pytest.approx((0.3 * 0.5 + 0.2 * 1.0) / 0.5)


def test_composite_without_retrieval_when_only_retrieval_had_weight() -> None:
    weights = replace(WEIGHTS, weight_citations=0.0, weight_completeness=0.0)

    scores = score_answer("What is max_retries?", "max_retries is 3 [1]. Also 4.", None, weights)

    assert scores["composite"] == pytest.approx((0.5 + 1.0) / 2)  # equal weights

import pytest

from rag.generate.citations import (
    check_citations,
    citation_coverage,
    parse_citations,
    remove_out_of_range,
    uncited_sentences,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("It is 3 [1].", [1]),
        ("It is 3 [1][3].", [1, 3]),
        ("It is 3 [1, 3].", [1, 3]),
        ("It is 3 [ 2 ,4 ] and 5 [2].", [2, 4, 2]),
        ("Nothing cited.", []),
        ("A list [a] or [1.5] or [] is not a citation.", []),
        ("Use `items[1]` here.", []),
        ("Example:\n```python\nx = items[2]\nprint([3])\n```\nIt is 3 [1].", [1]),
        ("An unclosed fence:\n```\nvalue[4]", []),
    ],
)
def test_parse_citations(text: str, expected: list[int]) -> None:
    assert parse_citations(text) == expected


def test_out_of_range_numbers_are_removed() -> None:
    text, removed = remove_out_of_range("It is 3 [1]. Also 4 [7]. And 5 [2, 9] [0].", 3)

    assert text == "It is 3 [1]. Also 4. And 5 [2]."
    assert removed == [7, 9, 0]


def test_removal_leaves_clean_spacing() -> None:
    assert remove_out_of_range("Value [9] is set.", 3)[0] == "Value is set."
    assert remove_out_of_range("Value [9], set.", 3)[0] == "Value, set."
    assert remove_out_of_range("Value [9]set.", 3)[0] == "Value set."


def test_removal_ignores_code() -> None:
    text = "Use `a[9]` [9].\n```\nb[9]\n```"

    assert remove_out_of_range(text, 3)[0] == "Use `a[9]`.\n```\nb[9]\n```"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("It is 3 [1]. It is 4.", ["It is 4."]),
        ("It is 3 [1]. It is 4 [2].", []),
        ("It is 3. [1] It is 4. [2][3]", []),
        ("It is 3 [1]\nIt is 4", ["It is 4"]),
        ("- one [1]\n- two\n- ", ["- two"]),
        ("Is it 3? Yes!", ["Is it 3?", "Yes!"]),
        ("Set `max_retries` to 3.", ["Set code to 3."]),
        ("It is 3 [1].\n```\nnot prose. at all.\n```\nDone [1].", []),
        ("", []),
    ],
)
def test_uncited_sentences(text: str, expected: list[str]) -> None:
    assert uncited_sentences(text) == expected


def test_valid_answer_has_no_warnings_and_keeps_confidence() -> None:
    result = check_citations("It is 3 [1]. It is 4 [2, 1].", 2)

    assert (result.text, result.citations, result.warnings) == (
        "It is 3 [1]. It is 4 [2, 1].",
        [1, 2],
        [],
    )


def test_answer_without_citations_warns() -> None:
    result = check_citations("It is 3. It is 4.", 2)

    assert result.citations == []
    assert result.warnings == ["the answer has no citations"]


def test_uncited_sentences_get_one_warning_with_the_count() -> None:
    result = check_citations("It is 3 [1]. It is 4. It is 5.", 2)

    assert result.warnings == ["2 sentence(s) state something without a citation"]


def test_citing_only_missing_sources_counts_as_no_citation() -> None:
    result = check_citations("It is 3 [5].", 2)

    assert result.text == "It is 3."
    assert result.citations == []
    assert result.warnings == [
        "removed citation(s) [5]: no such source",
        "the answer has no citations",
    ]


def test_out_of_range_next_to_a_valid_one_only_warns() -> None:
    result = check_citations("It is 3 [1][4].", 2)

    assert (result.text, result.citations) == ("It is 3 [1].", [1])
    assert result.warnings == ["removed citation(s) [4]: no such source"]


def test_citations_in_code_are_ignored_by_the_check() -> None:
    result = check_citations("Use `x[1]`.\n```\ny[1]\n```", 2)

    assert result.citations == []
    assert result.warnings == ["the answer has no citations"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("It is 3 [1]. It is 4 [2].", 1.0),
        ("It is 3 [1]. It is 4.", 0.5),
        ("It is 3. It is 4.", 0.0),
        ("It is 3. [1] It is 4 [2][3].", 1.0),
        ("Use `x[1]`. Done [1].\n```\ny[2]\n```", 0.5),
        ("", 0.0),
    ],
)
def test_citation_coverage(text: str, expected: float) -> None:
    assert citation_coverage(text) == expected

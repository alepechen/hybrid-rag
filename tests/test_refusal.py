import pytest

from rag.generate.refusal import parse_refusal

VALID = '{"found": ["a"], "missing": ["b", "c"], "check_manually": ["x.md"]}'
EXPECTED = {"found": ["a"], "missing": ["b", "c"], "check_manually": ["x.md"]}


@pytest.mark.parametrize(
    "reply",
    [
        VALID,
        f"  \n{VALID}\n",
        f"```json\n{VALID}\n```",
        f"```\n{VALID}\n```\n",
        f"{VALID}\nHope that helps.",
    ],
)
def test_valid_refusal_json(reply: str) -> None:
    assert parse_refusal(reply) == EXPECTED


def test_empty_lists_are_valid_and_bad_items_are_dropped() -> None:
    reply = '{"found": [], "missing": [1, null, "  ", " b "], "check_manually": [["x"], "y.md"]}'

    assert parse_refusal(reply) == {"found": [], "missing": ["b"], "check_manually": ["y.md"]}


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "I don't know based on the provided documents.",
        "It is 3 [1].",
        'The config is {"found": [], "missing": [], "check_manually": []} [1].',  # an answer
        '{"found": ["a"], "missing": ["b"]}',  # a key is missing
        '{"found": "a", "missing": [], "check_manually": []}',  # not a list
        '{"found": [], "missing": [], "check_manually": null}',
        '["found", "missing", "check_manually"]',
        '{"found": [], "missing": [',  # cut off
        "{not json}",
        "```json\nnot json\n```",
    ],
)
def test_anything_else_is_not_a_refusal(reply: str) -> None:
    assert parse_refusal(reply) is None

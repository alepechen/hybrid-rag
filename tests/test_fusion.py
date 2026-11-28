import pytest

from rag.retrieve.fusion import weighted_rrf

# Four IDs. `a` and `c` are in both lists, `b` only in dense and `d` only in sparse.
RANKINGS = {"dense": ["a", "b", "c"], "sparse": ["c", "a", "d"]}


def test_hand_computed_example() -> None:
    result = weighted_rrf(RANKINGS, {"dense": 0.7, "sparse": 0.3}, k=60)

    assert [doc_id for doc_id, _ in result] == ["a", "c", "b", "d"]
    assert dict(result) == pytest.approx(
        {
            "a": 0.7 / 61 + 0.3 / 62,  # 0.016314
            "c": 0.7 / 63 + 0.3 / 61,  # 0.016029
            "b": 0.7 / 62,  # 0.011290
            "d": 0.3 / 63,  # 0.004762
        }
    )
    assert [score for _, score in result] == pytest.approx(
        [0.016314, 0.016029, 0.011290, 0.004762], abs=1e-6
    )


def test_weights_change_the_order() -> None:
    result = weighted_rrf(RANKINGS, {"dense": 0.3, "sparse": 0.7}, k=60)

    # Favouring sparse puts `c` above `a`, and the sparse-only `d` above the dense-only `b`.
    assert [doc_id for doc_id, _ in result] == ["c", "a", "d", "b"]


@pytest.mark.parametrize("names", [["dense", "sparse"], ["sparse", "dense"]])
def test_tie_goes_to_the_better_dense_rank(names: list[str]) -> None:
    # `z` and `y` swap ranks, so equal weights tie them. Sorting by ID would put `y` first.
    lists = {"dense": ["z", "y"], "sparse": ["y", "z"]}

    result = weighted_rrf({name: lists[name] for name in names}, {"dense": 1, "sparse": 1}, k=60)

    assert [doc_id for doc_id, _ in result] == ["z", "y"]
    assert result[0][1] == result[1][1]


def test_tie_between_dense_only_and_sparse_only_goes_to_dense() -> None:
    result = weighted_rrf({"sparse": ["a"], "dense": ["z"]}, {"dense": 0.5, "sparse": 0.5}, k=60)

    assert [doc_id for doc_id, _ in result] == ["z", "a"]


def test_float_rounding_does_not_break_a_tie() -> None:
    # Both scores are exactly 0.3, but 0.1 + 0.2 is slightly above 0.3 as a float.
    rankings = {"one": ["x"], "two": ["x"], "dense": ["y"]}

    result = weighted_rrf(rankings, {"one": 0.1, "two": 0.2, "dense": 0.3}, k=0)

    assert [doc_id for doc_id, _ in result] == ["y", "x"]


def test_remaining_ties_are_settled_by_id() -> None:
    result = weighted_rrf({"one": ["b"], "two": ["a"]}, {"one": 1, "two": 1}, k=60)

    assert [doc_id for doc_id, _ in result] == ["a", "b"]


@pytest.mark.parametrize(
    ("rankings", "expected"),
    [
        ({"dense": ["a", "b"], "sparse": []}, ["a", "b"]),
        ({"dense": [], "sparse": ["b", "a"]}, ["b", "a"]),
        ({"dense": [], "sparse": []}, []),
        ({}, []),
    ],
)
def test_empty_lists(rankings: dict[str, list[str]], expected: list[str]) -> None:
    result = weighted_rrf(rankings, {"dense": 0.7, "sparse": 0.3}, k=60)

    assert [doc_id for doc_id, _ in result] == expected


def test_inputs_are_not_changed() -> None:
    rankings = {"dense": ["a", "b"], "sparse": ["b"]}

    weighted_rrf(rankings, {"dense": 0.7, "sparse": 0.3}, k=60)

    assert rankings == {"dense": ["a", "b"], "sparse": ["b"]}


@pytest.mark.parametrize(
    ("rankings", "weights", "k", "message"),
    [
        ({"dense": ["a"]}, {"sparse": 1.0}, 60, "no weight"),
        ({"dense": ["a", "a"]}, {"dense": 1.0}, 60, "more than once"),
        ({"dense": ["a"]}, {"dense": 1.0}, -1, "k must be"),
    ],
)
def test_bad_input_is_rejected(
    rankings: dict[str, list[str]], weights: dict[str, float], k: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        weighted_rrf(rankings, weights, k)

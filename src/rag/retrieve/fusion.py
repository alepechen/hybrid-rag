"""Weighted reciprocal rank fusion."""

from collections.abc import Mapping, Sequence

# Equal sums can differ in the last bit of a float, which must not decide a tie.
_SCORE_DECIMALS = 12


def weighted_rrf(
    rankings: dict[str, list[str]], weights: dict[str, float], k: int
) -> list[tuple[str, float]]:
    """Merge ranked ID lists into one `(id, score)` list, best first.

    `score(d) = sum of w_i / (k + rank_i(d))` over the lists, with ranks starting at 1.
    A list that lacks `d` adds nothing. Only ranks are used, never the lists' own scores.

    Every list in `rankings` needs a weight. Ties go to the better rank in the list named
    "dense", and an ID in that list beats one that isn't. Any tie still left is settled
    by ID, so the result never depends on the order of the input.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    if missing := rankings.keys() - weights.keys():
        raise ValueError(f"no weight for ranking(s): {sorted(missing)}")

    ranks = {name: _ranks(ids) for name, ids in rankings.items()}
    all_ids = {doc_id for positions in ranks.values() for doc_id in positions}
    scores = {
        doc_id: sum(
            weights[name] / (k + positions[doc_id])
            for name, positions in ranks.items()
            if doc_id in positions
        )
        for doc_id in all_ids
    }
    dense = ranks.get("dense", {})

    def order(doc_id: str) -> tuple[float, float, str]:
        return -round(scores[doc_id], _SCORE_DECIMALS), dense.get(doc_id, float("inf")), doc_id

    return [(doc_id, scores[doc_id]) for doc_id in sorted(all_ids, key=order)]


def _ranks(ids: Sequence[str]) -> Mapping[str, int]:
    """Map each ID to its 1-based position. A repeated ID would count twice, so reject it."""
    positions = {doc_id: rank for rank, doc_id in enumerate(ids, start=1)}
    if len(positions) != len(ids):
        raise ValueError("a ranking lists the same ID more than once")
    return positions

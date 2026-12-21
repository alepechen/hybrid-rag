"""Human labels for the judge check (Task 9): collect them, then compare the judge to them."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import yaml

from rag.eval.judge import Judge
from rag.eval.questions import QUESTION_TYPES, Question

LABEL_COUNT = 15
MIN_EXACT_AGREEMENT = 0.8


def pick_balanced(questions: Sequence[Question], count: int) -> list[Question]:
    """`count` questions, taking one type at a time so every type is covered.

    Within a type, questions keep their file order, so the same call picks the same
    questions every time and runs of a small sample stay comparable.
    """
    queues = [[q for q in questions if q.type == t] for t in QUESTION_TYPES]
    picked: list[Question] = []
    while len(picked) < count and any(queues):
        for queue in queues:
            if queue and len(picked) < count:
                picked.append(queue.pop(0))
    return picked


def pick_for_labelling(questions: Sequence[Question], count: int = LABEL_COUNT) -> list[Question]:
    """`count` test-split questions, covering every type."""
    return pick_balanced([q for q in questions if q.split == "test"], count)


def load_labels(path: Path) -> list[dict[str, Any]]:
    """The saved labels: `id`, `answer` (the text that was shown) and `score` (0, 1 or 2)."""
    if not path.is_file():
        return []
    return yaml.safe_load(path.read_text(encoding="utf-8")) or []


def _save(path: Path, labels: list[dict[str, Any]]) -> None:
    path.write_text(yaml.safe_dump(labels, sort_keys=False, allow_unicode=True), encoding="utf-8")


def collect_labels(
    path: Path,
    questions: Sequence[Question],
    answer_fn: Callable[[str], str],
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
) -> int:
    """Show each unlabelled question with its generated answer and save the score typed.

    Type 0, 1 or 2 to score, `s` to skip, `q` to stop. Each label is saved at once, and
    questions already in `path` are not shown again. Returns the number of new labels.
    """
    labels = load_labels(path)
    done = {label["id"] for label in labels}
    pending = [q for q in questions if q.id not in done]
    added = 0
    for number, q in enumerate(pending, start=1):
        text = answer_fn(q.question)
        show(
            f"\n[{number}/{len(pending)}] {q.id} ({q.type})\n"
            f"Question: {q.question}\n"
            f"Reference: {q.reference_answer}\n"
            f"Answer: {text}\n"
            "Score: 0 wrong, 1 partly right, 2 right"
        )
        while (choice := ask("0/1/2, s = skip, q = quit > ").strip().lower()) not in (
            "0",
            "1",
            "2",
            "s",
            "q",
        ):
            show("Type 0, 1, 2, s or q.")
        if choice == "q":
            break
        if choice == "s":
            continue
        labels.append({"id": q.id, "answer": text, "score": int(choice)})
        _save(path, labels)
        added += 1
    return added


def agreement(pairs: Sequence[tuple[int, int]]) -> float:
    """The share of `(human, judge)` score pairs that are equal. 0 for no pairs."""
    return sum(human == judge for human, judge in pairs) / len(pairs) if pairs else 0.0


def judge_agreement(
    labels: Sequence[dict[str, Any]], questions: Sequence[Question], judge: Judge
) -> tuple[float, int]:
    """Score each labelled answer with the judge. Returns the exact agreement and the count."""
    by_id = {q.id: q for q in questions}
    pairs = []
    for label in labels:
        q = by_id[label["id"]]
        score = judge.correctness(q.question, q.reference_answer or "", label["answer"])
        pairs.append((label["score"], score))
    return agreement(pairs), len(pairs)

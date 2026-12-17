"""Load and validate the hand-labelled evaluation questions.

`eval/questions.yaml` is the original set. `eval/golden.yaml` has the same schema plus a
`reference_answer` and a dev/test `split` for every question.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from rag.ingest.loaders import load_documents

QUESTION_TYPES = ("lookup", "keyword", "multi_section", "multi_hop", "unanswerable", "ambiguous")
SPLITS = ("dev", "test")
# The golden set aims for 20% dev. These bounds only apply once it has enough questions.
DEV_SHARE_RANGE = (0.10, 0.30)
MIN_QUESTIONS_FOR_SHARE = 20
MIN_TYPE_SIZE_FOR_BOTH_SPLITS = 5
MIN_PHRASE_WORDS, MAX_PHRASE_WORDS = 3, 8


@dataclass(frozen=True)
class Evidence:
    """A chunk is relevant if it comes from `source` and its text contains `contains`."""

    source: str
    contains: str


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    question: str
    evidence: list[Evidence]
    reference_answer: str | None = None
    split: str | None = None


def normalize_phrase(text: str) -> str:
    """Lowercase and collapse whitespace, the same way for phrases and chunk text."""
    return " ".join(text.lower().split())


def load_questions(path: Path, golden: bool = False) -> list[Question]:
    """Parse the file. Raises `ValueError` listing every schema problem found.

    With `golden`, every question must also have a `reference_answer` and a `split`.
    """
    problems = _schema_problems(path, golden)
    if problems:
        raise ValueError("\n".join(problems))
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    return [
        Question(
            id=item["id"],
            type=item["type"],
            question=item["question"],
            evidence=[Evidence(e["source"], e["contains"]) for e in item.get("evidence") or []],
            reference_answer=item.get("reference_answer"),
            split=item.get("split"),
        )
        for item in raw
    ]


def validate_questions(path: Path, docs_dir: Path, golden: bool = False) -> list[str]:
    """Return every problem found (empty if the file is valid).

    Besides the schema, each `contains` phrase must occur in its source file, so a typo
    or an edited document can't silently make a question unscorable. With `golden`, the
    reference answers and the dev/test split are checked as well.
    """
    problems = _schema_problems(path, golden)
    if problems:
        return problems
    texts = {doc.source: normalize_phrase(doc.text) for doc in load_documents(docs_dir).documents}
    questions = load_questions(path, golden)
    if golden:
        problems += _split_problems(questions)
    for question in questions:
        for item in question.evidence:
            if item.source not in texts:
                problems.append(f"{question.id}: source {item.source!r} is not in {docs_dir}")
            elif normalize_phrase(item.contains) not in texts[item.source]:
                problems.append(f"{question.id}: {item.contains!r} not found in {item.source}")
    return problems


def golden_problems(golden_path: Path, questions_path: Path, docs_dir: Path) -> list[str]:
    """Validate the golden set, and check that it still holds every original question as is.

    The original questions are the fixed baseline, so their id, type, question text and
    evidence must match `questions.yaml`. Only `reference_answer` and `split` are added.
    """
    problems = validate_questions(golden_path, docs_dir, golden=True)
    if problems:
        return problems
    golden = {q.id: q for q in load_questions(golden_path, golden=True)}
    for original in load_questions(questions_path):
        found = golden.get(original.id)
        if found is None:
            problems.append(f"{original.id}: missing from the golden set")
        elif (found.type, found.question, found.evidence) != (
            original.type,
            original.question,
            original.evidence,
        ):
            problems.append(f"{original.id}: differs from {questions_path.name}; keep it as is")
    return problems


def _split_problems(questions: list[Question]) -> list[str]:
    """Check that dev and test are spread across the question types, at about 20% dev."""
    problems = []
    for kind in QUESTION_TYPES:
        splits = {q.split for q in questions if q.type == kind}
        count = sum(q.type == kind for q in questions)
        if count >= MIN_TYPE_SIZE_FOR_BOTH_SPLITS and splits != set(SPLITS):
            problems.append(f"type {kind}: {count} questions, but all are {splits.pop()}")
    if len(questions) >= MIN_QUESTIONS_FOR_SHARE:
        share = sum(q.split == "dev" for q in questions) / len(questions)
        low, high = DEV_SHARE_RANGE
        if not low <= share <= high:
            problems.append(
                f"{share:.0%} of the questions are dev; aim for 20% ({low:.0%}-{high:.0%})"
            )
    return problems


def _schema_problems(path: Path, golden: bool = False) -> list[str]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    except (OSError, yaml.YAMLError) as error:
        return [f"cannot read {path}: {error}"]
    if not isinstance(raw, list):
        return [f"{path}: expected a list of questions"]

    problems: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            problems.append(f"entry {index}: expected a mapping")
            continue
        label = str(item.get("id") or f"entry {index}")
        if label in seen:
            problems.append(f"{label}: duplicate id")
        seen.add(label)
        problems += [f"{label}: {p}" for p in _item_problems(item, golden)]
    return problems


def _item_problems(item: dict, golden: bool = False) -> list[str]:
    problems: list[str] = []
    if not isinstance(item.get("id"), str) or not item["id"]:
        problems.append("missing id")
    if not isinstance(item.get("question"), str) or not item["question"].strip():
        problems.append("missing question")
    kind = item.get("type")
    if kind not in QUESTION_TYPES:
        problems.append(f"type must be one of {', '.join(QUESTION_TYPES)}")
    if golden:
        reference = item.get("reference_answer")
        if not isinstance(reference, str) or not reference.strip():
            problems.append("missing reference_answer")
        if item.get("split") not in SPLITS:
            problems.append(f"split must be one of {', '.join(SPLITS)}")
    evidence = item.get("evidence") or []
    if not isinstance(evidence, list):
        return [*problems, "evidence must be a list"]

    if kind == "unanswerable" and evidence:
        problems.append("unanswerable questions must have no evidence")
    if kind in ("lookup", "keyword", "ambiguous") and not evidence:
        problems.append("needs at least one evidence item")
    if kind == "multi_section" and len(evidence) < 2:
        problems.append("multi_section needs at least 2 evidence items")
    if kind == "multi_hop":
        sources = {e.get("source") for e in evidence if isinstance(e, dict)}
        if len(sources) < 2:
            problems.append("multi_hop needs evidence from at least 2 different files")

    for number, entry in enumerate(evidence, start=1):
        if not isinstance(entry, dict) or not entry.get("source") or not entry.get("contains"):
            problems.append(f"evidence {number}: needs `source` and `contains`")
            continue
        words = len(str(entry["contains"]).split())
        if not MIN_PHRASE_WORDS <= words <= MAX_PHRASE_WORDS:
            problems.append(
                f"evidence {number}: `contains` has {words} words; "
                f"use {MIN_PHRASE_WORDS}-{MAX_PHRASE_WORDS}"
            )
    return problems

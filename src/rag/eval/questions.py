"""Load and validate the hand-labelled evaluation questions (`eval/questions.yaml`)."""

from dataclasses import dataclass
from pathlib import Path

import yaml

from rag.ingest.loaders import load_documents

QUESTION_TYPES = ("lookup", "keyword", "multi_section", "unanswerable")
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


def normalize_phrase(text: str) -> str:
    """Lowercase and collapse whitespace, the same way for phrases and chunk text."""
    return " ".join(text.lower().split())


def load_questions(path: Path) -> list[Question]:
    """Parse the file. Raises `ValueError` listing every schema problem found."""
    problems = _schema_problems(path)
    if problems:
        raise ValueError("\n".join(problems))
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    return [
        Question(
            id=item["id"],
            type=item["type"],
            question=item["question"],
            evidence=[Evidence(e["source"], e["contains"]) for e in item.get("evidence") or []],
        )
        for item in raw
    ]


def validate_questions(path: Path, docs_dir: Path) -> list[str]:
    """Return every problem found (empty if the file is valid).

    Besides the schema, each `contains` phrase must occur in its source file, so a typo
    or an edited document can't silently make a question unscorable.
    """
    problems = _schema_problems(path)
    if problems:
        return problems
    texts = {doc.source: normalize_phrase(doc.text) for doc in load_documents(docs_dir).documents}
    for question in load_questions(path):
        for item in question.evidence:
            if item.source not in texts:
                problems.append(f"{question.id}: source {item.source!r} is not in {docs_dir}")
            elif normalize_phrase(item.contains) not in texts[item.source]:
                problems.append(f"{question.id}: {item.contains!r} not found in {item.source}")
    return problems


def _schema_problems(path: Path) -> list[str]:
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
        problems += [f"{label}: {p}" for p in _item_problems(item)]
    return problems


def _item_problems(item: dict) -> list[str]:
    problems: list[str] = []
    if not isinstance(item.get("id"), str) or not item["id"]:
        problems.append("missing id")
    if not isinstance(item.get("question"), str) or not item["question"].strip():
        problems.append("missing question")
    kind = item.get("type")
    if kind not in QUESTION_TYPES:
        problems.append(f"type must be one of {', '.join(QUESTION_TYPES)}")
    evidence = item.get("evidence") or []
    if not isinstance(evidence, list):
        return [*problems, "evidence must be a list"]

    if kind == "unanswerable" and evidence:
        problems.append("unanswerable questions must have no evidence")
    if kind in ("lookup", "keyword") and not evidence:
        problems.append("needs at least one evidence item")
    if kind == "multi_section" and len(evidence) < 2:
        problems.append("multi_section needs at least 2 evidence items")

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

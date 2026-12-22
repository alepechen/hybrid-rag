from pathlib import Path

from rag.eval.questions import load_questions, validate_questions

DOC = "The server retries failed requests.\nread_timeout   defaults to 30 seconds.\n"


def setup(tmp_path: Path, yaml_text: str) -> tuple[Path, Path]:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "config.md").write_text(DOC, encoding="utf-8")
    questions = tmp_path / "questions.yaml"
    questions.write_text(yaml_text, encoding="utf-8")
    return questions, docs


GOOD = """
- id: q01
  type: keyword
  question: What is the default read_timeout?
  evidence:
    - source: config.md
      contains: "Read_Timeout defaults to 30"
- id: q02
  type: unanswerable
  question: Who won the World Cup?
"""


def test_valid_file_passes_and_ignores_case_and_whitespace(tmp_path):
    questions, docs = setup(tmp_path, GOOD)
    assert validate_questions(questions, docs) == []
    assert [q.id for q in load_questions(questions)] == ["q01", "q02"]


def test_wrong_phrase_fails(tmp_path):
    questions, docs = setup(tmp_path, GOOD.replace("defaults to 30", "defaults to 99"))
    problems = validate_questions(questions, docs)
    assert len(problems) == 1 and "q01" in problems[0] and "not found" in problems[0]


def test_unknown_source_fails(tmp_path):
    questions, docs = setup(tmp_path, GOOD.replace("config.md", "other.md"))
    assert "not in" in validate_questions(questions, docs)[0]


def test_schema_problems(tmp_path):
    bad = """
- id: q01
  type: lookup
  question: no evidence?
- id: q01
  type: nonsense
  question: dup id
- id: q03
  type: unanswerable
  question: has evidence
  evidence:
    - source: config.md
      contains: "read_timeout defaults to 30"
- id: q04
  type: multi_section
  question: one item only
  evidence:
    - source: config.md
      contains: "two words"
"""
    questions, docs = setup(tmp_path, bad)
    text = "\n".join(validate_questions(questions, docs))
    for expected in (
        "needs at least one",
        "duplicate id",
        "type must be",
        "no evidence",
        "at least 2",
        "words",
    ):
        assert expected in text


REPO_ROOT = Path(__file__).resolve().parents[1]


def golden_item(id_: str, kind: str = "lookup", evidence: bool = True, extra: str = "") -> str:
    text = f"- id: {id_}\n  type: {kind}\n  question: what is {id_}?\n"
    if evidence:
        text += (
            '  evidence:\n    - source: config.md\n      contains: "read_timeout defaults to 30"\n'
        )
    return text + f'  reference_answer: "30 seconds"\n{extra}'


def golden_problems_of(tmp_path: Path, yaml_text: str) -> list[str]:
    questions, docs = setup(tmp_path, yaml_text)
    return validate_questions(questions, docs, golden=True)


def test_golden_needs_reference_answer(tmp_path):
    text = GOOD  # has no reference_answer
    problems = "\n".join(golden_problems_of(tmp_path, text))

    assert "missing reference_answer" in problems


def test_golden_item_with_everything_is_valid(tmp_path):
    assert golden_problems_of(tmp_path, golden_item("q01") + golden_item("q02", "keyword")) == []


def test_questions_file_does_not_need_golden_fields(tmp_path):
    questions, docs = setup(tmp_path, GOOD)

    assert validate_questions(questions, docs) == []
    assert load_questions(questions)[0].reference_answer is None


def test_golden_loads_reference_answer(tmp_path):
    questions, _ = setup(tmp_path, golden_item("q01"))

    question = load_questions(questions, golden=True)[0]

    assert question.reference_answer == "30 seconds"


def test_multi_hop_needs_two_different_files(tmp_path):
    second_phrase = '    - source: config.md\n      contains: "retries failed requests"\n'
    text = golden_item("q01", "multi_hop").replace(
        "  reference_answer", second_phrase + "  reference_answer"
    )

    problems = golden_problems_of(tmp_path, text)

    assert any("at least 2 different files" in p for p in problems)


def test_ambiguous_needs_evidence(tmp_path):
    problems = golden_problems_of(tmp_path, golden_item("q01", "ambiguous", evidence=False))

    assert any("at least one evidence" in p for p in problems)

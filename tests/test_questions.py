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

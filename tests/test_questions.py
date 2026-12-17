from pathlib import Path

from rag.eval.questions import golden_problems, load_questions, validate_questions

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


def golden_item(
    id_: str, kind: str = "lookup", split: str = "test", evidence: bool = True, extra: str = ""
) -> str:
    text = f"- id: {id_}\n  type: {kind}\n  question: what is {id_}?\n"
    if evidence:
        text += (
            '  evidence:\n    - source: config.md\n      contains: "read_timeout defaults to 30"\n'
        )
    return text + f'  reference_answer: "30 seconds"\n  split: {split}\n{extra}'


def golden_problems_of(tmp_path: Path, yaml_text: str) -> list[str]:
    questions, docs = setup(tmp_path, yaml_text)
    return validate_questions(questions, docs, golden=True)


def test_golden_needs_reference_answer_and_split(tmp_path):
    text = GOOD  # has neither
    problems = "\n".join(golden_problems_of(tmp_path, text))

    assert "missing reference_answer" in problems
    assert "split must be one of dev, test" in problems


def test_golden_item_with_everything_is_valid(tmp_path):
    assert golden_problems_of(tmp_path, golden_item("q01") + golden_item("q02", "keyword")) == []


def test_questions_file_does_not_need_golden_fields(tmp_path):
    questions, docs = setup(tmp_path, GOOD)

    assert validate_questions(questions, docs) == []
    assert load_questions(questions)[0].reference_answer is None


def test_golden_loads_reference_answer_and_split(tmp_path):
    questions, _ = setup(tmp_path, golden_item("q01", split="dev"))

    question = load_questions(questions, golden=True)[0]

    assert (question.reference_answer, question.split) == ("30 seconds", "dev")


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


def test_a_type_with_five_questions_needs_both_splits(tmp_path):
    text = "".join(golden_item(f"q0{n}", split="dev") for n in range(5))

    problems = golden_problems_of(tmp_path, text)

    assert any("type lookup: 5 questions, but all are dev" in p for p in problems)


def test_dev_share_is_checked_once_there_are_enough_questions(tmp_path):
    # Each type has both splits, so only the overall share is wrong: 10% of 20 is 2 dev.
    def twenty(dev_count: int) -> str:
        items = [
            golden_item(f"a{n}", "lookup", "dev" if n < dev_count else "test") for n in range(10)
        ]
        items += [golden_item(f"b{n}", "keyword", "dev" if n < 1 else "test") for n in range(10)]
        return "".join(items)

    results = {}
    for name, dev_count in (("few", 0), ("ok", 3), ("many", 10)):
        (tmp_path / name).mkdir()
        results[name] = golden_problems_of(tmp_path / name, twenty(dev_count))
    too_few, just_right, too_many = results["few"], results["ok"], results["many"]

    assert any("5% of the questions are dev; aim for 20%" in p for p in too_few)
    assert just_right == []
    assert any("55% of the questions are dev" in p for p in too_many)


def test_golden_must_keep_the_original_questions(tmp_path):
    originals = tmp_path / "questions.yaml"
    originals.write_text(GOOD, encoding="utf-8")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "config.md").write_text(DOC, encoding="utf-8")
    golden = tmp_path / "golden.yaml"
    unanswerable = golden_item("q02", "unanswerable", evidence=False).replace(
        "what is q02?", "Who won the World Cup?"
    )
    keyword = (
        golden_item("q01", "keyword")
        .replace("what is q01?", "What is the default read_timeout?")
        .replace("read_timeout defaults", "Read_Timeout defaults")
    )

    golden.write_text(keyword + unanswerable, encoding="utf-8")
    assert golden_problems(golden, originals, docs) == []

    golden.write_text(keyword.replace("default read_timeout", "default timeout") + unanswerable)
    assert any(
        "q01: differs from questions.yaml" in p for p in golden_problems(golden, originals, docs)
    )

    golden.write_text(keyword, encoding="utf-8")
    assert "q02: missing from the golden set" in golden_problems(golden, originals, docs)


def test_the_shipped_golden_set_is_valid():
    problems = golden_problems(
        REPO_ROOT / "eval" / "golden.yaml",
        REPO_ROOT / "eval" / "questions.yaml",
        REPO_ROOT / "data" / "docs",
    )

    assert problems == []


def test_eval_validate_checks_both_files(monkeypatch, capsys):
    from rag.cli import main

    monkeypatch.chdir(REPO_ROOT)

    assert main(["eval", "--validate"]) == 0
    assert "golden.yaml: valid" in capsys.readouterr().out

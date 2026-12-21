"""LLM judge (Task 9). Each check asks one question and reads one value from a JSON reply."""

import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Protocol

from rag.config import Config
from rag.generate.citations import cited_sentences
from rag.generate.llm import LLM
from rag.models import Answer

CORRECTNESS = """\
Grade an answer against a reference answer. Citation marks like [1] are not content.
2 = right, 1 = partly right, 0 = wrong or says it does not know when the reference has an answer.
If the reference says the question can't be answered or needs a clarification, give 2 only
when the answer does that.
Reply with only this JSON: {"score": 0}"""

FAITHFULNESS = """\
Decide whether every claim in the answer is stated or clearly implied by the numbered context
blocks. Outside knowledge does not count, even when true. Ignore citation marks like [1].
Reply with only this JSON: {"faithful": true}"""

CITATION = """\
Decide whether the cited block states or clearly implies what the sentence says.
Reply with only this JSON: {"supported": true}"""


RETRY_REMINDER = "Your last reply was not usable. Reply with only the JSON object, nothing else."


class JudgeError(Exception):
    """The judge did not return the expected JSON, even after one retry."""


class Completer(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class Judge:
    def __init__(self, llm: Completer) -> None:
        self._llm = llm

    @classmethod
    def from_config(cls, config: Config) -> "Judge":
        """A judge that uses `judge.model`, at temperature 0."""
        settings = replace(
            config.generation,
            model=config.judge.model,
            temperature=0,
            max_tokens=config.judge.max_tokens,
            reasoning_effort=config.judge.reasoning_effort,
            base_url=config.judge.base_url,
            api_key_env=config.judge.api_key_env,
        )
        return cls(LLM.from_config(replace(config, generation=settings)))

    def correctness(self, question: str, reference_answer: str, answer: str) -> int:
        """0 (wrong), 1 (partly right) or 2 (right)."""
        user = f"Question: {question}\n\nReference answer: {reference_answer}\n\nAnswer: {answer}"
        return self._ask(CORRECTNESS, user, "score", (0, 1, 2))

    def faithful(self, answer: str, context_blocks: Sequence[str]) -> bool:
        """True if the context supports every claim in the answer."""
        blocks = "\n\n".join(f"[{n}] {text}" for n, text in enumerate(context_blocks, start=1))
        return self._ask(FAITHFULNESS, f"Context:\n{blocks}\n\nAnswer: {answer}", "faithful")

    def citation_supported(self, sentence: str, cited_block: str) -> bool:
        """True if the cited block supports the sentence."""
        user = f"Sentence: {sentence}\n\nCited block:\n{cited_block}"
        return self._ask(CITATION, user, "supported")

    def _ask(self, system: str, user: str, key: str, allowed: Sequence[Any] = (True, False)) -> Any:
        """Read `key` from the JSON reply. A reply with no valid value is asked for once more.

        The second request ends with a reminder, because the same request at temperature 0
        would usually get the same reply again.
        """
        for attempt in range(2):
            prompt = user if attempt == 0 else f"{user}\n\n{RETRY_REMINDER}"
            reply = self._llm.complete(system, prompt)
            try:
                # Decode the first object only, so text before or after it does not matter.
                value, _ = json.JSONDecoder().raw_decode(reply[reply.index("{") :])
                value = _coerce(value[key])
            except (ValueError, KeyError, TypeError):
                continue
            # `True == 1` in Python, so compare types too: a boolean is not a 0-2 score.
            if any(value == item and type(value) is type(item) for item in allowed):
                return value
        raise JudgeError(f"the judge did not return a valid {key!r} twice")


def _coerce(value: Any) -> Any:
    """Read `2.0` and `"2"` as 2, and `"true"` and `"false"` as booleans; leave the rest."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text.isdigit():
            return int(text)
        if text in ("true", "false"):
            return text == "true"
    return value


def check_each_citation(result: Answer, judge: Judge) -> list[tuple[str, int, bool]]:
    """Judge every (cited sentence, cited block) pair: `(sentence, number, supported)`.

    A number with no source (such as `[0]` or `[9]`) is unsupported without asking the judge.
    """
    return [
        (
            s,
            n,
            1 <= n <= len(result.sources)
            and judge.citation_supported(s, result.sources[n - 1].chunk.text),
        )
        for s, numbers in cited_sentences(result.text)
        for n in numbers
    ]


def verify_citations(result: Answer, judge: Judge) -> list[str]:
    """Add a warning to `result` for each citation that doesn't support its sentence."""
    added = [
        f"citation [{n}] does not support: {s}"
        for s, n, supported in check_each_citation(result, judge)
        if not supported
    ]
    result.warnings.extend(added)
    return added

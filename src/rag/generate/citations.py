"""Deterministic citation checks: no LLM, only the answer text and the number of sources."""

import re
from collections.abc import Callable
from dataclasses import dataclass

# `[1]`, and the numbers of `[1, 3]`. A run such as `[1][3]` is two matches. The optional
# leading space lets a removed citation take its space with it.
_CITATION = re.compile(r"(\s*)\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")
# Fenced code blocks (also unclosed ones) and inline code. `[1]` inside them is code.
_CODE = re.compile(
    r"^[ \t]*(`{3,}|~{3,})[^\n]*\n.*?(?:^[ \t]*\1[ \t]*$|\Z)|`[^`\n]+`", re.MULTILINE | re.DOTALL
)
# Citations written after a sentence's full stop, as in "It is 3. [1]".
_TRAILING_CITATIONS = re.compile(r"([.!?])\s+((?:\[\s*\d+(?:\s*,\s*\d+)*\s*\]\s*)+)")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class CitationCheck:
    """The checked answer: its text without bad citations, who it cites, and what was wrong."""

    text: str
    citations: list[int]
    warnings: list[str]


def _rewrite(text: str, replace: Callable[[re.Match[str]], str]) -> str:
    """Apply `replace` to every citation that is not inside code."""
    parts = []
    position = 0
    for code in _CODE.finditer(text):
        parts += [_CITATION.sub(replace, text[position : code.start()]), code.group(0)]
        position = code.end()
    parts.append(_CITATION.sub(replace, text[position:]))
    return "".join(parts)


def parse_citations(text: str) -> list[int]:
    """Every cited number outside code, in order of appearance, repeats included."""
    found: list[int] = []

    def collect(match: re.Match[str]) -> str:
        found.extend(int(number) for number in match.group(2).split(","))
        return match.group(0)

    _rewrite(text, collect)
    return found


def remove_out_of_range(text: str, source_count: int) -> tuple[str, list[int]]:
    """Drop citation numbers outside `1..source_count`. Returns the text and the numbers dropped.

    `[1, 9]` becomes `[1]`. A citation with no valid number is removed, with the space
    before it, unless text follows it directly with no space.
    """
    removed: list[int] = []

    def fix(match: re.Match[str]) -> str:
        numbers = [int(number) for number in match.group(2).split(",")]
        valid = [n for n in numbers if 1 <= n <= source_count]
        removed.extend(n for n in numbers if n not in valid)
        if len(valid) == len(numbers):
            return match.group(0)
        if valid:
            return f"{match.group(1)}[{', '.join(map(str, valid))}]"
        following = match.string[match.end() : match.end() + 1]
        return (
            match.group(1) if following and not following.isspace() and following.isalnum() else ""
        )

    return _rewrite(text, fix), removed


def _sentences(text: str) -> list[str]:
    """The sentences of `text` that have words in them. Code is skipped.

    Sentences are split after `.`, `?` and `!` and at line breaks, which is rough: an
    abbreviation such as "e.g." ends one. Citations after the full stop belong to the
    sentence before.
    """
    # A fenced block is dropped. Inline code stays as a word, so its sentence still counts.
    prose = _CODE.sub(lambda m: "\n" if m.group(1) else "code", text)
    prose = _TRAILING_CITATIONS.sub(r" \2\1", prose)
    return [
        sentence.strip() for sentence in _SENTENCE_END.split(prose) if re.search(r"\w", sentence)
    ]


def uncited_sentences(text: str) -> list[str]:
    """Sentences with words in them but no citation. Code is skipped."""
    return [sentence for sentence in _sentences(text) if not _CITATION.search(sentence)]


def citation_coverage(text: str) -> float:
    """The share of sentences that carry a citation, or 0 if there are no sentences.

    Call it on text whose out-of-range citations are already removed.
    """
    sentences = _sentences(text)
    cited = sum(bool(_CITATION.search(sentence)) for sentence in sentences)
    return cited / len(sentences) if sentences else 0.0


def check_citations(text: str, source_count: int) -> CitationCheck:
    """Check an answer's citations against the `source_count` blocks the LLM was given.

    - Numbers outside `1..source_count` are removed from the text, with a warning.
    - With no valid citation left, there is a warning.
    - Otherwise, sentences that cite nothing get one warning with their count. With no
      citations at all, every sentence would qualify, so that count is left out.
    """
    text, removed = remove_out_of_range(text, source_count)
    warnings = []
    if removed:
        numbers = ", ".join(f"[{n}]" for n in sorted(set(removed)))
        warnings.append(f"removed citation(s) {numbers}: no such source")

    citations = sorted(set(parse_citations(text)))
    if not citations:
        warnings.append("the answer has no citations")
    elif uncited := uncited_sentences(text):
        warnings.append(f"{len(uncited)} sentence(s) state something without a citation")
    return CitationCheck(text, citations, warnings)


def cited_sentences(text: str) -> list[tuple[str, list[int]]]:
    """Each sentence that carries a citation, without the citation marks, and its numbers.

    Numbers are sorted and without repeats. Call it on text whose out-of-range citations
    are already removed.
    """
    found = []
    for sentence in _sentences(text):
        numbers = sorted(set(parse_citations(sentence)))
        if numbers:
            plain = re.sub(r"\s+", " ", _rewrite(sentence, lambda match: "")).strip()
            found.append((plain, numbers))
    return found

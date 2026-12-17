"""Structured "I don't know": what was found, what is missing and where to look."""

import json

KEYS = ("found", "missing", "check_manually")


def parse_refusal(reply: str) -> dict[str, list[str]] | None:
    """Read the refusal JSON the prompt asks for, or return `None` if `reply` isn't one.

    The reply must start with `{` or a code fence, and hold an object whose `found`,
    `missing` and `check_manually` are all lists. Non-string and blank items are dropped.
    Text around the object, such as a closing fence, is ignored. Anything else, including
    an ordinary answer that merely contains some JSON, gives `None`.
    """
    if not reply.strip().startswith(("{", "```")):
        return None
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        data = json.loads(reply[start : end + 1])
    except ValueError:
        return None
    if not isinstance(data, dict) or not all(isinstance(data.get(key), list) for key in KEYS):
        return None
    return {
        key: [item.strip() for item in data[key] if isinstance(item, str) and item.strip()]
        for key in KEYS
    }

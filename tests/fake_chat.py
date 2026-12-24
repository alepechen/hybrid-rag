"""A stand-in for a chat model: returns canned replies and records the prompts."""

from langchain_core.messages import AIMessage


class FakeChat:
    """Each `invoke` returns (or raises) the next reply; the last one repeats once it is alone.

    `calls` holds `(system text, user text)` for every call.
    """

    def __init__(self, *replies: str | Exception, finish_reason: str | None = "stop") -> None:
        self.replies = list(replies) or ["It is 3 [1]."]
        self.finish_reason = finish_reason
        self.calls: list[tuple[str, str]] = []

    def invoke(self, messages: list, config: dict | None = None) -> AIMessage:
        self.calls.append((messages[0].content, messages[1].content))
        outcome = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(outcome, Exception):
            raise outcome
        return AIMessage(outcome, response_metadata={"finish_reason": self.finish_reason})

from typing import Protocol

from ..types import CheckTask, Decision, FailureKind


class AdapterError(Exception):
    """A known adapter failure with a message safe to include in the report."""

    def __init__(self, kind: FailureKind, message: str) -> None:
        super().__init__(message)
        self.kind = kind


class DecisionAdapter(Protocol):
    @property
    def provider(self) -> str: ...

    def decide(self, task: CheckTask) -> Decision:
        """Return a verdict or raise AdapterError for a known failure."""
        ...

from collections.abc import Mapping

from ..types import CheckKind, CheckStatus, CheckTask, Decision
from .base import AdapterError


class MockAdapter:
    """Return scripted outcomes keyed by check kind and optional detection ID."""

    provider = "mock"

    def __init__(
        self, outcomes: Mapping[tuple[CheckKind, str | None], Decision | AdapterError] | None = None
    ) -> None:
        self._outcomes = dict(outcomes or {})

    def decide(self, task: CheckTask) -> Decision:
        detection_id = task.detection.detection_id if task.detection is not None else None
        outcome = self._outcomes.get((task.kind, detection_id))
        if isinstance(outcome, AdapterError):
            raise AdapterError(outcome.kind, str(outcome))
        if outcome is None:
            return Decision(CheckStatus.PASS, {"reason": "Mock default verdict."})
        return outcome

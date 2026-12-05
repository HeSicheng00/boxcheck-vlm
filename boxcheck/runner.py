from collections.abc import Mapping, Sequence

from .adapters.base import AdapterError, DecisionAdapter
from .types import (
    AuditReport, CheckFailure, CheckKind, CheckResult, CheckStatus, CheckTask, Decision,
    Detection, DetectionResult, FailureKind, Frame, ModelConfig, ProjectRules, ReportStatus,
)
from .validator import InputValidationError, validate_frame
from .vision import crop_view, numbered_view

BOX_QUESTIONS = (
    (CheckKind.BOX_FIT, "Does the target box fail to fit the object according to the annotation guidelines?"),
    (CheckKind.BACKGROUND, "Does the target box mark background instead of an object?"),
    (CheckKind.LABEL, "Is the assigned label invalid under the project rules or incorrect for the boxed object?"),
)
MISSED_DETECTION_QUESTION = "Is there a target that should be annotated under the project rules but has no box?"
VALID_VERDICTS = (CheckStatus.PASS, CheckStatus.DEFECT, CheckStatus.REVIEW)


def audit_frame(
    frame: Frame,
    detections: Sequence[Detection],
    rules: ProjectRules,
    model_config: ModelConfig,
    *,
    adapter: DecisionAdapter,
) -> AuditReport:
    """Validate a frame, run each independent check, and summarize execution."""
    provider = adapter.provider
    if provider != model_config.provider:
        raise InputValidationError("Model configuration provider must match the adapter provider.")
    image, validated = validate_frame(frame, detections)

    results = []
    for detection, bounds in validated:
        crop_bytes, crop_bbox = crop_view(image, bounds)
        checks = tuple(
            _run_check(
                adapter,
                CheckTask(
                    frame.frame_id, kind, question, crop_bytes, rules, model_config,
                    detection=detection, crop_bbox=crop_bbox,
                ),
            )
            for kind, question in BOX_QUESTIONS
        )
        results.append(DetectionResult(detection, checks))

    missed_detection = _run_check(
        adapter,
        CheckTask(
            frame.frame_id,
            CheckKind.MISSED_DETECTION,
            MISSED_DETECTION_QUESTION,
            numbered_view(image, validated) if validated else frame.image_bytes,
            rules,
            model_config,
            numbered_detections=tuple(detection for detection, _ in validated),
        ),
    )
    checks = [check for result in results for check in result.checks]
    checks.append(missed_detection)
    failures = sum(check.status == CheckStatus.FAILED for check in checks)
    if failures == 0:
        status = ReportStatus.COMPLETE
    elif failures == len(checks):
        status = ReportStatus.FAILED
    else:
        status = ReportStatus.PARTIAL
    return AuditReport(frame.frame_id, provider, model_config.model_id, status, tuple(results), missed_detection)


def _run_check(adapter: DecisionAdapter, task: CheckTask) -> CheckResult:
    try:
        decision = adapter.decide(task)
    except AdapterError as exc:
        return _failure(task.kind, exc.kind, str(exc))
    except TimeoutError:
        return _failure(task.kind, FailureKind.TIMEOUT, "Adapter request timed out.")
    except Exception:
        return _failure(task.kind, FailureKind.ADAPTER_ERROR, "Adapter raised an unexpected exception.")

    if decision is None:
        return _failure(task.kind, FailureKind.MISSING_RESULT, "Adapter returned no decision.")
    if (
        not isinstance(decision, Decision)
        or not isinstance(decision.status, CheckStatus)
        or decision.status not in VALID_VERDICTS
        or not isinstance(decision.evidence, Mapping)
    ):
        return _failure(task.kind, FailureKind.INVALID_RESPONSE, "Adapter returned an invalid decision.")
    return CheckResult(task.kind, decision.status, decision.evidence)


def _failure(kind: CheckKind, reason: FailureKind, message: str) -> CheckResult:
    return CheckResult(kind, CheckStatus.FAILED, failure=CheckFailure(reason, message))

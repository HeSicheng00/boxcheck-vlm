from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

Coordinates = tuple[float, float, float, float]
PixelBounds = tuple[int, int, int, int]
Evidence = Mapping[str, object]


class CheckKind(StrEnum):
    BOX_FIT = "box_fit"
    BACKGROUND = "background"
    LABEL = "label"
    MISSED_DETECTION = "missed_detection"


class CheckStatus(StrEnum):
    PASS = "pass"
    DEFECT = "defect"
    REVIEW = "review"
    FAILED = "failed"


class ReportStatus(StrEnum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"


class FailureKind(StrEnum):
    TIMEOUT = "timeout"
    REFUSAL = "refusal"
    INVALID_RESPONSE = "invalid_response"
    MISSING_RESULT = "missing_result"
    ADAPTER_ERROR = "adapter_error"


@dataclass(frozen=True, slots=True)
class Frame:
    frame_id: str
    image_bytes: bytes


@dataclass(frozen=True, slots=True)
class Detection:
    detection_id: str
    label: str
    bbox: Sequence[float]


@dataclass(frozen=True, slots=True)
class ProjectRules:
    allowed_labels: frozenset[str]
    label_definitions: Mapping[str, str] = field(default_factory=dict)
    annotation_guidelines: str = ""


@dataclass(frozen=True, slots=True)
class ModelConfig:
    provider: str
    model_id: str
    parameters: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class NumberedDetection:
    number: int
    detection_id: str
    label: str
    bbox: Coordinates


@dataclass(frozen=True, slots=True)
class CheckTask:
    frame_id: str
    kind: CheckKind
    question: str
    image_bytes: bytes
    rules: ProjectRules
    model_config: ModelConfig
    detection: NumberedDetection | None = None
    crop_bbox: PixelBounds | None = None
    numbered_detections: tuple[NumberedDetection, ...] = ()


@dataclass(frozen=True, slots=True)
class Decision:
    status: CheckStatus
    evidence: Evidence = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CheckFailure:
    kind: FailureKind
    message: str


@dataclass(frozen=True, slots=True)
class CheckResult:
    kind: CheckKind
    status: CheckStatus
    evidence: Evidence = field(default_factory=dict)
    failure: CheckFailure | None = None


@dataclass(frozen=True, slots=True)
class DetectionResult:
    detection: NumberedDetection
    checks: tuple[CheckResult, ...]


@dataclass(frozen=True, slots=True)
class AuditReport:
    frame_id: str
    provider: str
    model_id: str
    status: ReportStatus
    detections: tuple[DetectionResult, ...]
    missed_detection: CheckResult

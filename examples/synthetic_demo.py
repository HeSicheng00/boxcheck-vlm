from io import BytesIO

from PIL import Image, ImageDraw

from boxcheck import (
    AdapterError, CheckKind, CheckStatus, Decision, Detection, FailureKind, Frame, MockAdapter,
    ModelConfig, ProjectRules, audit_frame,
)


def main() -> None:
    image = Image.new("RGB", (192, 120), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((30, 22, 89, 77), fill="orange")
    draw.ellipse((125, 45, 154, 74), fill="royalblue")
    buffer = BytesIO()
    image.save(buffer, format="PNG")

    frame = Frame("synthetic-01", buffer.getvalue())
    rules = ProjectRules(
        frozenset({"rectangle", "circle"}),
        {"rectangle": "An orange rectangular shape.", "circle": "A blue circular shape."},
        "Draw tight boxes around all visible target shapes.",
    )
    config = ModelConfig(provider="mock", model_id="synthetic-demo")
    adapter = MockAdapter({
        (CheckKind.IDENTITY, "shape-1"): AdapterError(FailureKind.TIMEOUT, "Simulated timeout."),
        (CheckKind.MISSED_DETECTION, None): Decision(
            CheckStatus.DEFECT, {"reason": "The blue circle has no box."},
        ),
    })
    detections = [Detection("shape-1", "rectangle", (30, 22, 90, 78))]
    report = audit_frame(frame, detections, rules, config, adapter=adapter)
    print(f"Frame {report.frame_id} | {report.provider}/{report.model_id} | {report.status}")
    for result in report.detections:
        for check in result.checks:
            detail = f" ({check.failure.kind})" if check.failure else ""
            print(f"  {result.detection.detection_id} {check.kind}: {check.status}{detail}")
    print(f"  {report.missed_detection.kind}: {report.missed_detection.status}")

    empty = audit_frame(frame, [], rules, config, adapter=adapter)
    print(f"Empty detections | {empty.status} | {empty.missed_detection.kind}: {empty.missed_detection.status}")


if __name__ == "__main__":
    main()

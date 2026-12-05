import math
from collections.abc import Sequence
from io import BytesIO

from PIL import Image

from .types import Detection, Frame, NumberedDetection, PixelBounds


class InputValidationError(ValueError):
    """The frame or configuration cannot be audited."""


def validate_frame(
    frame: Frame, detections: Sequence[Detection]
) -> tuple[Image.Image, tuple[tuple[NumberedDetection, PixelBounds], ...]]:
    if not isinstance(frame.image_bytes, bytes):
        raise InputValidationError("Frame image must be bytes.")
    try:
        with Image.open(BytesIO(frame.image_bytes)) as decoded:
            image = decoded.convert("RGB")
    except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
        raise InputValidationError("Frame image could not be decoded.") from exc

    seen = set()
    validated = []
    for number, detection in enumerate(detections, start=1):
        if detection.detection_id in seen:
            raise InputValidationError(f"Duplicate detection ID {detection.detection_id!r}.")
        seen.add(detection.detection_id)
        validated.append(_validate_box(detection, number, image.size))
    return image, tuple(validated)


def _validate_box(
    detection: Detection, number: int, image_size: tuple[int, int]
) -> tuple[NumberedDetection, PixelBounds]:
    box = detection.bbox
    prefix = f"Invalid bounding box for detection {detection.detection_id!r}"
    if not isinstance(box, Sequence) or len(box) != 4:
        raise InputValidationError(f"{prefix}. Expected four coordinates.")
    if not all(
        (isinstance(value, int) and not isinstance(value, bool))
        or (isinstance(value, float) and math.isfinite(value))
        for value in box
    ):
        raise InputValidationError(f"{prefix}. Coordinates must be finite numbers.")

    left, top, right, bottom = box
    width, height = image_size
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise InputValidationError(f"{prefix}. Expected a positive area inside the image.")

    pixels = (math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom))
    if pixels[0] >= pixels[2] or pixels[1] >= pixels[3]:
        raise InputValidationError(f"{prefix}. The rounded box is empty.")
    indexed = NumberedDetection(number, detection.detection_id, detection.label, (left, top, right, bottom))
    return indexed, pixels

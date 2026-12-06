from collections.abc import Sequence
from io import BytesIO
from itertools import chain
from math import ceil

from PIL import Image, ImageDraw, ImageFont

from .types import NumberedDetection, PixelBounds


def crop_view(
    image: Image.Image, bounds: PixelBounds, *, padding: float = 0.1, outline: bool = False
) -> tuple[bytes, PixelBounds]:
    left, top, right, bottom = bounds
    horizontal = ceil((right - left) * padding)
    vertical = ceil((bottom - top) * padding)
    crop_left, crop_top = max(0, left - horizontal), max(0, top - vertical)
    crop_right = min(image.width, right + horizontal)
    crop_bottom = min(image.height, bottom + vertical)
    crop = image.crop((crop_left, crop_top, crop_right, crop_bottom))
    relative_box = (left - crop_left, top - crop_top, right - crop_left, bottom - crop_top)
    if outline:
        x0, y0, x1, y1 = relative_box
        width = min(x1 - x0, y1 - y0, max(2, min(crop.size) // 140))
        ImageDraw.Draw(crop).rectangle((x0, y0, x1 - 1, y1 - 1), outline="#ffce36", width=width)
    return _png_bytes(crop), relative_box


def numbered_view(
    image: Image.Image, detections: Sequence[tuple[NumberedDetection, PixelBounds]]
) -> bytes:
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()
    color = "#00e5ff"
    for _, (left, top, right, bottom) in detections:
        draw.rectangle((left, top, right - 1, bottom - 1), outline=color)

    used = []
    for detection, (left, top, _, _) in detections:
        label = str(detection.number)
        text_left, text_top, text_right, text_bottom = draw.textbbox((0, 0), label, font=font)
        width, height = text_right - text_left + 4, text_bottom - text_top + 4
        x = min(left, max(0, image.width - width))
        y = min(max(0, top - height), max(0, image.height - height))
        # Move a badge when boxes share an anchor or overlap at their corners.
        candidates = chain(range(y, image.height - height + 1, height), range(0, y, height))
        for candidate_y in candidates:
            if all(
                x + width <= other_x or other_x + other_width <= x
                or candidate_y + height <= other_y or other_y + other_height <= candidate_y
                for other_x, other_y, other_width, other_height in used
            ):
                y = candidate_y
                break
        used.append((x, y, width, height))
        draw.rectangle((x, y, x + width - 1, y + height - 1), fill=color)
        draw.text((x + 2 - text_left, y + 2 - text_top), label, fill="black", font=font)
    return _png_bytes(overlay)


def _png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()

"""Read COCO data and prepare the evidence used by the audit CLI."""

from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path

from PIL import Image, ImageDraw

from .types import Detection, Frame
from .validator import InputValidationError, _validate_box, validate_frame
from .vision import crop_view, numbered_view


def read_json(path):
    def reject_constant(value):
        raise ValueError(f"Invalid JSON number {value}.")

    return json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=reject_constant)


def index(items, name):
    if not isinstance(items, list):
        raise ValueError(f"COCO {name} must be an array.")
    indexed = {}
    for item in items:
        identifier = item.get("id") if isinstance(item, dict) else None
        if type(identifier) not in (int, str) or identifier in indexed:
            raise ValueError(f"COCO {name} contains a missing, invalid or duplicate ID.")
        indexed[identifier] = item
    return indexed


def read_rules(path):
    data = read_json(path) if path else {}
    if not isinstance(data, dict) or set(data) - {"label_definitions", "annotation_guidelines"}:
        raise ValueError("Rules must contain label_definitions and/or annotation_guidelines.")
    definitions = data.get("label_definitions", {})
    guidelines = data.get("annotation_guidelines", "")
    if (not isinstance(guidelines, str) or not isinstance(definitions, dict)
            or any(not isinstance(value, str) for value in definitions.values())):
        raise ValueError("Rules must contain English text and an object mapping labels to English definitions.")
    return definitions, guidelines


def xywh(bounds):
    if not isinstance(bounds, list) or len(bounds) != 4 or any(
        type(value) not in (int, float) or (isinstance(value, float) and not isfinite(value)) for value in bounds
    ):
        raise InputValidationError("Expected four finite numeric COCO bbox coordinates.")
    left, top, width, height = bounds
    return left, top, left + width, top + height


def local_image(root, name):
    if not isinstance(name, str) or not name:
        raise ValueError("Missing image filename.")
    path = root / name
    if Path(name).anchor or not path.resolve().is_relative_to(root):
        raise ValueError("Image filename must resolve inside the image directory.")
    return path.read_bytes()


def store_image(image, assets, max_size):
    image.thumbnail(max_size, Image.Resampling.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=88)
    contents = buffer.getvalue()
    digest = sha256(contents).hexdigest()
    name = f"{digest}.jpg"
    (assets / name).write_bytes(contents)
    return f"assets/{name}"


def marked_crop(image, bounds, assets):
    raw, (left, top, right, bottom) = crop_view(image, bounds, padding=.5)
    with Image.open(BytesIO(raw)) as crop:
        width = min(right - left, bottom - top, max(2, min(crop.size) // 140))
        ImageDraw.Draw(crop).rectangle((left, top, right - 1, bottom - 1), outline="#ffce36", width=width)
        return store_image(crop, assets, (1024, 1024))


def prepare(annotations, images, predictions, rules, assets, max_images=None, max_boxes=None):
    dataset = read_json(annotations)
    if not isinstance(dataset, dict):
        raise ValueError("COCO annotations must be a JSON object.")
    image_index = index(dataset.get("images"), "images")
    categories = index(dataset.get("categories"), "categories")
    definitions, guidelines = read_rules(rules)
    raw = read_json(predictions) if predictions else dataset.get("annotations")
    if not isinstance(raw, list):
        raise ValueError("COCO boxes must be a JSON array.")
    images = images.resolve(strict=True)
    if not images.is_dir():
        raise ValueError("The image path must be a directory.")
    selected_ids = set(list(image_index)[:max_images])
    grouped = defaultdict(list)
    items, frames, annotation_ids = [], [], set()
    for ix, entry in enumerate(raw, 1):
        row = entry if isinstance(entry, dict) else {}
        image_id = row.get("image_id")
        known_image = type(image_id) in (int, str) and image_id in image_index
        if known_image and image_id not in selected_ids:
            continue
        if max_boxes is not None and len(items) == max_boxes:
            break
        category_id = row.get("category_id")
        category = categories.get(category_id, {}) if type(category_id) in (int, str) else {}
        item = {
            "key": f"box-{ix:06d}", "image_id": image_id, "category_id": category_id,
            "annotation_id": row.get("id"), "prediction_id": f"prediction-{ix:06d}" if predictions else None,
            "label": category.get("name") if isinstance(category.get("name"), str) else None,
            "bbox_xywh": row.get("bbox"), "score": row.get("score"),
            "file_name": image_index[image_id].get("file_name") if known_image else None,
        }
        items.append(item)
        identifier = item["annotation_id"]
        if not predictions and (type(identifier) not in (int, str) or identifier in annotation_ids):
            item.update(status="invalid", reason="Missing, invalid or duplicate annotation ID.")
        elif not known_image:
            item.update(status="invalid", reason="Unknown image ID.")
        elif not isinstance(item["label"], str) or not item["label"].strip():
            item.update(status="invalid", reason="Unknown or unnamed COCO category.")
        elif row.get("iscrowd") and not predictions:
            item.update(status="skipped", reason="Crowd annotation.")
        else:
            grouped[image_id].append(item)
        if not predictions and type(identifier) in (int, str):
            annotation_ids.add(identifier)

    for image_id, info in image_index.items():
        if image_id not in selected_ids:
            continue
        boxes = grouped[image_id]
        name = info.get("file_name")
        frame = {"image_id": image_id, "file_name": name}
        frames.append(frame)
        try:
            data = local_image(images, name)
            image, _ = validate_frame(Frame(str(image_id), data), [])
        except (OSError, ValueError, RuntimeError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) else "Image could not be read."
            frame["error"] = reason
            for item in boxes:
                item.update(status="invalid", reason=reason)
            continue
        valid = []
        for item in boxes:
            try:
                bounds = xywh(item["bbox_xywh"])
                detection, pixels = _validate_box(Detection(item["key"], item["label"], bounds), len(valid) + 1, image.size)
            except (InputValidationError, OverflowError) as exc:
                item.update(status="invalid", reason=str(exc))
                continue
            valid.append((detection, pixels))
            item.update(bbox_xyxy=bounds, number=detection.number, crop=marked_crop(image, pixels, assets),
                        class_description=definitions.get(item["label"], ""), status="pending")
        with Image.open(BytesIO(numbered_view(image, valid))) as annotated:
            frame["preview"] = store_image(annotated, assets, (850, 630))
        for item in boxes:
            item["frame"] = frame["preview"]
    return {"source": "predictions" if predictions else "annotations", "frames": frames,
            "items": items, "guidelines": guidelines}

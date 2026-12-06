"""Create an offline COCO example using bundled warehouse photographs."""

from importlib.resources import files
import json

MOCK_LABELS = {
    "box-000001": ("defect", "The box leaves out the forklift's overhead guard and mast.",
                   {"identity": "pass", "fit": "defect"}),
    "box-000002": ("pass", "The box encloses the forklift by the loading door.",
                   {"identity": "pass", "fit": "pass"}),
    "box-000003": ("unresolved", "Simulated model timeout.", {"identity": "unresolved", "fit": "unresolved"}),
}


def build(directory):
    images = directory / "images"
    images.mkdir(parents=True, exist_ok=True)
    assets = files("boxcheck") / "demo_assets"
    frames = [
        {"id": 21, "file_name": "food-bank-warehouse.jpg", "width": 900, "height": 600},
        {"id": 22, "file_name": "walter-reed-warehouse.jpg", "width": 900, "height": 600},
    ]
    for frame in frames:
        name = frame["file_name"]
        (images / name).write_bytes((assets / name).read_bytes())
    (directory / "PHOTO_CREDITS.md").write_bytes((assets / "PHOTO_CREDITS.md").read_bytes())
    data = {
        "images": frames,
        "categories": [{"id": 1, "name": "forklift"}, {"id": 2, "name": "cardboard box"}],
        "annotations": [
            {"id": 201, "image_id": 21, "category_id": 1, "bbox": [82, 342, 296, 234], "iscrowd": 0},
            {"id": 202, "image_id": 21, "category_id": 1, "bbox": [637, 358, 200, 179], "iscrowd": 0},
            {"id": 203, "image_id": 22, "category_id": 2, "bbox": [574, 15, 255, 247], "iscrowd": 0},
        ],
    }
    annotations = directory / "instances.json"
    annotations.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return annotations, images

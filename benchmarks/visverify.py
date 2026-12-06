"""Read and verify VisVerify-Bench manifests and marked crops."""

from hashlib import sha256
import json
from pathlib import Path
import time

from dotenv import load_dotenv
import requests

DATASET = "FaisaI/VisVerify-Bench"
ROWS_API = "https://datasets-server.huggingface.co/rows"


def load_benchmark_env():
    root = Path(__file__).resolve().parents[1]
    for directory in (root, root.parent):
        env_file = directory / ".env"
        if env_file.is_file():
            load_dotenv(env_file, override=False)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def public_get(url, **kwargs):
    """Retry transient dataset fetches. Model requests use a separate client."""
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=35, **kwargs)
            response.raise_for_status()
            return response
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            if isinstance(exc, requests.HTTPError) and exc.response.status_code not in {429, 500, 502, 503, 504}:
                raise
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def read_sample_image(sample, cache):
    digest = sample["image_sha256"]
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"Invalid image digest for {sample['id']}.")
    path = cache / digest
    if not path.exists():
        entry = public_get(ROWS_API, params={
            "dataset": DATASET, "config": "detection", "split": sample["split"],
            "offset": sample["row_index"], "length": 1,
        }).json()["rows"][0]["row"]
        if entry["id"] != sample["id"]:
            raise ValueError(f"Dataset row changed for {sample['id']}.")
        data = public_get(entry["judge_image"]["src"]).content
    else:
        data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Image bytes changed for {sample['id']}.")
    if not path.exists():
        path.write_bytes(data)
    return data

"""Prepare and run the paired VisVerify-Bench detection pilot."""

import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import random
import sys
import time

from dotenv import load_dotenv
from PIL import Image
import requests

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from boxcheck.providers import (
    OPENAI_CONTEXT_LIMIT, OPENAI_DECISIONS_API, OPENAI_MODEL, QUESTION, QUESTIONS, USD_PER_TOKEN,
    class_context, openai_input_cost, openai_questions,
)

DATASET = "FaisaI/VisVerify-Bench"
HUB_API = f"https://huggingface.co/api/datasets/{DATASET}"
ROWS_API = "https://datasets-server.huggingface.co/rows"
MODEL = "gemini-decision-1"
DECISIONS_API = "https://generativelanguage.googleapis.com/v1beta/decisions"
INPUT_LIMIT = 262_144
SEED = 71206
ARMS = ("baseline", "criteria")
DOMAINS = (
    "aerial", "agriculture", "documents_ui", "everyday", "industrial", "medical",
    "street", "wildlife_underwater",
)
FAMILIES = {
    "class_swap": {"class_swap_random", "class_swap_similar", "class_swap_cross_domain"},
    "wrong_target": {"box_background", "box_wrong_object"},
    "geometry": {"box_slightly_off", "box_off", "box_very_off"},
    "correct": {"none"},
}
SPLIT_SIZE = {"dev": 24, "test": 96}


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


def get_split(split):
    def page(offset):
        return public_get(ROWS_API, params={
            "dataset": DATASET, "config": "detection", "split": split,
            "offset": offset, "length": 100,
        }).json()

    first = page(0)
    with ThreadPoolExecutor(max_workers=4) as pool:
        remaining = list(pool.map(page, range(100, first["num_rows_total"], 100)))
    rows = [entry for result in [first, *remaining] for entry in result["rows"]]
    if len(rows) != first["num_rows_total"]:
        raise ValueError(f"Unexpected number of {split} rows from dataset viewer.")
    return rows


def select_samples(rows, split, used_photos):
    per_family = SPLIT_SIZE[split] // 6
    rng = random.Random(SEED + (split == "test"))
    groups = defaultdict(list)
    for entry in sorted(rows, key=lambda entry: entry["row"]["id"]):
        row = entry["row"]
        for family, errors in FAMILIES.items():
            if row["error_type"] in errors:
                groups[family, row["domain"], row["error_type"]].append(entry)
    for group in groups.values():
        rng.shuffle(group)

    selected = []
    for position, (family, errors) in enumerate(FAMILIES.items()):
        count = per_family * (3 if family == "correct" else 1)
        domains = DOMAINS[position * 2:] + DOMAINS[:position * 2]
        error_counts = Counter()
        for index in range(count):
            domain = domains[index % len(domains)]
            for error in sorted(errors, key=lambda value: (error_counts[value], value)):
                group = groups[family, domain, error]
                while group and group[-1]["row"]["photo_key"] in used_photos:
                    group.pop()
                if group:
                    entry = group.pop()
                    used_photos.add(entry["row"]["photo_key"])
                    selected.append((family, entry))
                    error_counts[error] += 1
                    break
            else:
                raise ValueError(f"No unused {split} sample for {family} in {domain}.")
    rng.shuffle(selected)
    return selected


def download_image(sample, cache):
    family, entry = sample
    row = entry["row"]
    correct = row["expected"]["annotation_correct"]
    if type(correct) is not bool or correct != row["is_correct"] or correct != (family == "correct"):
        raise ValueError(f"Inconsistent expected annotation verdict for {row['id']}.")
    response = public_get(row["judge_image"]["src"])
    data = response.content
    with Image.open(BytesIO(data)) as image:
        mime = Image.MIME[image.format]
        image.verify()
    if mime not in {"image/jpeg", "image/png", "image/webp"}:
        raise ValueError(f"Unexpected benchmark image type {mime}.")
    digest = sha256(data).hexdigest()
    (cache / digest).write_bytes(data)
    return {
        **{key: row[key] for key in (
            "id", "split", "photo_key", "domain", "error_type", "severity", "proposed_class", "class_description",
        )},
        "family": family, "row_index": entry["row_idx"], "expected_defect": not correct,
        "image_sha256": digest, "image_mime": mime,
    }


def prepare(directory, cache):
    if (directory / "manifest.json").exists():
        raise ValueError("The sample manifest already exists. Use a new output directory to resample.")
    cache.mkdir(parents=True, exist_ok=True)
    revision = public_get(HUB_API).json()["sha"]
    used_photos = set()
    samples = []
    for split in SPLIT_SIZE:
        entries = select_samples(get_split(split), split, used_photos)
        with ThreadPoolExecutor(max_workers=6) as pool:
            samples.extend(pool.map(lambda entry: download_image(entry, cache), entries))
        print(f"Prepared {len(entries)} {split} samples.", flush=True)
    if public_get(HUB_API).json()["sha"] != revision:
        raise ValueError("Dataset revision changed while preparing the sample.")
    write_json(directory / "manifest.json", {"dataset": DATASET, "hub_revision": revision, "seed": SEED, "samples": samples})


def request_payload(sample, data, provider="gemini", arms=ARMS):
    # Ground truth and corruption metadata stay in the local evaluator.
    encoded = base64.b64encode(data).decode("ascii")
    if provider == "openai":
        return {
            "model": OPENAI_MODEL,
            "input": [{"role": "user", "content": [
                {"type": "input_image", "image_url": f"data:{sample['image_mime']};base64,{encoded}", "detail": "high"},
                {"type": "input_text", "text": class_context(sample)},
            ]}],
            "questions": [question for question in openai_questions() if question["name"] in arms],
            "prompt_cache_options": {"mode": "explicit"},
        }
    return {
        "model": MODEL,
        "input": [
            {"type": "image", "data": encoded,
             "mime_type": sample["image_mime"], "resolution": "high"},
            {"type": "text", "text": class_context(sample)},
        ],
        "questions": {arm: QUESTIONS[arm] for arm in arms},
    }


def parse_response(body, provider="gemini", arms=ARMS):
    answers = body.get("answers", {})
    if provider == "openai" and isinstance(answers, list):
        mapped = {}
        for answer in answers:
            if isinstance(answer, dict) and isinstance(answer.get("name"), str):
                name = answer["name"]
                mapped[name] = {"type": "duplicate"} if name in mapped else answer
        answers = mapped
    if not isinstance(answers, dict):
        answers = {}
    expected_type, probability_field = ("predicate", "probability") if provider == "openai" else ("noul", "noul")
    scores, errors = {}, {}
    for arm in arms:
        answer = answers.get(arm)
        if answer is None:
            errors[arm] = "missing_answer"
            continue
        if isinstance(answer, dict) and answer.get("type") == "refusal":
            errors[arm] = "refusal"
            continue
        value = answer.get(probability_field) if isinstance(answer, dict) and answer.get("type") == expected_type else None
        if type(value) not in (int, float) or not 0 <= value <= 1:
            errors[arm] = "invalid_probability"
            continue
        scores[arm] = {"p_defect": value, "confidence": answer.get("confidence")}
    usage = body.get("usage", {})
    result = {"scores": scores, "errors": errors, "usage": usage if isinstance(usage, dict) else {}}
    if provider == "openai" and isinstance(body.get("model"), str):
        result["model"] = body["model"]
    return result


def score_sample(session, key, sample, data, provider="gemini", arms=ARMS):
    start = time.perf_counter()
    endpoint, headers = (
        (OPENAI_DECISIONS_API, {"Authorization": f"Bearer {key}"}) if provider == "openai"
        else (DECISIONS_API, {"x-goog-api-key": key})
    )
    try:
        response = session.post(endpoint, json=request_payload(sample, data, provider, arms),
                                headers=headers, timeout=(10, 45), allow_redirects=False)
        if not response.ok or response.is_redirect:
            result = {"request_error": f"http_{response.status_code}"}
            try:
                error = response.json().get("error", {})
                status = error.get("status") or error.get("code") or error.get("type")
            except (ValueError, AttributeError):
                status = None
            if isinstance(status, str) and len(status) <= 64 and status.isascii() and status.replace("_", "").isalnum():
                result["provider_status"] = status
        else:
            body = response.json()
            result = parse_response(body, provider, arms) if isinstance(body, dict) else {"request_error": "invalid_response"}
    except requests.Timeout:
        result = {"request_error": "timeout"}
    except requests.RequestException:
        result = {"request_error": "transport_or_decode_error"}
    except ValueError:
        result = {"request_error": "invalid_response"}
    return {**result, "elapsed_ms": round((time.perf_counter() - start) * 1000), "id": sample["id"]}


def read_results(path):
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {row["id"]: row for row in rows}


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


def run_split(directory, cache, split, limit, provider="gemini"):
    manifest = read_json(directory / "manifest.json")
    protocol = {"model": MODEL, "questions": QUESTIONS, "manifest_sha256": sha256((directory / "manifest.json").read_bytes()).hexdigest()}
    if provider == "openai":
        protocol.update(model=OPENAI_MODEL, provider=provider, endpoint=OPENAI_DECISIONS_API,
                        questions=openai_questions(), image_detail="high", cache_mode="explicit_without_breakpoints")
    protocol_path = directory / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError("Manifest or prompts changed. Use a new output directory.")
    if split == "test" and not (directory / "thresholds.json").exists():
        raise ValueError("Freeze thresholds on the developer split before running test.")
    samples = [sample for sample in manifest["samples"] if sample["split"] == split]
    if len(samples) != SPLIT_SIZE[split] or len({sample["id"] for sample in samples}) != len(samples):
        raise ValueError("The manifest does not match the planned sample count or has duplicate IDs.")
    result_path = directory / f"{split}.jsonl"
    existing = read_results(result_path)
    if any(identifier not in {sample["id"] for sample in samples} for identifier in existing):
        raise ValueError("Existing results contain an ID outside this split.")
    pending = [sample for sample in samples if sample["id"] not in existing][:limit]
    if not pending:
        print(f"No unattempted {split} samples.")
        return

    load_benchmark_env()
    key_name = "OPENAI_API_KEY" if provider == "openai" else "GEMINI_API_KEY"
    key = os.getenv(key_name)
    if not key:
        raise ValueError(f"{key_name} is missing from the environment and workspace .env.")
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        images = list(pool.map(lambda sample: read_sample_image(sample, cache), pending))
    spent = 0.0
    unreported_ceiling = OPENAI_CONTEXT_LIMIT * USD_PER_TOKEN * 2
    if provider == "openai":
        for split_name in SPLIT_SIZE:
            for row in read_results(directory / f"{split_name}.jsonl").values():
                cost = openai_input_cost(row.get("usage", {}))
                spent += unreported_ceiling if cost is None else cost
    write_json(protocol_path, protocol)
    print(f"{provider} {split}: up to {len(pending)} calls in this invocation, zero retries.", flush=True)
    with requests.Session() as session, result_path.open("a", encoding="utf-8") as output:
        for index, (sample, data) in enumerate(zip(pending, images, strict=True), 1):
            if provider == "openai" and spent + unreported_ceiling > 10.0:
                raise ValueError("The next request could exceed the $10 run limit.")
            result = score_sample(session, key, sample, data, provider)
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            if provider == "openai":
                cost = openai_input_cost(result.get("usage", {}))
                spent += unreported_ceiling if cost is None else cost
            if len(result.get("scores", {})) != len(ARMS):
                print(f"{split} {sample['id']}: {result.get('request_error') or result.get('errors')}", flush=True)
            if not result.get("scores") and index == 1:
                raise ValueError("The first request returned no usable score. Check the recorded error before continuing.")
            if result.get("request_error") in {"http_400", "http_401", "http_403", "http_404", "http_429"}:
                raise ValueError("The provider rejected the request. Check the recorded status before continuing.")
            if index % 10 == 0 or index == len(pending):
                print(f"{split}: {index}/{len(pending)} attempted in this run.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(__file__).with_name(".cache"))
    parser.add_argument("--provider", choices=("gemini", "openai"), default="gemini")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    run = commands.add_parser("run")
    run.add_argument("split", choices=tuple(SPLIT_SIZE))
    run.add_argument("--limit", type=int, help="Stop after this many new requests.")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.output, args.cache)
        else:
            if args.limit is not None and args.limit < 1:
                parser.error("--limit must be positive")
            run_split(args.output, args.cache, args.split, args.limit, args.provider)
    except (ValueError, requests.RequestException) as exc:
        sys.exit(f"Benchmark stopped: {exc}")


if __name__ == "__main__":
    main()
